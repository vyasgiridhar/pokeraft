use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::IntoResponse;
use axum::routing::get;
use axum::Router;
use battle_engine::battle::{
    BattleState, GameAction, ShowdownBattle,
};
use bot::{BattleAgent, RLAgent, RandomAgent};
use clap::Parser;
use raft::node::{ProposeError, RaftNode, StateMachine};
use raft::state::NodeRole;
use serde::Serialize;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::sync::{broadcast, Mutex};
use tokio::time::{sleep, Duration};
use tower_http::cors::CorsLayer;
use tower_http::services::ServeDir;
use tracing::{info, warn};

#[derive(Parser)]
struct Args {
    #[arg(long, default_value = "1")]
    id: u64,
    #[arg(long, default_value = "9001")]
    raft_port: u16,
    #[arg(long, default_value = "8001")]
    http_port: u16,
    #[arg(long, default_value = "")]
    peers: String,
    #[arg(long, default_value = "30")]
    bots: u32,
    #[arg(long)]
    standalone: bool,
    #[arg(long, default_value = "random")]
    agent: String,
    #[arg(long, default_value = "http://127.0.0.1:8002")]
    inference_url: String,
}

// === Game State Machine ===

struct GameStateMachine {
    battles: HashMap<u64, ShowdownBattle>,
    broadcast: broadcast::Sender<SimUpdate>,
}

impl StateMachine for GameStateMachine {
    fn apply(&mut self, _index: u64, command: &[u8]) {
        let action: GameAction = match serde_json::from_slice(command) {
            Ok(a) => a,
            Err(e) => {
                warn!("Failed to deserialize GameAction: {}", e);
                return;
            }
        };

        match action {
            GameAction::CreateBattle {
                battle_id,
                player1,
                player2,
                seed,
            } => {
                let battle = ShowdownBattle::new(battle_id, player1, player2, seed);
                let state = battle.extract_state();
                self.battles.insert(battle_id, battle);
                let _ = self.broadcast.send(SimUpdate::BattleUpdate {
                    battle_id,
                    state,
                });
            }
            GameAction::SubmitMove {
                battle_id,
                player,
                action,
            } => {
                if let Some(battle) = self.battles.get_mut(&battle_id) {
                    battle.submit_move(player, action);
                    let state = battle.extract_state();
                    let _ = self.broadcast.send(SimUpdate::BattleUpdate {
                        battle_id,
                        state,
                    });
                }
            }
        }
    }
}

// === Simulation updates pushed to UI ===

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type")]
enum SimUpdate {
    BattleUpdate {
        battle_id: u64,
        state: BattleState,
    },
    ClusterStatus {
        self_id: u64,
        nodes: Vec<NodeStatus>,
    },
    Stats {
        battles_completed: u32,
        battles_active: u32,
        total_turns: u32,
    },
}

#[derive(Debug, Clone, Serialize)]
struct NodeStatus {
    id: u64,
    role: String,
    term: u64,
    log_length: u64,
    commit_index: u64,
}

// === App State ===

#[derive(Clone)]
struct AppState {
    raft: Arc<Mutex<raft::state::RaftState>>,
    broadcast: broadcast::Sender<SimUpdate>,
}

// === Main ===

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();

    let args = Args::parse();
    let (broadcast_tx, _) = broadcast::channel::<SimUpdate>(4096);

    let game = Arc::new(Mutex::new(GameStateMachine {
        battles: HashMap::new(),
        broadcast: broadcast_tx.clone(),
    }));

    let game_as_sm: Arc<Mutex<dyn StateMachine>> = game.clone();

    // Parse peers
    let mut peer_ids = Vec::new();
    let mut peer_addrs = HashMap::new();
    if !args.peers.is_empty() {
        for pair in args.peers.split(',') {
            let parts: Vec<&str> = pair.split('=').collect();
            if parts.len() == 2 {
                let id: u64 = parts[0].parse().unwrap();
                let addr: SocketAddr = parts[1].parse().unwrap();
                peer_ids.push(id);
                peer_addrs.insert(id, addr);
            }
        }
    }

    let raft_addr: SocketAddr = format!("127.0.0.1:{}", args.raft_port).parse().unwrap();
    let raft_node = Arc::new(
        RaftNode::start(args.id, raft_addr, peer_ids, peer_addrs, game_as_sm).await,
    );

    let app_state = AppState {
        raft: raft_node.state.clone(),
        broadcast: broadcast_tx.clone(),
    };

    // Create agent
    let agent: Arc<dyn BattleAgent> = match args.agent.as_str() {
        "rl" => {
            info!("Using RL agent (inference server: {})", args.inference_url);
            Arc::new(RLAgent::new(&args.inference_url, 0.8))
        }
        _ => {
            info!("Using random agent");
            Arc::new(RandomAgent)
        }
    };

    // Spawn bot simulation. Only the Raft leader actually proposes actions;
    // followers apply committed entries from the leader via the apply_loop.
    let raft_for_bots = raft_node.clone();
    let bot_count = args.bots;
    let agent_for_bots = agent.clone();
    let game_for_bots = game.clone();
    tokio::spawn(async move {
        run_simulation(raft_for_bots, game_for_bots, bot_count, agent_for_bots).await;
    });

    // Spawn cluster status broadcaster. Builds a view of ALL nodes in the
    // cluster (self + peers) so every node's UI shows the full Raft membership
    // even if it's connected to a follower. Also emits Stats here so followers
    // (which don't run run_simulation) still push live counters to the UI.
    let status_state = raft_node.state.clone();
    let status_tx = broadcast_tx.clone();
    let status_game = game.clone();
    tokio::spawn(async move {
        loop {
            sleep(Duration::from_millis(200)).await;

            let (self_id, nodes) = {
                let s = status_state.lock().await;
                let self_role = format!("{:?}", s.role);
                let self_node = NodeStatus {
                    id: s.id,
                    role: self_role.clone(),
                    term: s.current_term,
                    log_length: s.last_log_index(),
                    commit_index: s.commit_index,
                };
                let self_id = s.id;

                // For each peer, infer the role from this node's perspective.
                // If we think there's a leader, mark that peer as Leader. All
                // other peers are Follower from our POV. Exact peer term/logs
                // aren't gossiped in this implementation, so we show the
                // leader's match_index as log_length (how far we've replicated
                // to them) when we're the leader, or 0 otherwise.
                let mut nodes = vec![self_node];
                for peer in &s.peers {
                    let role = if s.leader_id == Some(*peer) {
                        "Leader".to_string()
                    } else {
                        "Follower".to_string()
                    };
                    let peer_log_len = if s.role == NodeRole::Leader {
                        s.match_index.get(peer).copied().unwrap_or(0)
                    } else {
                        0
                    };
                    nodes.push(NodeStatus {
                        id: *peer,
                        role,
                        term: s.current_term,
                        log_length: peer_log_len,
                        commit_index: 0,
                    });
                }
                nodes.sort_by_key(|n| n.id);
                (self_id, nodes)
            };

            let _ = status_tx.send(SimUpdate::ClusterStatus { self_id, nodes });

            // Stats from the state machine, so every node (leader or follower)
            // keeps the UI counters alive.
            let (completed, active, total_turns) = {
                let g = status_game.lock().await;
                let completed = g.battles.values().filter(|b| b.is_ended()).count();
                let active = g.battles.values().filter(|b| b.is_awaiting_moves()).count();
                let turns: u32 = g
                    .battles
                    .values()
                    .map(|b| b.extract_state().turn)
                    .sum();
                (completed, active, turns)
            };
            let _ = status_tx.send(SimUpdate::Stats {
                battles_completed: completed as u32,
                battles_active: active as u32,
                total_turns,
            });
        }
    });

    // HTTP server
    let app = Router::new()
        .route("/ws", get(ws_handler))
        .route("/api/status", get(api_status))
        .fallback_service(ServeDir::new("web/dist"))
        .layer(CorsLayer::permissive())
        .with_state(app_state);

    let http_addr: SocketAddr = format!("0.0.0.0:{}", args.http_port).parse().unwrap();
    info!("HTTP server on {}", http_addr);

    let listener = tokio::net::TcpListener::bind(http_addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}

// === Simulation ===

async fn run_simulation(
    raft_node: Arc<RaftNode>,
    game: Arc<Mutex<GameStateMachine>>,
    num_bots: u32,
    agent: Arc<dyn BattleAgent>,
) {
    let num_battles = num_bots / 2;

    // Outer loop: whenever this node becomes leader, drive the simulation.
    // On leader loss (propose returns NotLeader), fall back to this loop and
    // wait until we are re-elected.
    loop {
        info!("Waiting for leadership on this node...");
        loop {
            sleep(Duration::from_millis(200)).await;
            let s = raft_node.state.lock().await;
            if s.role == NodeRole::Leader {
                break;
            }
        }
        info!("Leader detected. Starting simulation with {} bots.", num_bots);

        let mut round = 0u64;

        'leader: loop {
            round += 1;
            let base_id = round * 100;

            // Create battles via real Raft propose — this replicates to followers
            // and only returns once the entry is committed (or fails).
            for i in 0..num_battles as u64 {
                let bid = base_id + i;
                let p1 = bid * 2 - 1;
                let p2 = bid * 2;

                let action = GameAction::CreateBattle {
                    battle_id: bid,
                    player1: p1,
                    player2: p2,
                    seed: bid + round * 1000,
                };
                if !propose(&raft_node, &action).await {
                    // Lost leadership — bail out and wait to be re-elected.
                    break 'leader;
                }
                sleep(Duration::from_millis(100)).await;
            }

            info!("Round {} — {} battles created", round, num_battles);

            // Run turns
            loop {
                sleep(Duration::from_millis(1500)).await;

                let active_battles: Vec<(u64, BattleState)> = {
                    let g = game.lock().await;
                    g.battles
                        .iter()
                        .filter(|(_, b)| b.is_awaiting_moves())
                        .map(|(&id, b)| (id, b.extract_state()))
                        .collect()
                };

                if active_battles.is_empty() {
                    let (completed, total_turns) = {
                        let g = game.lock().await;
                        let completed = g.battles.values().filter(|b| b.is_ended()).count();
                        let turns: u32 = g
                            .battles
                            .values()
                            .map(|b| b.extract_state().turn)
                            .sum();
                        (completed, turns)
                    };

                    let _ = game.lock().await.broadcast.send(SimUpdate::Stats {
                        battles_completed: completed as u32,
                        battles_active: 0,
                        total_turns,
                    });

                    info!(
                        "Round {} complete. {} battles, {} total turns.",
                        round, completed, total_turns
                    );
                    sleep(Duration::from_secs(5)).await;
                    break; // Start new round
                }

                for (battle_id, state) in &active_battles {
                    let p1_id = state.player1.as_ref().map(|p| p.id).unwrap_or(0);
                    let p2_id = state.player2.as_ref().map(|p| p.id).unwrap_or(0);

                    if let Some(action) = agent.choose_action(state, p1_id) {
                        if !propose(
                            &raft_node,
                            &GameAction::SubmitMove {
                                battle_id: *battle_id,
                                player: p1_id,
                                action,
                            },
                        )
                        .await
                        {
                            break 'leader;
                        }
                    }

                    if let Some(action) = agent.choose_action(state, p2_id) {
                        if !propose(
                            &raft_node,
                            &GameAction::SubmitMove {
                                battle_id: *battle_id,
                                player: p2_id,
                                action,
                            },
                        )
                        .await
                        {
                            break 'leader;
                        }
                    }
                }

                // Broadcast stats
                let (completed, active, total_turns) = {
                    let g = game.lock().await;
                    let completed = g.battles.values().filter(|b| b.is_ended()).count();
                    let active = g.battles.values().filter(|b| b.is_awaiting_moves()).count();
                    let turns: u32 = g
                        .battles
                        .values()
                        .map(|b| b.extract_state().turn)
                        .sum();
                    (completed, active, turns)
                };
                let _ = game.lock().await.broadcast.send(SimUpdate::Stats {
                    battles_completed: completed as u32,
                    battles_active: active as u32,
                    total_turns,
                });
            }
        }
    }
}

/// Propose a GameAction through Raft. Returns true if the entry committed,
/// false if this node is no longer the leader (caller should bail out).
async fn propose(raft_node: &Arc<RaftNode>, action: &GameAction) -> bool {
    let command = serde_json::to_vec(action).unwrap();
    match raft_node.propose(command).await {
        Ok(()) => true,
        Err(ProposeError::NotLeader(_)) => false,
        Err(ProposeError::Timeout) => {
            warn!("Raft propose timed out");
            // Keep going — might just be slow replication.
            true
        }
    }
}

// === HTTP handlers ===

async fn ws_handler(ws: WebSocketUpgrade, State(state): State<AppState>) -> impl IntoResponse {
    ws.on_upgrade(|socket| handle_ws(socket, state))
}

async fn handle_ws(mut socket: WebSocket, state: AppState) {
    let mut rx = state.broadcast.subscribe();

    loop {
        tokio::select! {
            Ok(update) = rx.recv() => {
                let json = serde_json::to_string(&update).unwrap();
                if socket.send(Message::Text(json.into())).await.is_err() {
                    break;
                }
            }
            msg = socket.recv() => {
                match msg {
                    Some(Ok(_)) => {}
                    _ => break,
                }
            }
        }
    }
}

async fn api_status(State(state): State<AppState>) -> impl IntoResponse {
    let s = state.raft.lock().await;
    let status = NodeStatus {
        id: s.id,
        role: format!("{:?}", s.role),
        term: s.current_term,
        log_length: s.last_log_index(),
        commit_index: s.commit_index,
    };
    axum::Json(status)
}
