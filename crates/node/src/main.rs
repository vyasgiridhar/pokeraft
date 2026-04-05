use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::IntoResponse;
use axum::routing::get;
use axum::Router;
use battle_engine::battle::{BattlePhase, BattleState, GameAction};
use battle_engine::data::Pokedex;
use bot::{BattleAgent, RandomAgent};
use clap::Parser;
use raft::node::{RaftNode, StateMachine};
use raft::state::NodeRole;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::Serialize;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use tokio::sync::{broadcast, Mutex};
use tokio::time::{sleep, Duration};
use tower_http::cors::CorsLayer;
use tower_http::services::ServeDir;
use tracing::{info, warn};

#[derive(Parser)]
struct Args {
    /// Node ID (1, 2, or 3)
    #[arg(long, default_value = "1")]
    id: u64,

    /// Raft RPC port
    #[arg(long, default_value = "9001")]
    raft_port: u16,

    /// HTTP/WS port for clients
    #[arg(long, default_value = "8001")]
    http_port: u16,

    /// Peer addresses: "id=host:port,id=host:port"
    #[arg(long, default_value = "")]
    peers: String,

    /// Number of simulated bots
    #[arg(long, default_value = "30")]
    bots: u32,

    /// Run as single-node (no Raft peers, for dev)
    #[arg(long)]
    standalone: bool,
}

// === Game State Machine ===

struct GameStateMachine {
    battles: HashMap<u64, BattleState>,
    pokedex: Arc<Pokedex>,
    broadcast: broadcast::Sender<SimUpdate>,
    next_battle_id: u64,
}

impl StateMachine for GameStateMachine {
    fn apply(&mut self, index: u64, command: &[u8]) {
        let action: GameAction = match serde_json::from_slice(command) {
            Ok(a) => a,
            Err(e) => {
                warn!("Failed to deserialize GameAction: {}", e);
                return;
            }
        };

        match &action {
            GameAction::CreateBattle { battle_id, .. } => {
                self.battles.insert(*battle_id, BattleState::new(*battle_id));
            }
            _ => {}
        }

        let battle_id = match &action {
            GameAction::CreateBattle { battle_id, .. } => *battle_id,
            GameAction::SelectTeam { battle_id, .. } => *battle_id,
            GameAction::SubmitMove { battle_id, .. } => *battle_id,
        };

        if let Some(battle) = self.battles.get_mut(&battle_id) {
            battle.apply(action, &self.pokedex, index);

            let _ = self.broadcast.send(SimUpdate::BattleUpdate {
                battle_id,
                state: battle.clone(),
            });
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
    game: Arc<Mutex<GameStateMachine>>,
    pokedex: Arc<Pokedex>,
    broadcast: broadcast::Sender<SimUpdate>,
}

// === Main ===

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();

    let args = Args::parse();
    let pokedex = Arc::new(Pokedex::load(Path::new("data")).expect("Failed to load Pokemon data"));
    let (broadcast_tx, _) = broadcast::channel::<SimUpdate>(4096);

    let game = Arc::new(Mutex::new(GameStateMachine {
        battles: HashMap::new(),
        pokedex: pokedex.clone(),
        broadcast: broadcast_tx.clone(),
        next_battle_id: 1,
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
    let raft_node = RaftNode::start(args.id, raft_addr, peer_ids, peer_addrs, game_as_sm).await;

    let app_state = AppState {
        raft: raft_node.state.clone(),
        game: game.clone(),
        pokedex: pokedex.clone(),
        broadcast: broadcast_tx.clone(),
    };

    // Spawn bot simulation
    let raft_for_bots = raft_node.state.clone();
    let pokedex_for_bots = pokedex.clone();
    let bot_count = args.bots;
    tokio::spawn(async move {
        run_simulation(raft_for_bots, game.clone(), pokedex_for_bots, bot_count).await;
    });

    // Spawn cluster status broadcaster
    let status_state = raft_node.state.clone();
    let status_tx = broadcast_tx.clone();
    tokio::spawn(async move {
        loop {
            sleep(Duration::from_millis(200)).await;
            let s = status_state.lock().await;
            let status = SimUpdate::ClusterStatus {
                nodes: vec![NodeStatus {
                    id: s.id,
                    role: format!("{:?}", s.role),
                    term: s.current_term,
                    log_length: s.last_log_index(),
                    commit_index: s.commit_index,
                }],
            };
            let _ = status_tx.send(status);
        }
    });

    // HTTP server
    let app = Router::new()
        .route("/ws", get(ws_handler))
        .route("/api/status", get(api_status))
        .route("/api/battles", get(api_battles))
        .fallback_service(ServeDir::new("web/dist"))
        .layer(CorsLayer::permissive())
        .with_state(app_state);

    let http_addr: SocketAddr = format!("0.0.0.0:{}", args.http_port).parse().unwrap();
    info!("HTTP server on {}", http_addr);

    let listener = tokio::net::TcpListener::bind(http_addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}

// === Simulation: bots play automatically ===

async fn run_simulation(
    raft_state: Arc<Mutex<raft::state::RaftState>>,
    game: Arc<Mutex<GameStateMachine>>,
    pokedex: Arc<Pokedex>,
    num_bots: u32,
) {
    // Wait for this node to become leader (or for a leader to exist)
    info!("Waiting for leader before starting simulation...");
    loop {
        sleep(Duration::from_millis(200)).await;
        let s = raft_state.lock().await;
        if s.role == NodeRole::Leader {
            break;
        }
    }
    info!("Leader detected. Starting simulation with {} bots.", num_bots);

    let agent = RandomAgent;
    let mut rng = rand::rngs::StdRng::from_entropy();

    // Create 15 battles (30 bots, paired up)
    let num_battles = num_bots / 2;
    let all_pokemon_ids: Vec<u32> = pokedex.pokemon.iter().map(|p| p.id).collect();

    for battle_id in 1..=num_battles as u64 {
        let p1 = battle_id * 2 - 1;
        let p2 = battle_id * 2;

        // Create battle
        let create = GameAction::CreateBattle {
            battle_id,
            player1: p1,
            player2: p2,
        };
        propose_action(&raft_state, &create).await;
        sleep(Duration::from_millis(50)).await;

        // Select random teams of 3
        let team1: Vec<u32> = all_pokemon_ids.choose_multiple(&mut rng, 3).copied().collect();
        let team2: Vec<u32> = all_pokemon_ids.choose_multiple(&mut rng, 3).copied().collect();

        propose_action(&raft_state, &GameAction::SelectTeam {
            battle_id,
            player: p1,
            team: team1,
        }).await;
        sleep(Duration::from_millis(20)).await;

        propose_action(&raft_state, &GameAction::SelectTeam {
            battle_id,
            player: p2,
            team: team2,
        }).await;
        sleep(Duration::from_millis(20)).await;
    }

    info!("{} battles created. Starting turns...", num_battles);

    // Run turns
    loop {
        // Slow down: one turn per battle per second so you can watch
        sleep(Duration::from_millis(1500)).await;

        let battle_states: Vec<(u64, BattleState)> = {
            let g = game.lock().await;
            g.battles
                .iter()
                .filter(|(_, b)| b.phase == BattlePhase::AwaitingMoves)
                .map(|(&id, b)| (id, b.clone()))
                .collect()
        };

        if battle_states.is_empty() {
            // All battles finished — send stats and create new round
            let (completed, total_turns) = {
                let g = game.lock().await;
                let completed = g.battles.values().filter(|b| b.phase == BattlePhase::Finished).count();
                let turns: u32 = g.battles.values().map(|b| b.turn).sum();
                (completed, turns)
            };

            let _ = game.lock().await.broadcast.send(SimUpdate::Stats {
                battles_completed: completed as u32,
                battles_active: 0,
                total_turns,
            });

            // Pause between rounds
            sleep(Duration::from_secs(5)).await;

            let next_base = {
                let mut g = game.lock().await;
                let base = g.next_battle_id + 100;
                g.next_battle_id = base + num_battles as u64;
                base
            };

            for i in 0..num_battles as u64 {
                let bid = next_base + i;
                let p1 = bid * 2 - 1;
                let p2 = bid * 2;

                propose_action(&raft_state, &GameAction::CreateBattle {
                    battle_id: bid, player1: p1, player2: p2,
                }).await;

                let team1: Vec<u32> = all_pokemon_ids.choose_multiple(&mut rng, 3).copied().collect();
                let team2: Vec<u32> = all_pokemon_ids.choose_multiple(&mut rng, 3).copied().collect();

                propose_action(&raft_state, &GameAction::SelectTeam {
                    battle_id: bid, player: p1, team: team1,
                }).await;
                propose_action(&raft_state, &GameAction::SelectTeam {
                    battle_id: bid, player: p2, team: team2,
                }).await;

                sleep(Duration::from_millis(300)).await;
            }
            continue;
        }

        for (battle_id, state) in &battle_states {
            let p1_id = state.player1.as_ref().map(|p| p.id).unwrap_or(0);
            let p2_id = state.player2.as_ref().map(|p| p.id).unwrap_or(0);

            if let Some(action) = agent.choose_action(state, p1_id) {
                propose_action(&raft_state, &GameAction::SubmitMove {
                    battle_id: *battle_id,
                    player: p1_id,
                    action,
                }).await;
            }

            if let Some(action) = agent.choose_action(state, p2_id) {
                propose_action(&raft_state, &GameAction::SubmitMove {
                    battle_id: *battle_id,
                    player: p2_id,
                    action,
                }).await;
            }
        }

        // Broadcast stats
        let (completed, active, total_turns) = {
            let g = game.lock().await;
            let completed = g.battles.values().filter(|b| b.phase == BattlePhase::Finished).count();
            let active = g.battles.values().filter(|b| b.phase == BattlePhase::AwaitingMoves).count();
            let turns: u32 = g.battles.values().map(|b| b.turn).sum();
            (completed, active, turns)
        };
        let _ = game.lock().await.broadcast.send(SimUpdate::Stats {
            battles_completed: completed as u32,
            battles_active: active as u32,
            total_turns,
        });
    }
}

async fn propose_action(raft_state: &Arc<Mutex<raft::state::RaftState>>, action: &GameAction) {
    let command = serde_json::to_vec(action).unwrap();

    // Direct apply since we're the leader — propose through Raft log
    let mut s = raft_state.lock().await;
    if s.role != NodeRole::Leader {
        return;
    }
    let index = s.last_log_index() + 1;
    let term = s.current_term;
    s.log.push(raft::state::LogEntry {
        term,
        index,
        command,
    });
    s.commit_index = index;
}

// === HTTP handlers ===

async fn ws_handler(ws: WebSocketUpgrade, State(state): State<AppState>) -> impl IntoResponse {
    ws.on_upgrade(|socket| handle_ws(socket, state))
}

async fn handle_ws(mut socket: WebSocket, state: AppState) {
    let mut rx = state.broadcast.subscribe();

    // Send initial state dump
    {
        let g = state.game.lock().await;
        for (id, battle) in &g.battles {
            let msg = SimUpdate::BattleUpdate {
                battle_id: *id,
                state: battle.clone(),
            };
            let json = serde_json::to_string(&msg).unwrap();
            if socket.send(Message::Text(json.into())).await.is_err() {
                return;
            }
        }
    }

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
                    Some(Ok(_)) => {} // ignore client messages for now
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

async fn api_battles(State(state): State<AppState>) -> impl IntoResponse {
    let g = state.game.lock().await;
    let battles: Vec<&BattleState> = g.battles.values().collect();
    axum::Json(serde_json::to_value(&battles).unwrap())
}
