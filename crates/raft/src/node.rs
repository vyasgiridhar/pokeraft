use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Mutex;
use tokio::time::Duration;
use tracing::{debug, info, warn};

use crate::election::{handle_request_vote, make_request_vote};
use crate::replication::{handle_append_entries, handle_append_response, make_append_entries};
use crate::rpc::RaftMessage;
use crate::state::{LogEntry, NodeId, NodeRole, RaftState};
use crate::transport::{recv_message, send_message};

pub type SharedState = Arc<Mutex<RaftState>>;

/// Trait for applying committed log entries to an application state machine.
/// The node crate implements this for GameStateMachine.
pub trait StateMachine: Send + Sync + 'static {
    fn apply(&mut self, index: u64, command: &[u8]);
}

pub struct RaftNode {
    pub state: SharedState,
    pub state_machine: Arc<Mutex<dyn StateMachine>>,
}

impl RaftNode {
    pub async fn start(
        id: NodeId,
        listen_addr: SocketAddr,
        peers: Vec<NodeId>,
        peer_addrs: HashMap<NodeId, SocketAddr>,
        state_machine: Arc<Mutex<dyn StateMachine>>,
    ) -> Self {
        let raft_state = Arc::new(Mutex::new(RaftState::new(id, peers, peer_addrs)));

        let node = Self {
            state: raft_state.clone(),
            state_machine: state_machine.clone(),
        };

        // Spawn TCP listener for peer RPCs
        let s = raft_state.clone();
        let sm = state_machine.clone();
        tokio::spawn(async move {
            run_rpc_server(listen_addr, s, sm).await;
        });

        // Spawn election timer
        let s = raft_state.clone();
        tokio::spawn(async move {
            election_timer_loop(s).await;
        });

        // Spawn heartbeat / replication loop
        let s = raft_state.clone();
        let sm = state_machine.clone();
        tokio::spawn(async move {
            heartbeat_loop(s, sm).await;
        });

        // Spawn apply loop (commits → state machine)
        let s = raft_state.clone();
        let sm = state_machine.clone();
        tokio::spawn(async move {
            apply_loop(s, sm).await;
        });

        info!("Raft node {} started on {}", id, listen_addr);
        node
    }

    /// Submit a command to the Raft log. Returns once committed.
    /// Errors if this node is not the leader.
    pub async fn propose(&self, command: Vec<u8>) -> Result<(), ProposeError> {
        let rx = {
            let mut state = self.state.lock().await;
            if state.role != NodeRole::Leader {
                return Err(ProposeError::NotLeader(state.leader_id));
            }

            let index = state.last_log_index() + 1;
            let entry = LogEntry {
                term: state.current_term,
                index,
                command,
            };
            state.log.push(entry);

            let (tx, rx) = tokio::sync::oneshot::channel();
            state.pending_commits.insert(index, tx);
            rx
        };

        // Wait for commit (or timeout)
        tokio::time::timeout(Duration::from_secs(5), rx)
            .await
            .map_err(|_| ProposeError::Timeout)?
            .map_err(|_| ProposeError::Timeout)
    }
}

#[derive(Debug)]
pub enum ProposeError {
    NotLeader(Option<NodeId>),
    Timeout,
}

// === Background tasks ===

async fn election_timer_loop(state: SharedState) {
    loop {
        tokio::time::sleep(Duration::from_millis(50)).await;

        let should_start_election = {
            let s = state.lock().await;
            s.role != NodeRole::Leader && s.election_timed_out()
        };

        if should_start_election {
            run_election(state.clone()).await;
        }
    }
}

async fn run_election(state: SharedState) {
    let (vote_request, peers, peer_addrs, id) = {
        let mut s = state.lock().await;
        s.become_candidate();
        let req = make_request_vote(&s);
        let peers = s.peers.clone();
        let addrs = s.peer_addrs.clone();
        let id = s.id;
        info!("Node {} starting election for term {}", id, s.current_term);
        (req, peers, addrs, id)
    };

    let mut votes = 1u32; // vote for self
    let majority = (peers.len() + 1) / 2 + 1;

    for peer in &peers {
        let addr = match peer_addrs.get(peer) {
            Some(a) => *a,
            None => continue,
        };

        let response = send_rpc(addr, &vote_request).await;
        match response {
            Some(RaftMessage::RequestVoteResponse(reply)) => {
                let mut s = state.lock().await;
                if reply.term > s.current_term {
                    s.become_follower(reply.term);
                    return;
                }
                if s.role != NodeRole::Candidate {
                    return; // someone else won
                }
                if reply.vote_granted {
                    votes += 1;
                    debug!("Node {} got vote from peer (total: {}/{})", id, votes, majority);
                }
            }
            _ => {} // connection failed, peer down
        }
    }

    let mut s = state.lock().await;
    if s.role == NodeRole::Candidate && votes >= majority as u32 {
        info!("Node {} elected leader for term {} ({} votes)", id, s.current_term, votes);
        s.become_leader();
    }
}

async fn heartbeat_loop(state: SharedState, _state_machine: Arc<Mutex<dyn StateMachine>>) {
    loop {
        tokio::time::sleep(Duration::from_millis(50)).await;

        let (is_leader, peers, peer_addrs, _id) = {
            let s = state.lock().await;
            (
                s.role == NodeRole::Leader,
                s.peers.clone(),
                s.peer_addrs.clone(),
                s.id,
            )
        };

        if !is_leader {
            continue;
        }

        for peer in &peers {
            let addr = match peer_addrs.get(peer) {
                Some(a) => *a,
                None => continue,
            };

            let msg = {
                let s = state.lock().await;
                make_append_entries(&s, *peer)
            };

            let response = send_rpc(addr, &msg).await;
            match response {
                Some(RaftMessage::AppendEntriesResponse(reply)) => {
                    let mut s = state.lock().await;
                    handle_append_response(&mut s, *peer, &reply);
                }
                _ => {} // peer unreachable
            }
        }
    }
}

async fn apply_loop(state: SharedState, state_machine: Arc<Mutex<dyn StateMachine>>) {
    loop {
        tokio::time::sleep(Duration::from_millis(10)).await;

        let entries_to_apply = {
            let mut s = state.lock().await;
            let mut entries = Vec::new();
            while s.last_applied < s.commit_index {
                s.last_applied += 1;
                if let Some(entry) = s.log.iter().find(|e| e.index == s.last_applied) {
                    entries.push((entry.index, entry.command.clone()));
                }
            }
            entries
        };

        if !entries_to_apply.is_empty() {
            let mut sm = state_machine.lock().await;
            for (index, command) in entries_to_apply {
                sm.apply(index, &command);
            }
        }
    }
}

async fn run_rpc_server(
    addr: SocketAddr,
    state: SharedState,
    _state_machine: Arc<Mutex<dyn StateMachine>>,
) {
    let listener = TcpListener::bind(addr).await.unwrap();
    info!("Raft RPC listening on {}", addr);

    loop {
        let (stream, _) = match listener.accept().await {
            Ok(conn) => conn,
            Err(e) => {
                warn!("Accept failed: {}", e);
                continue;
            }
        };

        let s = state.clone();
        tokio::spawn(async move {
            handle_rpc_connection(stream, s).await;
        });
    }
}

async fn handle_rpc_connection(mut stream: TcpStream, state: SharedState) {
    let msg = match recv_message(&mut stream).await {
        Ok(m) => m,
        Err(_) => return,
    };

    let response = {
        let mut s = state.lock().await;
        match msg {
            RaftMessage::RequestVote(args) => {
                let reply = handle_request_vote(&mut s, args);
                RaftMessage::RequestVoteResponse(reply)
            }
            RaftMessage::AppendEntries(args) => {
                let reply = handle_append_entries(&mut s, args);
                RaftMessage::AppendEntriesResponse(reply)
            }
            other => {
                warn!("Unexpected message on RPC server: {:?}", other);
                return;
            }
        }
    };

    let _ = send_message(&mut stream, &response).await;
}

async fn send_rpc(addr: SocketAddr, msg: &RaftMessage) -> Option<RaftMessage> {
    let mut stream = TcpStream::connect(addr).await.ok()?;
    send_message(&mut stream, msg).await.ok()?;
    recv_message(&mut stream).await.ok()
}
