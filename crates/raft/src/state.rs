use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::time::{Duration, Instant};

pub type NodeId = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeRole {
    Follower,
    Candidate,
    Leader,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogEntry {
    pub term: u64,
    pub index: u64,
    pub command: Vec<u8>,
}

pub struct RaftState {
    // identity
    pub id: NodeId,
    pub role: NodeRole,
    pub peers: Vec<NodeId>,
    pub peer_addrs: HashMap<NodeId, SocketAddr>,

    // persistent state (paper §5.2)
    pub current_term: u64,
    pub voted_for: Option<NodeId>,
    pub log: Vec<LogEntry>,

    // volatile state
    pub commit_index: u64,
    pub last_applied: u64,

    // leader-only state (reinitialized after election)
    pub next_index: HashMap<NodeId, u64>,
    pub match_index: HashMap<NodeId, u64>,

    // timing
    pub last_heartbeat: Instant,
    pub election_timeout: Duration,

    // who we think the leader is (for client redirects)
    pub leader_id: Option<NodeId>,

    // commit notification: log_index → sender
    pub pending_commits: HashMap<u64, tokio::sync::oneshot::Sender<()>>,
}

impl RaftState {
    pub fn new(
        id: NodeId,
        peers: Vec<NodeId>,
        peer_addrs: HashMap<NodeId, SocketAddr>,
    ) -> Self {
        Self {
            id,
            role: NodeRole::Follower,
            peers,
            peer_addrs,
            current_term: 0,
            voted_for: None,
            log: Vec::new(),
            commit_index: 0,
            last_applied: 0,
            next_index: HashMap::new(),
            match_index: HashMap::new(),
            last_heartbeat: Instant::now(),
            election_timeout: random_timeout(),
            leader_id: None,
            pending_commits: HashMap::new(),
        }
    }

    pub fn last_log_index(&self) -> u64 {
        self.log.last().map(|e| e.index).unwrap_or(0)
    }

    pub fn last_log_term(&self) -> u64 {
        self.log.last().map(|e| e.term).unwrap_or(0)
    }

    pub fn log_term_at(&self, index: u64) -> u64 {
        if index == 0 {
            return 0;
        }
        self.log
            .iter()
            .find(|e| e.index == index)
            .map(|e| e.term)
            .unwrap_or(0)
    }

    pub fn become_follower(&mut self, term: u64) {
        self.current_term = term;
        self.role = NodeRole::Follower;
        self.voted_for = None;
        self.reset_election_timer();
    }

    pub fn become_candidate(&mut self) {
        self.current_term += 1;
        self.role = NodeRole::Candidate;
        self.voted_for = Some(self.id);
        self.leader_id = None;
        self.reset_election_timer();
    }

    pub fn become_leader(&mut self) {
        self.role = NodeRole::Leader;
        self.leader_id = Some(self.id);

        // reinitialize leader state (paper §5.3)
        let next = self.last_log_index() + 1;
        self.next_index.clear();
        self.match_index.clear();
        for &peer in &self.peers {
            self.next_index.insert(peer, next);
            self.match_index.insert(peer, 0);
        }
    }

    pub fn reset_election_timer(&mut self) {
        self.last_heartbeat = Instant::now();
        self.election_timeout = random_timeout();
    }

    pub fn election_timed_out(&self) -> bool {
        self.last_heartbeat.elapsed() >= self.election_timeout
    }
}

pub fn random_timeout() -> Duration {
    use rand::Rng;
    let ms = rand::thread_rng().gen_range(150..=300);
    Duration::from_millis(ms)
}
