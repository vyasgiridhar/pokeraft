use raft::node::{RaftNode, StateMachine};
use raft::state::NodeRole;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::sync::Mutex;
use tokio::time::{sleep, Duration};

struct TestStateMachine {
    applied: Vec<(u64, Vec<u8>)>,
}

impl StateMachine for TestStateMachine {
    fn apply(&mut self, index: u64, command: &[u8]) {
        self.applied.push((index, command.to_vec()));
    }
}

fn cluster_addrs(base_port: u16) -> (Vec<SocketAddr>, HashMap<u64, SocketAddr>) {
    let addrs = vec![
        format!("127.0.0.1:{}", base_port).parse::<SocketAddr>().unwrap(),
        format!("127.0.0.1:{}", base_port + 1).parse().unwrap(),
        format!("127.0.0.1:{}", base_port + 2).parse().unwrap(),
    ];
    let mut map = HashMap::new();
    for (i, addr) in addrs.iter().enumerate() {
        map.insert(i as u64 + 1, *addr);
    }
    (addrs, map)
}

async fn start_cluster(base_port: u16) -> Vec<(RaftNode, Arc<Mutex<TestStateMachine>>)> {
    let (addrs, addr_map) = cluster_addrs(base_port);
    let mut nodes = Vec::new();

    for i in 0..3u64 {
        let id = i + 1;
        let peers: Vec<u64> = (1..=3).filter(|&p| p != id).collect();
        let mut peer_addrs = addr_map.clone();
        peer_addrs.remove(&id);

        let sm = Arc::new(Mutex::new(TestStateMachine { applied: Vec::new() }));
        let sm_trait: Arc<Mutex<dyn StateMachine>> = sm.clone();

        let node = RaftNode::start(id, addrs[i as usize], peers, peer_addrs, sm_trait).await;
        nodes.push((node, sm));
    }

    nodes
}

async fn find_leader(nodes: &[(RaftNode, Arc<Mutex<TestStateMachine>>)]) -> Option<usize> {
    for (i, (node, _)) in nodes.iter().enumerate() {
        let s = node.state.lock().await;
        if s.role == NodeRole::Leader {
            return Some(i);
        }
    }
    None
}

#[tokio::test]
async fn test_leader_election() {
    let nodes = start_cluster(19010).await;

    // Wait for election (max 2 seconds)
    let mut leader = None;
    for _ in 0..40 {
        sleep(Duration::from_millis(50)).await;
        leader = find_leader(&nodes).await;
        if leader.is_some() {
            break;
        }
    }

    assert!(leader.is_some(), "A leader should be elected within 2 seconds");

    let leader_idx = leader.unwrap();
    let s = nodes[leader_idx].0.state.lock().await;
    println!("Leader: node {} (term {})", s.id, s.current_term);
    assert!(s.current_term >= 1);
}

#[tokio::test]
async fn test_log_replication() {
    let nodes = start_cluster(19020).await;

    // Wait for leader
    sleep(Duration::from_secs(1)).await;

    let leader_idx = find_leader(&nodes).await.expect("no leader elected");
    println!("Leader: node {}", leader_idx + 1);

    // Propose a command through the leader
    let command = b"hello raft".to_vec();
    let result = nodes[leader_idx].0.propose(command.clone()).await;
    assert!(result.is_ok(), "Propose should succeed on leader");

    // Wait for replication
    sleep(Duration::from_millis(500)).await;

    // Check all state machines received the command
    for (i, (_, sm)) in nodes.iter().enumerate() {
        let sm = sm.lock().await;
        println!(
            "Node {} applied {} entries: {:?}",
            i + 1,
            sm.applied.len(),
            sm.applied.iter().map(|(idx, cmd)| (idx, String::from_utf8_lossy(cmd).to_string())).collect::<Vec<_>>()
        );
        assert!(
            sm.applied.len() >= 1,
            "Node {} should have applied the command",
            i + 1
        );
        assert_eq!(sm.applied[0].1, command, "Command should match on node {}", i + 1);
    }
}
