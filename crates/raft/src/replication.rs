use crate::rpc::{AppendEntriesArgs, AppendEntriesReply, RaftMessage};
use crate::state::{NodeId, NodeRole, RaftState};

/// Handle an incoming AppendEntries RPC (paper §5.3)
pub fn handle_append_entries(state: &mut RaftState, args: AppendEntriesArgs) -> AppendEntriesReply {
    // Rule: if RPC term > currentTerm, step down
    if args.term > state.current_term {
        state.become_follower(args.term);
    }

    // Reject if stale term
    if args.term < state.current_term {
        return AppendEntriesReply {
            term: state.current_term,
            success: false,
            match_index: 0,
        };
    }

    // Valid leader — reset election timer, record leader
    state.reset_election_timer();
    state.leader_id = Some(args.leader_id);

    // If we're a candidate and receive AppendEntries from current term leader, step down
    if state.role == NodeRole::Candidate {
        state.become_follower(args.term);
    }

    // Log consistency check (§5.3):
    // If prev_log_index > 0, check that we have an entry at that index with matching term
    if args.prev_log_index > 0 {
        let our_term = state.log_term_at(args.prev_log_index);
        if our_term == 0 && args.prev_log_index > state.last_log_index() {
            // We don't have this entry at all
            return AppendEntriesReply {
                term: state.current_term,
                success: false,
                match_index: state.last_log_index(),
            };
        }
        if our_term != args.prev_log_term {
            // Term mismatch — delete this entry and everything after it
            state.log.retain(|e| e.index < args.prev_log_index);
            return AppendEntriesReply {
                term: state.current_term,
                success: false,
                match_index: state.last_log_index(),
            };
        }
    }

    // Append new entries, replacing any conflicts
    for entry in &args.entries {
        let existing_term = state.log_term_at(entry.index);
        if existing_term != 0 && existing_term != entry.term {
            // Conflict — remove this and all following
            state.log.retain(|e| e.index < entry.index);
        }
        if state.log_term_at(entry.index) == 0 {
            state.log.push(entry.clone());
        }
    }

    // Update commit index
    if args.leader_commit > state.commit_index {
        let last_new = args
            .entries
            .last()
            .map(|e| e.index)
            .unwrap_or(args.prev_log_index);
        state.commit_index = args.leader_commit.min(last_new.max(state.commit_index));
    }

    AppendEntriesReply {
        term: state.current_term,
        success: true,
        match_index: state.last_log_index(),
    }
}

/// Build an AppendEntries RPC for a specific peer.
pub fn make_append_entries(state: &RaftState, peer: NodeId) -> RaftMessage {
    let next = *state.next_index.get(&peer).unwrap_or(&1);

    let prev_log_index = if next > 1 { next - 1 } else { 0 };
    let prev_log_term = state.log_term_at(prev_log_index);

    let entries: Vec<_> = state
        .log
        .iter()
        .filter(|e| e.index >= next)
        .cloned()
        .collect();

    RaftMessage::AppendEntries(AppendEntriesArgs {
        term: state.current_term,
        leader_id: state.id,
        prev_log_index,
        prev_log_term,
        entries,
        leader_commit: state.commit_index,
    })
}

/// After receiving a successful AppendEntriesReply from a peer,
/// update leader state and check if we can advance commit_index.
pub fn handle_append_response(
    state: &mut RaftState,
    peer: NodeId,
    reply: &AppendEntriesReply,
) {
    if reply.term > state.current_term {
        state.become_follower(reply.term);
        return;
    }

    if reply.success {
        state.match_index.insert(peer, reply.match_index);
        state.next_index.insert(peer, reply.match_index + 1);
        try_advance_commit(state);
    } else {
        // Decrement next_index and retry on next heartbeat
        let next = state.next_index.get(&peer).copied().unwrap_or(1);
        if next > 1 {
            // Use the follower's match_index hint for faster backtracking
            let new_next = if reply.match_index > 0 {
                reply.match_index + 1
            } else {
                next - 1
            };
            state.next_index.insert(peer, new_next.max(1));
        }
    }
}

/// Check if we can advance commit_index (paper §5.3, §5.4.2)
fn try_advance_commit(state: &mut RaftState) {
    let total = state.peers.len() + 1; // +1 for self
    let majority = total / 2 + 1;

    // Find the highest N where:
    //   N > commit_index AND
    //   majority of match_index >= N AND
    //   log[N].term == current_term
    for n in (state.commit_index + 1..=state.last_log_index()).rev() {
        let term_at_n = state.log_term_at(n);
        if term_at_n != state.current_term {
            continue; // only commit entries from current term (§5.4.2)
        }

        let mut count = 1; // count self
        for &peer in &state.peers {
            if state.match_index.get(&peer).copied().unwrap_or(0) >= n {
                count += 1;
            }
        }

        if count >= majority {
            state.commit_index = n;
            // Notify pending commit waiters
            notify_commits(state);
            break;
        }
    }
}

fn notify_commits(state: &mut RaftState) {
    let committed: Vec<u64> = state
        .pending_commits
        .keys()
        .filter(|&&idx| idx <= state.commit_index)
        .copied()
        .collect();

    for idx in committed {
        if let Some(tx) = state.pending_commits.remove(&idx) {
            let _ = tx.send(());
        }
    }
}
