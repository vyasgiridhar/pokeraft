use crate::rpc::{RaftMessage, RequestVoteArgs, RequestVoteReply};
use crate::state::RaftState;

/// Handle an incoming RequestVote RPC (paper §5.2)
pub fn handle_request_vote(state: &mut RaftState, args: RequestVoteArgs) -> RequestVoteReply {
    // Rule: if RPC term > currentTerm, step down
    if args.term > state.current_term {
        state.become_follower(args.term);
    }

    // Reject if stale term
    if args.term < state.current_term {
        return RequestVoteReply {
            term: state.current_term,
            vote_granted: false,
        };
    }

    // Grant vote if: (a) haven't voted or already voted for this candidate
    //                (b) candidate's log is at least as up-to-date as ours
    let can_vote = state.voted_for.is_none() || state.voted_for == Some(args.candidate_id);

    // Log up-to-date check (§5.4.1):
    // Candidate's log is up-to-date if its last entry has a higher term,
    // or same term with >= index.
    let log_ok = args.last_log_term > state.last_log_term()
        || (args.last_log_term == state.last_log_term()
            && args.last_log_index >= state.last_log_index());

    if can_vote && log_ok {
        state.voted_for = Some(args.candidate_id);
        state.reset_election_timer();
        RequestVoteReply {
            term: state.current_term,
            vote_granted: true,
        }
    } else {
        RequestVoteReply {
            term: state.current_term,
            vote_granted: false,
        }
    }
}

/// Build a RequestVote RPC for this node as candidate.
pub fn make_request_vote(state: &RaftState) -> RaftMessage {
    RaftMessage::RequestVote(RequestVoteArgs {
        term: state.current_term,
        candidate_id: state.id,
        last_log_index: state.last_log_index(),
        last_log_term: state.last_log_term(),
    })
}
