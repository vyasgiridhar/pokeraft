use battle_engine::battle::{BattleAction, BattleState, BattlePhase, PlayerId};
use rand::Rng;

pub trait BattleAgent {
    fn choose_action(&self, state: &BattleState, player: PlayerId) -> Option<BattleAction>;
}

pub struct RandomAgent;

impl BattleAgent for RandomAgent {
    fn choose_action(&self, state: &BattleState, player: PlayerId) -> Option<BattleAction> {
        if state.phase != BattlePhase::AwaitingMoves {
            return None;
        }

        let player_state = if state.player1.as_ref().map(|p| p.id) == Some(player) {
            state.player1.as_ref()?
        } else if state.player2.as_ref().map(|p| p.id) == Some(player) {
            state.player2.as_ref()?
        } else {
            return None;
        };

        let active = &player_state.team[player_state.active];
        if active.is_fainted {
            // pick first alive to switch to
            let slot = player_state.team.iter().position(|p| !p.is_fainted)?;
            return Some(BattleAction::Switch { slot });
        }

        // pick a random attack (0..3 moves per pokemon)
        let mut rng = rand::thread_rng();
        let move_index = rng.gen_range(0..3);
        Some(BattleAction::Attack { move_index })
    }
}
