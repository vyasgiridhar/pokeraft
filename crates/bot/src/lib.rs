use battle_engine::battle::{BattleAction, BattlePhase, BattleState, PlayerId};
use rand::Rng;
use serde::{Deserialize, Serialize};
use tracing::warn;

pub trait BattleAgent: Send + Sync {
    fn choose_action(&self, state: &BattleState, player: PlayerId) -> Option<BattleAction>;
}

// === Random Agent ===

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

        // If active is fainted, must switch
        if active.is_fainted {
            let slot = player_state
                .team
                .iter()
                .position(|p| !p.is_fainted && p.current_hp > 0)?;
            return Some(BattleAction::Switch { slot });
        }

        let mut rng = rand::thread_rng();

        // Pick random legal move (with PP > 0) or switch
        let usable_moves: Vec<usize> = active
            .moves
            .iter()
            .enumerate()
            .filter(|(_, m)| m.pp > 0 && !m.disabled)
            .map(|(i, _)| i)
            .collect();

        let alive_switches: Vec<usize> = player_state
            .team
            .iter()
            .enumerate()
            .filter(|(i, p)| *i != player_state.active && !p.is_fainted && p.current_hp > 0)
            .map(|(i, _)| i)
            .collect();

        // 80% chance to attack, 20% to switch (if options exist)
        if !usable_moves.is_empty() && (alive_switches.is_empty() || rng.gen_range(0..5) > 0) {
            let idx = usable_moves[rng.gen_range(0..usable_moves.len())];
            Some(BattleAction::Attack { move_index: idx })
        } else if !alive_switches.is_empty() {
            let slot = alive_switches[rng.gen_range(0..alive_switches.len())];
            Some(BattleAction::Switch { slot })
        } else {
            Some(BattleAction::Default)
        }
    }
}

// === RL Agent (calls Python inference server) ===

#[derive(Serialize)]
struct PredictRequest {
    battle_state: serde_json::Value,
    player_id: u64,
    battle_id: u64,
}

#[derive(Deserialize)]
struct PredictResponse {
    action_type: String,
    index: usize,
    #[allow(dead_code)]
    raw_action: usize,
    #[allow(dead_code)]
    inference_ms: f64,
}

pub struct RLAgent {
    client: reqwest::Client,
    server_url: String,
    _temperature: f64,
}

impl RLAgent {
    pub fn new(server_url: &str, temperature: f64) -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(10))
                .build()
                .unwrap(),
            server_url: server_url.to_string(),
            _temperature: temperature,
        }
    }

    fn predict_sync(&self, state: &BattleState, player: PlayerId) -> Option<BattleAction> {
        let state_json = serde_json::to_value(state).ok()?;
        let req = PredictRequest {
            battle_state: state_json,
            player_id: player,
            battle_id: state.id,
        };

        let url = format!("{}/predict", self.server_url);
        let client = self.client.clone();

        let resp: PredictResponse = tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current().block_on(async {
                client
                    .post(&url)
                    .json(&req)
                    .send()
                    .await?
                    .json::<PredictResponse>()
                    .await
            })
        })
        .ok()?;

        match resp.action_type.as_str() {
            "Attack" => Some(BattleAction::Attack {
                move_index: resp.index,
            }),
            "Switch" => Some(BattleAction::Switch { slot: resp.index }),
            "Tera" => Some(BattleAction::Tera {
                move_index: resp.index,
            }),
            _ => Some(BattleAction::Default),
        }
    }
}

impl BattleAgent for RLAgent {
    fn choose_action(&self, state: &BattleState, player: PlayerId) -> Option<BattleAction> {
        if state.phase != BattlePhase::AwaitingMoves {
            return None;
        }

        match self.predict_sync(state, player) {
            Some(action) => Some(action),
            None => {
                warn!("RL inference failed, falling back to random");
                RandomAgent.choose_action(state, player)
            }
        }
    }
}
