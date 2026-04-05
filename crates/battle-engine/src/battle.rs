use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::damage::{accuracy_check, calculate_damage};
use crate::data::Pokedex;
use crate::types::effectiveness;

pub type PlayerId = u64;
pub type PokemonSlot = usize;

const LEVEL: u16 = 50;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BattleAction {
    Attack { move_index: usize },
    Switch { slot: PokemonSlot },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum GameAction {
    CreateBattle { battle_id: u64, player1: PlayerId, player2: PlayerId },
    SelectTeam { battle_id: u64, player: PlayerId, team: Vec<u32> },
    SubmitMove { battle_id: u64, player: PlayerId, action: BattleAction },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BattlePokemon {
    pub pokemon_id: u32,
    pub current_hp: u16,
    pub max_hp: u16,
    pub is_fainted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayerState {
    pub id: PlayerId,
    pub team: Vec<BattlePokemon>,
    pub active: PokemonSlot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BattlePhase {
    TeamSelect,
    AwaitingMoves,
    Finished,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BattleState {
    pub id: u64,
    pub player1: Option<PlayerState>,
    pub player2: Option<PlayerState>,
    pub phase: BattlePhase,
    pub turn: u32,
    pub log: Vec<String>,
    pub winner: Option<PlayerId>,
    pending_p1: Option<BattleAction>,
    pending_p2: Option<BattleAction>,
}

impl BattleState {
    pub fn new(id: u64) -> Self {
        Self {
            id,
            player1: None,
            player2: None,
            phase: BattlePhase::TeamSelect,
            turn: 0,
            log: Vec::new(),
            winner: None,
            pending_p1: None,
            pending_p2: None,
        }
    }

    pub fn apply(&mut self, action: GameAction, pokedex: &Pokedex, rng_seed: u64) {
        match action {
            GameAction::CreateBattle { .. } => {
                // handled at the GameStateMachine level, not here
            }
            GameAction::SelectTeam { player, team, .. } => {
                self.apply_team_select(player, team, pokedex);
            }
            GameAction::SubmitMove { player, action, .. } => {
                self.apply_move(player, action, pokedex, rng_seed);
            }
        }
    }

    fn apply_team_select(&mut self, player: PlayerId, team_ids: Vec<u32>, pokedex: &Pokedex) {
        if self.phase != BattlePhase::TeamSelect {
            return;
        }

        let team: Vec<BattlePokemon> = team_ids
            .iter()
            .filter_map(|&id| {
                let poke = pokedex.find_pokemon_by_id(id)?;
                let hp = poke.stats.actual_hp(LEVEL);
                Some(BattlePokemon {
                    pokemon_id: id,
                    current_hp: hp,
                    max_hp: hp,
                    is_fainted: false,
                })
            })
            .collect();

        if team.is_empty() {
            return;
        }

        let first_name = pokedex
            .find_pokemon_by_id(team[0].pokemon_id)
            .map(|p| p.name.as_str())
            .unwrap_or("???");

        let state = PlayerState {
            id: player,
            team,
            active: 0,
        };

        if self.player1.is_none() {
            self.log.push(format!("Player {} chose their team! {} is up first.", player, first_name));
            self.player1 = Some(state);
        } else if self.player2.is_none() {
            self.log.push(format!("Player {} chose their team! {} is up first.", player, first_name));
            self.player2 = Some(state);
        } else {
            return; // both already set
        }

        if self.player1.is_some() && self.player2.is_some() {
            self.phase = BattlePhase::AwaitingMoves;
            self.log.push("Battle start!".into());
        }
    }

    fn apply_move(
        &mut self,
        player: PlayerId,
        action: BattleAction,
        pokedex: &Pokedex,
        rng_seed: u64,
    ) {
        if self.phase != BattlePhase::AwaitingMoves {
            return;
        }

        let is_p1 = self.player1.as_ref().map(|p| p.id) == Some(player);
        let is_p2 = self.player2.as_ref().map(|p| p.id) == Some(player);

        if is_p1 && self.pending_p1.is_none() {
            self.pending_p1 = Some(action);
        } else if is_p2 && self.pending_p2.is_none() {
            self.pending_p2 = Some(action);
        } else {
            return; // unknown player or already submitted
        }

        if self.pending_p1.is_some() && self.pending_p2.is_some() {
            self.resolve_turn(pokedex, rng_seed);
        }
    }

    fn resolve_turn(&mut self, pokedex: &Pokedex, rng_seed: u64) {
        let mut rng = StdRng::seed_from_u64(rng_seed);

        let p1_action = self.pending_p1.take().unwrap();
        let p2_action = self.pending_p2.take().unwrap();

        self.turn += 1;

        // Determine move order: priority first, then speed, then rng tiebreak
        let p1_priority = move_priority(&p1_action, self.player1.as_ref().unwrap(), pokedex);
        let p2_priority = move_priority(&p2_action, self.player2.as_ref().unwrap(), pokedex);

        let p1_speed = active_speed(self.player1.as_ref().unwrap(), pokedex);
        let p2_speed = active_speed(self.player2.as_ref().unwrap(), pokedex);

        let p1_goes_first = if p1_priority != p2_priority {
            p1_priority > p2_priority
        } else if p1_speed != p2_speed {
            p1_speed > p2_speed
        } else {
            rng.r#gen::<bool>()
        };

        let (first, second) = if p1_goes_first {
            (TurnSide::P1, TurnSide::P2)
        } else {
            (TurnSide::P2, TurnSide::P1)
        };

        let first_action = if p1_goes_first { &p1_action } else { &p2_action };
        let second_action = if p1_goes_first { &p2_action } else { &p1_action };

        // Execute first move
        self.execute_action(first, first_action.clone(), pokedex, &mut rng);

        // Execute second move only if that side's active Pokemon hasn't fainted
        if !self.active_fainted(second) {
            self.execute_action(second, second_action.clone(), pokedex, &mut rng);
        }

        // Auto-switch fainted Pokemon
        self.auto_switch_fainted(TurnSide::P1, pokedex);
        self.auto_switch_fainted(TurnSide::P2, pokedex);

        // Check win condition
        if self.is_team_wiped(TurnSide::P1) {
            let winner_id = self.player2.as_ref().unwrap().id;
            self.winner = Some(winner_id);
            self.phase = BattlePhase::Finished;
            self.log.push(format!("Player {} wins!", winner_id));
        } else if self.is_team_wiped(TurnSide::P2) {
            let winner_id = self.player1.as_ref().unwrap().id;
            self.winner = Some(winner_id);
            self.phase = BattlePhase::Finished;
            self.log.push(format!("Player {} wins!", winner_id));
        }
    }

    fn execute_action(
        &mut self,
        side: TurnSide,
        action: BattleAction,
        pokedex: &Pokedex,
        rng: &mut StdRng,
    ) {
        match action {
            BattleAction::Switch { slot } => {
                let player = self.get_player_mut(side);
                if slot < player.team.len() && !player.team[slot].is_fainted {
                    player.active = slot;
                    let name = pokedex
                        .find_pokemon_by_id(player.team[slot].pokemon_id)
                        .map(|p| p.name.as_str())
                        .unwrap_or("???");
                    let pid = player.id;
                    self.log.push(format!("Player {} sent out {}!", pid, name));
                }
            }
            BattleAction::Attack { move_index } => {
                // Gather phase: read everything we need into locals
                let (atk_id, _atk_pid, def_id) = {
                    let attacker = self.get_player(side);
                    let defender = self.get_player(side.other());
                    let atk_mon = &attacker.team[attacker.active];
                    let def_mon = &defender.team[defender.active];
                    (atk_mon.pokemon_id, attacker.id, def_mon.pokemon_id)
                };

                let atk_template = match pokedex.find_pokemon_by_id(atk_id) {
                    Some(p) => p,
                    None => return,
                };
                let def_template = match pokedex.find_pokemon_by_id(def_id) {
                    Some(p) => p,
                    None => return,
                };

                let move_name = match atk_template.moves.get(move_index) {
                    Some(n) => n.clone(),
                    None => return,
                };
                let mv = match pokedex.find_move(&move_name) {
                    Some(m) => m,
                    None => return,
                };

                let atk_name = &atk_template.name;
                let def_name = &def_template.name;

                // Accuracy check
                let acc_roll: f64 = rng.r#gen();
                if !accuracy_check(mv, acc_roll) {
                    self.log.push(format!("{} used {}! But it missed!", atk_name, move_name));
                    return;
                }

                // Damage calc
                let dmg_roll: f64 = rng.gen_range(0.85..=1.0);
                let damage = calculate_damage(
                    atk_template,
                    def_template,
                    mv,
                    &pokedex.type_chart,
                    dmg_roll,
                    LEVEL,
                );

                // Type effectiveness for log message
                let type_eff = effectiveness(&pokedex.type_chart, mv.move_type, &def_template.types);
                let eff_msg = if type_eff == 0.0 {
                    " It had no effect."
                } else if type_eff < 1.0 {
                    " It's not very effective..."
                } else if type_eff > 1.0 {
                    " It's super effective!"
                } else {
                    ""
                };

                self.log.push(format!(
                    "{} used {}!{} ({} damage)",
                    atk_name, move_name, eff_msg, damage
                ));

                // Apply phase: mutate defender HP
                let defender = self.get_player_mut(side.other());
                let def_mon = &mut defender.team[defender.active];
                def_mon.current_hp = def_mon.current_hp.saturating_sub(damage);
                if def_mon.current_hp == 0 {
                    def_mon.is_fainted = true;
                    let fainted_name = def_name.to_string();
                    self.log.push(format!("{} fainted!", fainted_name));
                }
            }
        }
    }

    fn auto_switch_fainted(&mut self, side: TurnSide, pokedex: &Pokedex) {
        let player = self.get_player(side);
        if !player.team[player.active].is_fainted {
            return;
        }

        let next = player.team.iter().position(|p| !p.is_fainted);
        if let Some(slot) = next {
            let name = pokedex
                .find_pokemon_by_id(player.team[slot].pokemon_id)
                .map(|p| p.name.as_str())
                .unwrap_or("???")
                .to_string();
            let pid = player.id;
            let player = self.get_player_mut(side);
            player.active = slot;
            self.log.push(format!("Player {} sent out {}!", pid, name));
        }
    }

    fn active_fainted(&self, side: TurnSide) -> bool {
        let player = self.get_player(side);
        player.team[player.active].is_fainted
    }

    fn is_team_wiped(&self, side: TurnSide) -> bool {
        let player = self.get_player(side);
        player.team.iter().all(|p| p.is_fainted)
    }

    fn get_player(&self, side: TurnSide) -> &PlayerState {
        match side {
            TurnSide::P1 => self.player1.as_ref().unwrap(),
            TurnSide::P2 => self.player2.as_ref().unwrap(),
        }
    }

    fn get_player_mut(&mut self, side: TurnSide) -> &mut PlayerState {
        match side {
            TurnSide::P1 => self.player1.as_mut().unwrap(),
            TurnSide::P2 => self.player2.as_mut().unwrap(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum TurnSide {
    P1,
    P2,
}

impl TurnSide {
    fn other(self) -> Self {
        match self {
            TurnSide::P1 => TurnSide::P2,
            TurnSide::P2 => TurnSide::P1,
        }
    }
}

fn move_priority(action: &BattleAction, player: &PlayerState, pokedex: &Pokedex) -> i8 {
    match action {
        BattleAction::Switch { .. } => 6, // switching always goes first
        BattleAction::Attack { move_index } => {
            let mon = &player.team[player.active];
            pokedex
                .find_pokemon_by_id(mon.pokemon_id)
                .and_then(|poke| poke.moves.get(*move_index))
                .and_then(|name| pokedex.find_move(name))
                .map(|mv| mv.priority)
                .unwrap_or(0)
        }
    }
}

fn active_speed(player: &PlayerState, pokedex: &Pokedex) -> u16 {
    let mon = &player.team[player.active];
    pokedex
        .find_pokemon_by_id(mon.pokemon_id)
        .map(|p| p.stats.speed)
        .unwrap_or(0)
}
