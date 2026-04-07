//! Adapter layer: wraps pokemon-showdown-rs Battle with a simpler API
//! for the Raft state machine, bot agents, and inference server.

use pokemon_showdown::battle::TeamFormat;
use pokemon_showdown::dex::Dex;
use pokemon_showdown::team_generator;
use pokemon_showdown::{Battle, BattleOptions, PlayerOptions, SideID, PRNGSeed, PRNG, ID};
use serde::{Deserialize, Serialize};
use std::panic::{catch_unwind, AssertUnwindSafe};
use tracing::warn;

pub type PlayerId = u64;

// === Actions (serialized into Raft log) ===

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BattleAction {
    Attack { move_index: usize },
    Switch { slot: usize },
    Tera { move_index: usize },
    Default,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum GameAction {
    CreateBattle {
        battle_id: u64,
        player1: PlayerId,
        player2: PlayerId,
        seed: u64,
    },
    SubmitMove {
        battle_id: u64,
        player: PlayerId,
        action: BattleAction,
    },
}

// === Serializable state (sent to UI + inference server) ===

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BattlePhase {
    Starting,
    AwaitingMoves,
    Finished,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoveSlotInfo {
    pub id: String,
    pub name: String,
    pub pp: u8,
    pub maxpp: u8,
    pub disabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Boosts {
    pub atk: i8,
    pub def: i8,
    pub spa: i8,
    pub spd: i8,
    pub spe: i8,
    pub accuracy: i8,
    pub evasion: i8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BattlePokemon {
    pub species: String,
    pub name: String,
    pub level: u8,
    pub current_hp: i32,
    pub max_hp: i32,
    pub is_fainted: bool,
    pub ability: String,
    pub item: String,
    pub status: String,
    pub types: Vec<String>,
    pub boosts: Boosts,
    pub moves: Vec<MoveSlotInfo>,
    pub base_stats: BaseStats,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaseStats {
    pub hp: i32,
    pub atk: i32,
    pub def: i32,
    pub spa: i32,
    pub spd: i32,
    pub spe: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayerState {
    pub id: PlayerId,
    pub name: String,
    pub team: Vec<BattlePokemon>,
    pub active: usize,
    pub pokemon_left: usize,
    pub side_conditions: Vec<String>,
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
    pub weather: String,
    pub terrain: String,
}

// === The adapter: owns a Showdown Battle ===

pub struct ShowdownBattle {
    inner: Battle,
    pub id: u64,
    pub p1_id: PlayerId,
    pub p2_id: PlayerId,
    pending_p1: Option<String>,
    pending_p2: Option<String>,
    log_cursor: usize,
}

// Safety: ShowdownBattle is only accessed through Arc<Mutex<GameStateMachine>>,
// guaranteeing single-threaded access. The Rc<RefCell<>> inside Battle is never
// shared across threads.
unsafe impl Send for ShowdownBattle {}
unsafe impl Sync for ShowdownBattle {}

impl ShowdownBattle {
    pub fn new(id: u64, p1_id: PlayerId, p2_id: PlayerId, seed: u64) -> Self {
        let dex = Dex::global();
        let mut prng = PRNG::new(Some(PRNGSeed::Gen5([0, 0, 0, seed as u32])));
        let (team1, team2) = team_generator::generate_random_teams(&mut prng, &dex);

        let mut battle = Battle::new(BattleOptions {
            format_id: ID::new("gen9randombattle"),
            seed: Some(PRNGSeed::Gen5([0, 0, 0, seed as u32])),
            p1: Some(PlayerOptions {
                name: format!("P{}", p1_id),
                team: TeamFormat::Sets(team1),
                avatar: None,
                rating: None,
                seed: None,
            }),
            p2: Some(PlayerOptions {
                name: format!("P{}", p2_id),
                team: TeamFormat::Sets(team2),
                avatar: None,
                rating: None,
                seed: None,
            }),
            ..Default::default()
        });

        // Start the battle (processes team preview, sends out leads)
        battle.make_choices(&["default", "default"]);

        Self {
            inner: battle,
            id,
            p1_id,
            p2_id,
            pending_p1: None,
            pending_p2: None,
            log_cursor: 0,
        }
    }

    pub fn submit_move(&mut self, player: PlayerId, action: BattleAction) {
        let choice = action_to_choice(&action);

        if player == self.p1_id {
            self.pending_p1 = Some(choice);
        } else if player == self.p2_id {
            self.pending_p2 = Some(choice);
        }

        // When both are ready, execute the turn
        if self.pending_p1.is_some() && self.pending_p2.is_some() {
            let p1_choice = self.pending_p1.take().unwrap();
            let p2_choice = self.pending_p2.take().unwrap();
            let battle_id = self.id;

            // Wrap in catch_unwind so one bad battle cannot kill the whole sim task.
            // AssertUnwindSafe is needed because Battle holds Rc<RefCell>, which is
            // not UnwindSafe by default — safe here because we abandon the battle on
            // panic rather than continuing to use it.
            let result = catch_unwind(AssertUnwindSafe(|| {
                // Use Battle::choose() instead of make_choices(). choose() returns
                // false on invalid input (illegal move, fainted switch target, etc.)
                // instead of panicking at commit time. It also auto-commits iff
                // both sides have registered valid choices.
                let ok1 = self.inner.choose(SideID::P1, &p1_choice);
                let ok2 = self.inner.choose(SideID::P2, &p2_choice);

                // If either side failed to register a valid choice, force the turn
                // to complete by auto-picking. make_choices(&[]) calls auto_choose
                // on any side whose choice isn't done, then commits. Sides that
                // already have a valid choice are skipped.
                if !ok1 || !ok2 {
                    self.inner.make_choices(&[]);
                }

                // Handle forced switches after faints. auto_choose picks the first
                // alive non-active mon. Bounded loop to prevent infinite recursion
                // in pathological cases.
                let mut guard = 0;
                while !self.inner.ended && self.needs_forced_switch() && guard < 10 {
                    self.inner.make_choices(&[]);
                    guard += 1;
                }
            }));

            if result.is_err() {
                warn!(
                    battle_id,
                    "showdown engine panicked during turn; marking battle ended"
                );
                self.inner.ended = true;
                self.pending_p1 = None;
                self.pending_p2 = None;
            }
        }
    }

    fn needs_forced_switch(&self) -> bool {
        // If the battle is waiting for a switch choice (fainted pokemon),
        // we auto-choose. Check if any active slot is empty.
        for side in &self.inner.sides {
            for active in &side.active {
                if active.is_none() && side.pokemon_left > 0 {
                    return true;
                }
            }
        }
        false
    }

    pub fn is_ended(&self) -> bool {
        self.inner.ended
    }

    pub fn is_awaiting_moves(&self) -> bool {
        !self.inner.ended && self.pending_p1.is_none() && self.pending_p2.is_none()
    }

    pub fn extract_state(&self) -> BattleState {
        let phase = if self.inner.ended {
            BattlePhase::Finished
        } else {
            BattlePhase::AwaitingMoves
        };

        let winner = self.inner.winner.as_ref().map(|w| {
            if w == "p1" { self.p1_id } else { self.p2_id }
        });

        BattleState {
            id: self.id,
            player1: Some(extract_player(&self.inner, 0, self.p1_id)),
            player2: Some(extract_player(&self.inner, 1, self.p2_id)),
            phase,
            turn: self.inner.turn as u32,
            log: parse_showdown_log(&self.inner.log),
            winner,
            weather: self.inner.field.weather.as_str().to_string(),
            terrain: self.inner.field.terrain.as_str().to_string(),
        }
    }

    /// Get only new log entries since last call
    pub fn drain_new_logs(&mut self) -> Vec<String> {
        let new = self.inner.log[self.log_cursor..].to_vec();
        self.log_cursor = self.inner.log.len();
        new
    }
}

fn action_to_choice(action: &BattleAction) -> String {
    match action {
        BattleAction::Attack { move_index } => format!("move {}", move_index + 1),
        BattleAction::Switch { slot } => format!("switch {}", slot + 1),
        BattleAction::Tera { move_index } => format!("move {} terastallize", move_index + 1),
        BattleAction::Default => "default".to_string(),
    }
}

fn extract_player(battle: &Battle, side_idx: usize, player_id: PlayerId) -> PlayerState {
    let side = &battle.sides[side_idx];

    let team: Vec<BattlePokemon> = side
        .pokemon
        .iter()
        .map(|p| {
            let moves: Vec<MoveSlotInfo> = p
                .move_slots
                .iter()
                .map(|m| MoveSlotInfo {
                    id: m.id.as_str().to_string(),
                    name: m.id.as_str().to_string(),
                    pp: m.pp,
                    maxpp: m.maxpp,
                    disabled: false,
                })
                .collect();

            BattlePokemon {
                species: p.species_id.as_str().to_string(),
                name: p.name.clone(),
                level: p.level,
                current_hp: p.hp,
                max_hp: p.maxhp,
                is_fainted: p.fainted,
                ability: p.ability.as_str().to_string(),
                item: p.item.as_str().to_string(),
                status: p.status.as_str().to_string(),
                types: p.types.clone(),
                boosts: Boosts {
                    atk: p.boosts.atk,
                    def: p.boosts.def,
                    spa: p.boosts.spa,
                    spd: p.boosts.spd,
                    spe: p.boosts.spe,
                    accuracy: p.boosts.accuracy,
                    evasion: p.boosts.evasion,
                },
                moves,
                base_stats: BaseStats {
                    hp: p.stored_stats.hp,
                    atk: p.stored_stats.atk,
                    def: p.stored_stats.def,
                    spa: p.stored_stats.spa,
                    spd: p.stored_stats.spd,
                    spe: p.stored_stats.spe,
                },
            }
        })
        .collect();

    let active_idx = side.active.first().copied().flatten().unwrap_or(0);

    let side_conds: Vec<String> = side
        .side_conditions
        .keys()
        .map(|k| k.as_str().to_string())
        .collect();

    PlayerState {
        id: player_id,
        name: format!("P{}", player_id),
        team,
        active: active_idx,
        pokemon_left: side.pokemon_left,
        side_conditions: side_conds,
    }
}

/// Convert Showdown protocol lines into human-readable battle log.
fn parse_showdown_log(raw: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for line in raw {
        if line.is_empty() || line == "|" {
            continue;
        }
        let parts: Vec<&str> = line.splitn(5, '|').collect();
        if parts.len() < 2 {
            continue;
        }
        // parts[0] is empty (line starts with |), parts[1] is the command
        let cmd = if parts.len() > 1 { parts[1] } else { continue };

        match cmd {
            "move" => {
                // |move|p1a: Pikachu|Thunderbolt|p2a: Squirtle
                if parts.len() >= 4 {
                    let user = strip_side(parts[2]);
                    let move_name = parts[3];
                    out.push(format!("{} used {}!", user, move_name));
                }
            }
            "-supereffective" => {
                if parts.len() >= 3 {
                    let target = strip_side(parts[2]);
                    if let Some(last) = out.last_mut() {
                        *last = format!("{} It's super effective!", last);
                    }
                }
            }
            "-resisted" => {
                if let Some(last) = out.last_mut() {
                    *last = format!("{} It's not very effective...", last);
                }
            }
            "-immune" => {
                if let Some(last) = out.last_mut() {
                    *last = format!("{} It had no effect.", last);
                }
            }
            "-damage" => {
                // |-damage|p2a: Squirtle|75/100
                if parts.len() >= 4 {
                    let target = strip_side(parts[2]);
                    let hp_str = parts[3].split('|').next().unwrap_or(parts[3]);
                    // Parse "75/100" or "0 fnt"
                    if hp_str.contains("fnt") {
                        // Faint is handled by |faint|
                    } else if let Some((cur, max)) = hp_str.trim().split_once('/') {
                        let cur: i32 = cur.trim().parse().unwrap_or(0);
                        let max: i32 = max.trim().split(' ').next().unwrap_or("1").parse().unwrap_or(1);
                        let prev_hp = max; // approximate
                        let dmg = prev_hp.saturating_sub(cur);
                        if let Some(last) = out.last_mut() {
                            *last = format!("{} ({} damage)", last, dmg);
                        }
                    }
                }
            }
            "-heal" => {
                if parts.len() >= 3 {
                    let target = strip_side(parts[2]);
                    out.push(format!("{} recovered HP!", target));
                }
            }
            "faint" => {
                if parts.len() >= 3 {
                    let mon = strip_side(parts[2]);
                    out.push(format!("{} fainted!", mon));
                }
            }
            "switch" | "drag" => {
                // |switch|p1a: Charizard|Charizard, M|100/100
                if parts.len() >= 4 {
                    let side_name = parts[2].split(':').next().unwrap_or("");
                    let player = if side_name.starts_with("p1") { "Player 1" } else { "Player 2" };
                    let species = parts[3].split(',').next().unwrap_or(parts[3]);
                    out.push(format!("{} sent out {}!", player, species));
                }
            }
            "turn" => {
                // Ignore — turn info is in BattleState.turn
            }
            "win" => {
                if parts.len() >= 3 {
                    out.push(format!("{} wins!", parts[2]));
                }
            }
            "-miss" => {
                if let Some(last) = out.last_mut() {
                    *last = format!("{} But it missed!", last);
                }
            }
            "-crit" => {
                if let Some(last) = out.last_mut() {
                    *last = format!("{} A critical hit!", last);
                }
            }
            "-status" => {
                if parts.len() >= 4 {
                    let mon = strip_side(parts[2]);
                    let status = parts[3].trim();
                    let status_name = match status {
                        "brn" => "burned",
                        "par" => "paralyzed",
                        "slp" => "fell asleep",
                        "psn" => "poisoned",
                        "tox" => "badly poisoned",
                        "frz" => "frozen",
                        _ => status,
                    };
                    out.push(format!("{} was {}!", mon, status_name));
                }
            }
            "-weather" => {
                if parts.len() >= 3 {
                    let weather = parts[2].trim();
                    if weather != "none" {
                        out.push(format!("The weather became {}!", weather));
                    }
                }
            }
            "-boost" => {
                if parts.len() >= 5 {
                    let mon = strip_side(parts[2]);
                    let stat = parts[3].trim();
                    let amount = parts[4].trim();
                    out.push(format!("{}'s {} rose by {}!", mon, stat, amount));
                }
            }
            "-unboost" => {
                if parts.len() >= 5 {
                    let mon = strip_side(parts[2]);
                    let stat = parts[3].trim();
                    let amount = parts[4].trim();
                    out.push(format!("{}'s {} fell by {}!", mon, stat, amount));
                }
            }
            "-activate" | "-start" | "-end" | "-sidestart" | "-sideend" => {
                // Skip verbose effect messages for now
            }
            "t:" | "upkeep" | "" | "player" | "teamsize" | "gametype"
            | "gen" | "tier" | "rule" | "clearpoke" | "poke" | "teampreview"
            | "start" | "-clearallboost" | "-clearboost" | "c" | "j" | "l"
            | "raw" | "debug" | "-hint" | "-message" | "-fieldstart" | "-fieldend" => {
                // Skip meta/protocol lines
            }
            _ => {
                // Unknown protocol line — skip silently
            }
        }
    }
    out
}

fn strip_side(s: &str) -> &str {
    // "p1a: Pikachu" → "Pikachu", "p2a" → "p2a" (fallback)
    if let Some((_side, name)) = s.split_once(": ") {
        name.trim()
    } else {
        s.trim()
    }
}
