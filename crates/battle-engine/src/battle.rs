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
///
/// pokemon-showdown-rs emits two flavours of position token:
/// - "p1a: Pikachu" (full form, used by switch/drag/most -* messages)
/// - bare "1a" or "p1a" (bug in use_move_inner.rs, used for |move| lines)
///
/// To render the bare form we track the active Pokemon for each side as we
/// walk the log and substitute the tracked name when we see a bare token.
fn parse_showdown_log(raw: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut p1_active: Option<String> = None;
    let mut p2_active: Option<String> = None;
    // Tracks which output line was last produced by a move/switch event.
    // We only annotate damage onto the most recent such line, and only once,
    // so multi-hit moves and residual damage don't stack "(123 damage)" chains.
    let mut damage_anchor: Option<usize> = None;

    for line in raw {
        if line.is_empty() || line == "|" {
            continue;
        }
        let parts: Vec<&str> = line.splitn(5, '|').collect();
        if parts.len() < 2 {
            continue;
        }
        let cmd = parts[1];

        // Resolve a position token (either "p1a: Name" or bare "1a"/"p1a")
        // into a display name, falling back to the tracked active pokemon.
        let resolve = |token: &str,
                       p1: &Option<String>,
                       p2: &Option<String>| -> String {
            if let Some((_, name)) = token.split_once(": ") {
                return name.trim().to_string();
            }
            let pos = token.trim_start_matches('p');
            if pos.starts_with('1') {
                return p1.clone().unwrap_or_else(|| "Pokemon 1".to_string());
            }
            if pos.starts_with('2') {
                return p2.clone().unwrap_or_else(|| "Pokemon 2".to_string());
            }
            token.trim().to_string()
        };

        match cmd {
            "move" => {
                if parts.len() >= 4 {
                    let user = resolve(parts[2], &p1_active, &p2_active);
                    let move_name = parts[3];
                    out.push(format!("{} used {}!", user, move_name));
                    damage_anchor = Some(out.len() - 1);
                }
            }
            "-supereffective" => {
                if let Some(last) = out.last_mut() {
                    *last = format!("{} It's super effective!", last);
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
                // Append damage annotation once per move/anchor, so multi-hit
                // or recoil damage doesn't double up on the same line.
                if parts.len() >= 4 {
                    let hp_str = parts[3].split('|').next().unwrap_or(parts[3]);
                    if !hp_str.contains("fnt") {
                        if let Some((cur, max)) = hp_str.trim().split_once('/') {
                            let cur: i32 = cur.trim().parse().unwrap_or(0);
                            let max: i32 = max
                                .trim()
                                .split(' ')
                                .next()
                                .unwrap_or("1")
                                .parse()
                                .unwrap_or(1);
                            if let Some(anchor_idx) = damage_anchor {
                                if anchor_idx < out.len() {
                                    // Show remaining HP as a percentage instead
                                    // of a dodgy subtraction — accurate and compact.
                                    let pct = if max > 0 {
                                        (cur * 100) / max
                                    } else {
                                        0
                                    };
                                    out[anchor_idx] =
                                        format!("{} → {}% HP", out[anchor_idx], pct);
                                    damage_anchor = None;
                                }
                            }
                        }
                    }
                }
            }
            "-heal" => {
                if parts.len() >= 3 {
                    let target = resolve(parts[2], &p1_active, &p2_active);
                    out.push(format!("{} recovered HP!", target));
                }
            }
            "faint" => {
                if parts.len() >= 3 {
                    let mon = resolve(parts[2], &p1_active, &p2_active);
                    out.push(format!("{} fainted!", mon));
                }
            }
            "switch" | "drag" => {
                // |switch|p1a: Charizard|Charizard, M|100/100
                if parts.len() >= 4 {
                    let side_name = parts[2].split(':').next().unwrap_or("");
                    let player = if side_name.starts_with("p1") {
                        "Player 1"
                    } else {
                        "Player 2"
                    };
                    let species = parts[3].split(',').next().unwrap_or(parts[3]).trim();
                    let pretty = prettify(species);
                    // Track the new active so subsequent bare-token moves render.
                    if side_name.starts_with("p1") {
                        p1_active = Some(pretty.clone());
                    } else if side_name.starts_with("p2") {
                        p2_active = Some(pretty.clone());
                    }
                    out.push(format!("{} sent out {}!", player, pretty));
                    damage_anchor = Some(out.len() - 1);
                }
            }
            "turn" => {}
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
                    let mon = resolve(parts[2], &p1_active, &p2_active);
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
                // Showdown emits amount=0 when a stat is already capped.
                // Show "won't go any higher" instead of "rose by 0".
                if parts.len() >= 5 {
                    let mon = resolve(parts[2], &p1_active, &p2_active);
                    let stat = parts[3].trim();
                    let amount = parts[4].trim();
                    if amount == "0" {
                        out.push(format!("{}'s {} won't go any higher!", mon, stat));
                    } else {
                        out.push(format!("{}'s {} rose by {}!", mon, stat, amount));
                    }
                }
            }
            "-unboost" => {
                if parts.len() >= 5 {
                    let mon = resolve(parts[2], &p1_active, &p2_active);
                    let stat = parts[3].trim();
                    let amount = parts[4].trim();
                    if amount == "0" {
                        out.push(format!("{}'s {} won't go any lower!", mon, stat));
                    } else {
                        out.push(format!("{}'s {} fell by {}!", mon, stat, amount));
                    }
                }
            }
            "-activate" | "-start" | "-end" | "-sidestart" | "-sideend" => {}
            "t:" | "upkeep" | "" | "player" | "teamsize" | "gametype" | "gen" | "tier"
            | "rule" | "clearpoke" | "poke" | "teampreview" | "start" | "-clearallboost"
            | "-clearboost" | "c" | "j" | "l" | "raw" | "debug" | "-hint" | "-message"
            | "-fieldstart" | "-fieldend" => {}
            _ => {}
        }
    }
    out
}

/// Turn Showdown's lowercase species id ("tornadustherian") into a friendlier
/// "Tornadus-Therian" style display name by capitalising word breaks. Crude
/// heuristic, but good enough for a battle log.
fn prettify(species: &str) -> String {
    let lower = species.trim().to_lowercase();
    // Known form suffixes we want to split on.
    const SUFFIXES: &[&str] = &[
        "therian", "incarnate", "mega", "megax", "megay", "gmax", "alola",
        "galar", "hisui", "paldea", "origin", "zen", "crowned", "eternamax",
    ];
    for suf in SUFFIXES {
        if lower.len() > suf.len() && lower.ends_with(suf) {
            let base = &lower[..lower.len() - suf.len()];
            return format!("{}-{}", capitalize(base), capitalize(suf));
        }
    }
    capitalize(&lower)
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(first) => first.to_uppercase().chain(c).collect(),
        None => String::new(),
    }
}
