use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Type {
    Normal, Fire, Water, Electric, Grass, Ice, Fighting, Poison,
    Ground, Flying, Psychic, Bug, Rock, Ghost, Dragon, Dark, Steel, Fairy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MoveCategory {
    Physical,
    Special,
    Status,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Stats {
    pub hp: u16,
    pub attack: u16,
    pub defense: u16,
    pub sp_attack: u16,
    pub sp_defense: u16,
    pub speed: u16,
}

impl Stats {
    pub fn bst(&self) -> u16 {
        self.hp + self.attack + self.defense + self.sp_attack + self.sp_defense + self.speed
    }

    /// Compute actual HP at a given level. No IVs/EVs.
    /// Formula: ((2 * base) * level / 100) + level + 10
    pub fn actual_hp(&self, level: u16) -> u16 {
        ((2 * self.hp as u32) * level as u32 / 100 + level as u32 + 10) as u16
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pokemon {
    pub id: u32,
    pub name: String,
    pub types: Vec<Type>,
    pub stats: Stats,
    pub moves: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Move {
    pub name: String,
    #[serde(rename = "type")]
    pub move_type: Type,
    pub category: MoveCategory,
    pub power: u16,
    pub accuracy: u16,
    pub pp: u8,
    #[serde(default)]
    pub priority: i8,
    #[serde(default)]
    pub fixed_damage: Option<u16>,
}

pub type TypeChart = HashMap<Type, HashMap<Type, f64>>;

pub fn effectiveness(chart: &TypeChart, attack_type: Type, defender_types: &[Type]) -> f64 {
    let mut mult = 1.0;
    for def_type in defender_types {
        if let Some(matchups) = chart.get(&attack_type) {
            if let Some(&eff) = matchups.get(def_type) {
                mult *= eff;
            }
        }
    }
    mult
}
