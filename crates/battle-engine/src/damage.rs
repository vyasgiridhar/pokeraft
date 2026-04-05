use crate::types::{Move, MoveCategory, Pokemon, TypeChart, effectiveness};

pub fn calculate_damage(
    attacker: &Pokemon,
    defender: &Pokemon,
    mv: &Move,
    type_chart: &TypeChart,
    rng_roll: f64,
    level: u16,
) -> u16 {
    if let Some(fixed) = mv.fixed_damage {
        return fixed;
    }

    if mv.power == 0 {
        return 0;
    }

    let (atk, def) = match mv.category {
        MoveCategory::Physical => (attacker.stats.attack as f64, defender.stats.defense as f64),
        MoveCategory::Special => (attacker.stats.sp_attack as f64, defender.stats.sp_defense as f64),
        MoveCategory::Status => return 0,
    };

    let level_factor = (2.0 * level as f64 / 5.0 + 2.0).floor();
    let base = (level_factor * mv.power as f64 * atk / def).floor() / 50.0 + 2.0;

    let stab = if attacker.types.contains(&mv.move_type) { 1.5 } else { 1.0 };
    let type_eff = effectiveness(type_chart, mv.move_type, &defender.types);

    if type_eff == 0.0 {
        return 0; // immune
    }

    let damage = base * stab * type_eff * rng_roll;
    damage.floor().max(1.0) as u16
}

pub fn accuracy_check(mv: &Move, rng_roll: f64) -> bool {
    (rng_roll * 100.0) < mv.accuracy as f64
}
