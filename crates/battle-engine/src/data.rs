use crate::types::{Move, Pokemon, Type, TypeChart};
use std::collections::HashMap;
use std::path::Path;

pub struct Pokedex {
    pub pokemon: Vec<Pokemon>,
    pub pokemon_by_id: HashMap<u32, usize>, // id → index into pokemon vec
    pub moves: HashMap<String, Move>,
    pub type_chart: TypeChart,
}

impl Pokedex {
    pub fn load(data_dir: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let pokemon: Vec<Pokemon> =
            serde_json::from_str(&std::fs::read_to_string(data_dir.join("pokemon.json"))?)?;

        let pokemon_by_id: HashMap<u32, usize> = pokemon
            .iter()
            .enumerate()
            .map(|(i, p)| (p.id, i))
            .collect();

        let moves_list: Vec<Move> =
            serde_json::from_str(&std::fs::read_to_string(data_dir.join("moves.json"))?)?;
        let moves: HashMap<String, Move> = moves_list
            .into_iter()
            .map(|m| (m.name.clone(), m))
            .collect();

        let raw_chart: HashMap<String, HashMap<String, f64>> =
            serde_json::from_str(&std::fs::read_to_string(data_dir.join("type_chart.json"))?)?;
        let type_chart = parse_type_chart(&raw_chart)?;

        Ok(Self { pokemon, pokemon_by_id, moves, type_chart })
    }

    pub fn find_pokemon(&self, name: &str) -> Option<&Pokemon> {
        self.pokemon.iter().find(|p| p.name.eq_ignore_ascii_case(name))
    }

    pub fn find_pokemon_by_id(&self, id: u32) -> Option<&Pokemon> {
        self.pokemon_by_id.get(&id).map(|&idx| &self.pokemon[idx])
    }

    pub fn find_move(&self, name: &str) -> Option<&Move> {
        self.moves.get(name)
    }

    pub fn resolve_moves(&self, pokemon: &Pokemon) -> Vec<&Move> {
        pokemon.moves.iter().filter_map(|name| self.find_move(name)).collect()
    }
}

fn parse_type(s: &str) -> Result<Type, String> {
    match s {
        "Normal" => Ok(Type::Normal),
        "Fire" => Ok(Type::Fire),
        "Water" => Ok(Type::Water),
        "Electric" => Ok(Type::Electric),
        "Grass" => Ok(Type::Grass),
        "Ice" => Ok(Type::Ice),
        "Fighting" => Ok(Type::Fighting),
        "Poison" => Ok(Type::Poison),
        "Ground" => Ok(Type::Ground),
        "Flying" => Ok(Type::Flying),
        "Psychic" => Ok(Type::Psychic),
        "Bug" => Ok(Type::Bug),
        "Rock" => Ok(Type::Rock),
        "Ghost" => Ok(Type::Ghost),
        "Dragon" => Ok(Type::Dragon),
        "Dark" => Ok(Type::Dark),
        "Steel" => Ok(Type::Steel),
        "Fairy" => Ok(Type::Fairy),
        other => Err(format!("unknown type: {other}")),
    }
}

fn parse_type_chart(
    raw: &HashMap<String, HashMap<String, f64>>,
) -> Result<TypeChart, String> {
    let mut chart = TypeChart::new();
    for (atk_str, matchups) in raw {
        let atk_type = parse_type(atk_str)?;
        let mut inner = HashMap::new();
        for (def_str, &mult) in matchups {
            inner.insert(parse_type(def_str)?, mult);
        }
        chart.insert(atk_type, inner);
    }
    Ok(chart)
}
