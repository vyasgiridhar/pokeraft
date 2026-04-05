use battle_engine::battle::*;
use battle_engine::data::Pokedex;
use std::path::Path;

fn load_pokedex() -> Pokedex {
    Pokedex::load(Path::new("../../data")).unwrap()
}

#[test]
fn test_full_battle_charizard_vs_blastoise() {
    let pokedex = load_pokedex();

    // Charizard (id 43) vs a Water type — Charizard should struggle
    let charizard = pokedex.find_pokemon("Charizard").unwrap();
    let suicune = pokedex.find_pokemon("Suicune").unwrap();
    let garchomp = pokedex.find_pokemon("Garchomp").unwrap();
    let mewtwo = pokedex.find_pokemon("Mewtwo").unwrap();
    let dragonite = pokedex.find_pokemon("Dragonite").unwrap();
    let gengar = pokedex.find_pokemon("Gengar").unwrap();

    let mut battle = BattleState::new(1);
    assert_eq!(battle.phase, BattlePhase::TeamSelect);

    // Player 1: Charizard, Garchomp, Mewtwo
    battle.apply(
        GameAction::SelectTeam {
            battle_id: 1,
            player: 1,
            team: vec![charizard.id, garchomp.id, mewtwo.id],
        },
        &pokedex,
        0,
    );
    assert!(battle.player1.is_some());
    assert_eq!(battle.phase, BattlePhase::TeamSelect); // still waiting for p2

    // Player 2: Suicune, Dragonite, Gengar
    battle.apply(
        GameAction::SelectTeam {
            battle_id: 1,
            player: 2,
            team: vec![suicune.id, dragonite.id, gengar.id],
        },
        &pokedex,
        0,
    );
    assert!(battle.player2.is_some());
    assert_eq!(battle.phase, BattlePhase::AwaitingMoves);

    // Run turns until battle finishes (max 100 turns as safety)
    let mut turn = 0u64;
    while battle.phase != BattlePhase::Finished && turn < 100 {
        // Both players attack with move 0
        battle.apply(
            GameAction::SubmitMove {
                battle_id: 1,
                player: 1,
                action: BattleAction::Attack { move_index: 0 },
            },
            &pokedex,
            turn * 1000,
        );
        battle.apply(
            GameAction::SubmitMove {
                battle_id: 1,
                player: 2,
                action: BattleAction::Attack { move_index: 0 },
            },
            &pokedex,
            turn * 1000 + 1,
        );
        turn += 1;
    }

    assert_eq!(battle.phase, BattlePhase::Finished);
    assert!(battle.winner.is_some());

    // Print the battle log
    println!("\n=== BATTLE LOG ({} turns) ===", battle.turn);
    for entry in &battle.log {
        println!("  {}", entry);
    }
    println!("Winner: Player {}", battle.winner.unwrap());
}

#[test]
fn test_type_effectiveness_in_battle() {
    let pokedex = load_pokedex();

    // Garchomp (Dragon/Ground) vs Dragonite (Dragon/Flying)
    // Earthquake (Ground) should be immune against Flying type
    let garchomp = pokedex.find_pokemon("Garchomp").unwrap();
    let dragonite = pokedex.find_pokemon("Dragonite").unwrap();
    let gengar = pokedex.find_pokemon("Gengar").unwrap();

    let mut battle = BattleState::new(2);

    battle.apply(
        GameAction::SelectTeam {
            battle_id: 2,
            player: 10,
            team: vec![garchomp.id, gengar.id, gengar.id],
        },
        &pokedex,
        0,
    );
    battle.apply(
        GameAction::SelectTeam {
            battle_id: 2,
            player: 20,
            team: vec![dragonite.id, gengar.id, gengar.id],
        },
        &pokedex,
        0,
    );

    // Garchomp uses Earthquake (move 0) vs Dragonite (Flying) — should be immune
    let hp_before = battle.player2.as_ref().unwrap().team[0].current_hp;

    battle.apply(
        GameAction::SubmitMove {
            battle_id: 2,
            player: 10,
            action: BattleAction::Attack { move_index: 0 }, // Earthquake
        },
        &pokedex,
        42,
    );
    battle.apply(
        GameAction::SubmitMove {
            battle_id: 2,
            player: 20,
            action: BattleAction::Attack { move_index: 0 }, // Extreme Speed
        },
        &pokedex,
        42,
    );

    // Check if Earthquake was immune (Dragonite is Flying type)
    let hp_after = battle.player2.as_ref().unwrap().team[0].current_hp;
    let log_has_no_effect = battle.log.iter().any(|l| l.contains("no effect"));

    println!("\n=== TYPE EFFECTIVENESS TEST ===");
    for entry in &battle.log {
        println!("  {}", entry);
    }
    println!("Dragonite HP: {} → {}", hp_before, hp_after);

    // Earthquake should have no effect on Flying-type Dragonite
    assert!(log_has_no_effect || hp_before == hp_after,
        "Earthquake should be immune against Dragonite (Dragon/Flying)");
}

#[test]
fn test_deterministic_replay() {
    let pokedex = load_pokedex();
    let garchomp = pokedex.find_pokemon("Garchomp").unwrap();
    let mewtwo = pokedex.find_pokemon("Mewtwo").unwrap();
    let gengar = pokedex.find_pokemon("Gengar").unwrap();

    // Run the same battle twice with the same seeds — must produce identical results
    let mut results = Vec::new();

    for _ in 0..2 {
        let mut battle = BattleState::new(99);

        battle.apply(
            GameAction::SelectTeam {
                battle_id: 99,
                player: 1,
                team: vec![garchomp.id, mewtwo.id, gengar.id],
            },
            &pokedex,
            0,
        );
        battle.apply(
            GameAction::SelectTeam {
                battle_id: 99,
                player: 2,
                team: vec![mewtwo.id, gengar.id, garchomp.id],
            },
            &pokedex,
            0,
        );

        for turn in 0..50u64 {
            if battle.phase == BattlePhase::Finished {
                break;
            }
            battle.apply(
                GameAction::SubmitMove {
                    battle_id: 99,
                    player: 1,
                    action: BattleAction::Attack { move_index: 0 },
                },
                &pokedex,
                turn * 100,
            );
            battle.apply(
                GameAction::SubmitMove {
                    battle_id: 99,
                    player: 2,
                    action: BattleAction::Attack { move_index: 1 },
                },
                &pokedex,
                turn * 100,
            );
        }

        results.push(battle);
    }

    // Both runs must be identical
    assert_eq!(results[0].turn, results[1].turn, "Turn count must match");
    assert_eq!(results[0].winner, results[1].winner, "Winner must match");
    assert_eq!(results[0].log.len(), results[1].log.len(), "Log length must match");
    for (i, (a, b)) in results[0].log.iter().zip(results[1].log.iter()).enumerate() {
        assert_eq!(a, b, "Log entry {} differs", i);
    }

    println!("\n=== DETERMINISM TEST ===");
    println!("Both runs: {} turns, winner: {:?}", results[0].turn, results[0].winner);
    println!("All {} log entries identical ✓", results[0].log.len());
}
