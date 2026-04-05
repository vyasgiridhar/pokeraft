# PokeRaft — Design Document

Distributed Pokemon battle simulator on from-scratch Raft consensus in Rust, with transformer-based RL agents trained on a decade of human Showdown battles, running inference on Apple Neural Engine.

## What This Is

A simulation visualizer: 30 AI bot players battle simultaneously (15 concurrent 1v1 matches) across a Raft cluster. A chaos monkey randomly kills and revives nodes. The UI shows the network recovering and battles continuing — like Conway's Game of Life for distributed systems.

No manual player interaction. You press start and watch.

The bots start as random agents but graduate to 15M-142M parameter transformers trained on 475K real Pokemon Showdown battles via offline RL. Inference runs on Apple Neural Engine at 3-5W.

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        GCP L4 GPU (training)                     │
│  ┌──────────────┐   ┌────────────┐   ┌────────────────────────┐ │
│  │ Showdown     │──▶│ Metamon    │──▶│ AMAGO Transformer      │ │
│  │ Replay Data  │   │ Dataset    │   │ (15M / 50M / 142M)     │ │
│  │ 475K battles │   │ 4M trajs   │   │ IL → RL → Self-play    │ │
│  └──────────────┘   └────────────┘   └──────────┬─────────────┘ │
└─────────────────────────────────────────────────┼───────────────┘
                                                  │ export
                                    PyTorch → ONNX → CoreML
                                                  │
┌─────────────────────────────────────────────────▼───────────────┐
│                     MacBook (inference + demo)                   │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │                     Raft Cluster (3 nodes)                  │ │
│  │  ┌──────┐         ┌──────┐         ┌──────┐               │ │
│  │  │ N1   │◀───────▶│ N2   │◀───────▶│ N3   │               │ │
│  │  │LEADER│         │FOLLOW│         │FOLLOW│               │ │
│  │  └──┬───┘         └──┬───┘         └──┬───┘               │ │
│  │     │                │                │                    │ │
│  │  ┌──▼────────────────▼────────────────▼──┐                │ │
│  │  │         30 Bot Clients                 │                │ │
│  │  │   BattleAgent::choose_action()         │                │ │
│  │  │   ┌─────────────────────────────┐      │                │ │
│  │  │   │  CoreML Model (.mlpackage)  │      │                │ │
│  │  │   │  → Apple Neural Engine      │      │                │ │
│  │  │   │  → 3-5W, <1ms inference     │      │                │ │
│  │  │   └─────────────────────────────┘      │                │ │
│  │  └────────────────────────────────────────┘                │ │
│  └─────────────────────────────────────────────────────────────┘ │
│                                                                  │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │  Web UI (localhost:8001)                                    │ │
│  │  Left: battle feed    Right: cluster topology + clients     │ │
│  └─────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────┘
```

## Crate Structure

```
pokeraft/
├── crates/
│   ├── battle-engine/  # Pokemon data, damage calc, battle state machine [DONE]
│   ├── raft/           # consensus (election, replication, RPC) [DONE]
│   ├── node/           # wires raft + battle-engine + axum WS server [DONE]
│   └── bot/            # BattleAgent trait, RandomAgent, RLAgent [DONE/WIP]
├── training/           # Python: metamon + AMAGO training on GCP
│   ├── train_il.py     # imitation learning entry point
│   ├── train_rl.py     # RL fine-tuning entry point
│   ├── export.py       # PyTorch → ONNX → CoreML pipeline
│   └── evaluate.py     # eval against baselines
├── web/dist/           # single-file HTML/JS simulation visualizer [DONE]
├── data/               # Pokemon/moves/types JSON [DONE]
└── docs/               # design doc, raft paper
```

## Raft Consensus Layer (From Scratch)

### Implemented
- **Leader Election** — randomized election timeout (150-300ms), RequestVote RPC, majority vote, heartbeat (50ms)
- **Log Replication** — AppendEntries RPC, log consistency check, commit advancement on majority ACK
- **State Machine trait** — generic `StateMachine::apply(index, command)`, node crate implements for battles
- **TCP transport** — length-prefixed serde JSON frames

### Wire Protocol (4 message types + match_index optimization)
```rust
RequestVote { term, candidate_id, last_log_index, last_log_term }
RequestVoteResponse { term, vote_granted }
AppendEntries { term, leader_id, prev_log_index, prev_log_term, entries, leader_commit }
AppendEntriesResponse { term, success, match_index }
```

### Skipped (v1)
- Snapshotting, membership changes, log compaction

## Battle Engine

### Pokemon Data (from Bulbapedia)
- 100 competitively viable Pokemon (Gen 1-9, Smogon OU+ to AG)
- Real base stats, real types (full 18-type system)
- ~120 real moves with power/accuracy/PP/priority
- Full 18×18 type effectiveness chart
- Pikachu to Mega Rayquaza. Ditto is in there (288 BST, still broken).

### Damage Formula
```
damage = ((2 × level / 5 + 2) × power × atk / def) / 50 + 2
       × STAB (1.5 if move type == user type)
       × type_effectiveness (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
       × rng_roll (0.85..1.0)
```

### Deterministic RNG
Every node must compute identical damage. RNG seeded from Raft log entry (StdRng::seed_from_u64). No node-local randomness.

### Battle State Machine
Fully implemented: team select → simultaneous move submission → priority/speed ordering → damage resolution → fainting → auto-switch → win detection. Gather-then-apply pattern for borrow checker compliance.

## Bot Layer

```rust
trait BattleAgent {
    fn choose_action(&self, state: &BattleState, player: PlayerId) -> Option<BattleAction>;
}
```

- **v1 (done):** `RandomAgent` — random valid moves
- **v2 (planned):** `RLAgent` — transformer inference via CoreML on ANE

## UI (Simulation Visualizer)

Single-file HTML/JS served by axum. No build step.

- **Left panel**: scrolling battle feed with color-coded log (super effective, fainted, winner)
- **Right panel**: Raft cluster topology — 3 nodes, 30 client dots, heartbeat ripples, replication packet animations
- **Bottom right**: battle cards with HP bars
- **Header**: live stats (term, log length, active battles, completed, total turns)
- CRT scanlines + vignette. Press Start 2P pixel font. Dark theme.
- WebSocket auto-reconnect on node death.

## RL Training Pipeline (Phase 5)

### The Metamon Approach

Based on "Human-Level Competitive Pokemon via Scalable Offline Reinforcement Learning with Transformers" (Grigsby et al., April 2025). Code + data + pretrained models: [github.com/UT-Austin-RPL/metamon](https://github.com/UT-Austin-RPL/metamon).

### Why this paper

- **Offline RL on human data** — trains on 475K real Showdown battles (950K trajectories, both player POVs), spanning 2014-2024. No simulator needed for training.
- **Decision Transformer** — treats Pokemon as meta-RL. The model adapts to the opponent in real-time from the trajectory. It infers the opponent's hidden team from battle history.
- **Results** — top 10% of active Showdown players. 82% GXE in Gen1 OU. Beats LLM agents and heuristic search.
- **Open everything** — code, dataset (4M+ trajectories), 29 pretrained models on HuggingFace.

### Architecture: AMAGO

The model uses AMAGO (Grigsby et al., ICLR 2024), a meta-RL framework built on causal transformers:

- **Timestep encoder** — maps each turn's (observation, previous action, reward) to a fixed-size embedding
- **Causal transformer** — processes the full sequence of turn embeddings. Attention enables direct lookback to any previous turn.
- **Actor head** — outputs action logits (9 discrete actions: 4 moves + 5 switches)
- **Critic head** — estimates value for RL fine-tuning
- **Multi-γ training** — optimizes for multiple discount factors in parallel

### Observation Space

87 text tokens + 48 numerical features per turn:
- **Text tokens**: Pokemon names, move names, item names, ability names — tokenized from a fixed vocabulary
- **Numerical features**: HP percentages, stat boosts, weather, field conditions, etc.
- **Partial observability**: only the opponent's active Pokemon is visible. The model infers hidden team members from context (attention over previous turns where they appeared).

### Action Space

9 discrete actions:
- Indices 0-3: use move at position N
- Indices 4-8: switch to team member at position N

### Training Pipeline

Three phases, each building on the previous:

**Phase 1: Imitation Learning (IL)**
- Dataset: 950K human battle trajectories
- Loss: cross-entropy on action prediction
- What it learns: "when humans see this state, they do this"
- Expected accuracy: ~45-55% (multiple valid moves per situation)

**Phase 2: Offline RL**
- Same dataset, but re-weighted by outcome
- Actor loss: behavior cloning with advantage weighting
- Critic loss: one-step temporal difference
- What it learns: "not just what humans do, but what WINNING humans do"

**Phase 3: Self-play fine-tuning**
- Generate synthetic battles (model vs copies of itself)
- Augments human data to 2M-5M trajectories
- Covers edge cases no human demonstrated

### Model Sizes

| Model | Params | L4 VRAM | IL time | RL time | Total |
|-------|--------|---------|---------|---------|-------|
| Small | 15M | ~4 GB | 4-6 hrs | 8-12 hrs | ~1 day |
| Medium | 50M | ~8 GB | 12-20 hrs | 24-36 hrs | ~3 days |
| Large (Kakuna) | 142M | ~16 GB | 2-3 days | 3-4 days | ~7 days |

### Training Infrastructure

- **GPU**: Nyayanidhi GCP credits, L4 GPU (24GB VRAM, Ada Lovelace)
- **Cost**: ~$0.70/hr. Small model ~$17, Medium ~$50, Large ~$120
- **Framework**: PyTorch + AMAGO + Metamon codebase
- **Monitoring**: Weights & Biases for loss curves
- **Eval**: win rate against baselines (random, heuristic, each other)

### Loss Curves — What to Watch

**IL phase:**
- Action accuracy: 11% (random) → 45-55% (human-level prediction)
- Loss drops fast in epoch 1, diminishing returns after
- The 55% ceiling is real: multiple correct moves exist per situation

**RL phase:**
- Critic loss tightening = better value estimation
- Actor loss shifting = policy moves toward higher-advantage actions
- Win rate: 55% (IL only) → 70-80% (RL fine-tuned)

**Self-play phase:**
- Win rate against fixed checkpoint should climb
- Watch for mode collapse (both copies converge to same degenerate strategy)

### Export Pipeline: GPU → ANE

```
PyTorch model (L4 GPU)
    ↓ torch.jit.trace
TorchScript
    ↓ coremltools.convert (compute_units=ALL)
CoreML .mlpackage (FP16 for ANE)
    ↓ copy to MacBook
candle-coreml (Rust) loads .mlpackage
    ↓
Apple Neural Engine inference (<1ms, 3-5W)
    ↓
RLAgent implements BattleAgent trait
```

Key constraints:
- ANE requires FP16 precision
- Apple's [ml-ane-transformers](https://github.com/apple/ml-ane-transformers) provides reference implementation for ANE-optimized transformer architecture
- coremltools has optimized attention pass for ANE: 34% faster, 45% less memory
- Use `coremltools.convert()` directly from PyTorch (skip ONNX intermediate for better ANE compatibility)

### Showdown Ladder Evaluation

For the flex: run 50 rated games on Pokemon Showdown's public ladder.

- Local Showdown server (`server/` in metamon repo) for training/eval. `--no-security` flag disables rate limiting.
- [poke-env](https://poke-env.readthedocs.io/) Python library for Showdown bot interface.
- Rate-limit yourself on public ladder. Don't spam.
- The Metamon paper's agents played anonymous rated games and achieved top 10% ELO. Published with usernames.

## Implementation Status

### Phase 1: Battle Engine ✅
- [x] Crate structure and workspace
- [x] Pokemon/moves/type data (100 Pokemon, ~120 moves, full type chart)
- [x] Core types, damage calculator, accuracy check
- [x] Battle state machine (apply, resolve_turn, team select, auto-switch, win)
- [x] BattleAgent trait + RandomAgent
- [x] Tests: damage calc, type effectiveness, full battle sim, deterministic replay

### Phase 2: Raft Consensus ✅
- [x] RaftState (Follower/Candidate/Leader, persistent + volatile state)
- [x] RequestVote RPC + election logic (§5.2)
- [x] AppendEntries RPC + log replication (§5.3)
- [x] Heartbeat timer + randomized election timeout
- [x] TCP transport (length-prefixed serde)
- [x] StateMachine trait for generic state machine apply
- [x] Commit advancement + pending commit notification
- [x] Tests: 3-node leader election, log replication to all nodes

### Phase 3: Node Server ✅
- [x] Axum HTTP/WS server
- [x] WebSocket broadcast of battle updates + cluster status
- [x] GameStateMachine bridging Raft → battle-engine
- [x] 30-bot simulation with matchmaking + auto-rounds
- [x] CLI args (--id, --raft-port, --http-port, --peers, --bots, --standalone)

### Phase 4: Web UI ✅
- [x] Single-file HTML/JS (no build step)
- [x] Battle feed with color-coded log entries
- [x] Cluster topology canvas (nodes, clients, heartbeat ripples, replication packets)
- [x] Battle cards with HP bars
- [x] Live stats header
- [x] WebSocket auto-reconnect

### Phase 5: RL + ANE 🔜
- [ ] GCP L4 setup + Metamon install
- [ ] Download 4M trajectory dataset
- [ ] Train Small (15M) with IL — watch loss curves
- [ ] RL fine-tuning on IL checkpoint
- [ ] Self-play data generation + fine-tuning
- [ ] Evaluate against baselines (win rate, ELO estimate)
- [ ] Export: PyTorch → CoreML .mlpackage (FP16, ANE-optimized)
- [ ] Implement RLAgent in Rust (candle-coreml for ANE inference)
- [ ] Bridge: BattleState → observation encoding (87 tokens + 48 features)
- [ ] Integration: RLAgent replaces RandomAgent in simulation
- [ ] Showdown ladder eval (50 rated games for ELO)
- [ ] Performance benchmarks: ANE vs CPU inference latency + power

### Phase 6: Polish (stretch)
- [ ] Chaos monkey (kill/revive nodes from UI)
- [ ] Multi-node demo (3 separate processes)
- [ ] Training loss curves embedded in UI
- [ ] ELO tracking across rounds
- [ ] Proper team builder (not random 3)
