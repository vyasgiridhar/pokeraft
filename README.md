# pokeraft

I wanted to kill time, so I built a distributed Pokemon battle simulator from scratch.

15 simultaneous AI-vs-AI Pokemon battles running across a 3-node Raft cluster. Every move, every damage roll, every faint goes through leader election and log replication before it counts. The "AI" is a 142M parameter transformer trained on 475K real human Showdown battles, running on Apple Silicon GPU for inference.

## what's in here

- **Raft consensus from scratch** — leader election, log replication, AppendEntries/RequestVote RPCs over TCP. No libraries. [The paper](https://raft.github.io/raft.pdf) is in `docs/`. A leader who loses quorum steps down, a bot simulation that was driving the sim bails out and waits to be re-elected, followers apply committed entries from the leader's log into their own copy of the game state.
- **Battle engine** — thin Rust adapter around [pokemon-showdown-rs](https://github.com/vjeux/pokemon-showdown-rs), vjeux's ~100k-line port of the actual Showdown engine. Full gen 9 random battles: PP, abilities, items, weather, terrain, status, stat boosts, Tera, forced switches. Fully deterministic from a seed so all three nodes apply the same log entries and end up in the same state.
- **Kakuna (142M) inference** — [Metamon](https://github.com/UT-Austin-RPL/metamon)'s pretrained AMAGO causal transformer. Perceiver tstep encoder → 10-layer attention stack → residual actor head, per-battle KV cache persisted across turns. Runs inside a FastAPI server that the Rust `RLAgent` pokes over HTTP for each bot's move.
- **Paper Lab UI** — light editorial aesthetic, Instrument Serif + Manrope + JetBrains Mono. Live battle feed with human-readable Showdown protocol parsing ("Audino-Mega used Secret Sword! → 32% HP"), canvas cluster view built from real cluster state (N1 Leader, N2/N3 Follower with heartbeat ripples and replication packets). GPU telemetry in the header pulled from `torch.mps` and `powermetrics`: device, clock, power (mW), active residency, allocator memory.

## the stack

```
┌─────────────────────────────────────────────────────────────┐
│  Browser UI (Paper Lab)                                     │
│    WS: cluster state, battle feed, stats                    │
│    HTTP: GPU telemetry from :8020/metrics (CORS)            │
└──────────────┬────────────────────────────┬─────────────────┘
               │                            │
               ▼                            ▼
┌─────────────────────────────┐  ┌──────────────────────────┐
│  3× Rust node :8001-8003    │  │  Python inference :8020  │
│    Raft (leader election,   │  │    FastAPI               │
│    AppendEntries, commit)   │  │    Kakuna 142M on MPS    │
│    GameStateMachine         │  │    per-battle KV cache   │
│    WebSocket broadcast      │  │    /metrics (mps, power) │
│    pokemon-showdown-rs      │  └──────────────────────────┘
│      ShowdownBattle         │              ▲
│      (replicated state)     │              │
│                             │    HTTP /predict per turn
│    RLAgent ────────────────►│              │
└──────────────┬──────────────┘              │
               │                             │
               └─────────────────────────────┘
```

Port layout:
- `8001 / 8002 / 8003` — node HTTP (UI + WebSocket + status API)
- `9001 / 9002 / 9003` — node Raft RPC (AppendEntries, RequestVote)
- `8020` — Python inference server (Kakuna + metrics)

## run it

```bash
# 3-node cluster with Kakuna as the agent
./run.sh rl

# 3-node cluster with random-move agent (no Python inference needed)
./run.sh
```

Then open [http://localhost:8001](http://localhost:8001). You can also hit `:8002` or `:8003` — followers replicate the same battles from the leader's log, the UI is indistinguishable.

`run.sh` will prompt for sudo once (so the metrics collector can spawn `powermetrics` for GPU clock/power readings). Cancel the prompt and it still works, you just lose those two fields and get memory-only telemetry.

## the honest MPS note

Kakuna runs on `torch.device("mps")` when available, but **at batch=1 inference CPU is actually faster** for this workload. The transformer forward pass has 60-80 small ops per call, each paying a ~50-200 µs Metal dispatch cost. On CPU each op is a 1-5 µs direct C++ call. Math: CPU eats ~240 µs of overhead per predict, MPS eats 6-16 ms — before any actual compute. At 142M / batch=1 the math is small enough that dispatch dominates.

The fix is batching: coalesce the ~30 `/predict` calls the leader fires per turn into a single forward pass with batch dim > 1. Then MPS wins. Not done yet. For now the `_pick_device()` default picks MPS because the telemetry is more interesting; flip it to CPU if you care about wall-clock.

## status

| phase | status |
|-------|--------|
| battle engine (Showdown adapter) | ✅ |
| 3-node Raft cluster (real replication) | ✅ |
| node server + simulation | ✅ |
| Paper Lab web UI | ✅ |
| Kakuna 142M inference (CPU + MPS) | ✅ |
| GPU telemetry (clock / power / mem) | ✅ |
| request batching on inference server | next |
| CoreML / ANE export for true low-latency | soon™ |
| kill a node mid-battle + watch it recover | demo |
| showdown ladder eval | soon™ |

## the tweet

> epoch 20: charizard keeps dying
>
> built a raft consensus-backed pokemon showdown with 15 battles running on a 3-node cluster, 142M transformer on apple silicon. wanted to understand consensus systems, ended up learning that batch=1 GPU inference is dispatch-bound
