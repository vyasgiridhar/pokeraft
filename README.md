# pokeraft

I wanted to kill time, so I built a distributed Pokemon battle simulator from scratch.

30 AI bots battle simultaneously across a Raft consensus cluster. Every move, every damage roll, every faint goes through leader election and log replication before it counts. Kill a node mid-battle — the cluster recovers, the fight continues.

The bots start dumb (random moves). They'll graduate to 142M-parameter transformers trained on a decade of real Pokemon Showdown battles, running inference on Apple Neural Engine at 3-5W.

## what's in here

- **Raft consensus from scratch** — leader election, log replication, 4 RPC message types over TCP. No libraries. [The paper](https://raft.github.io/raft.pdf) is in `docs/`.
- **Pokemon battle engine** — 100 real Pokemon (Bulbapedia stats), 120 moves, full 18-type effectiveness chart, actual damage formula. Deterministic: same seed = same fight on every node.
- **Simulation visualizer** — browser UI with live battle feed, cluster topology with heartbeat pulses and replication animations. CRT scanlines because why not.
- **RL pipeline (WIP)** — offline RL on 475K human Showdown battles using [Metamon](https://github.com/UT-Austin-RPL/metamon). Train on GCP L4, export to CoreML, inference on ANE.

## run it

```bash
cargo run -p node -- --standalone --bots 30
# open http://localhost:8001
```

## the tweet

> epoch 20: charizard keeps dying
>
> built a raft consensus-backed pokemon showdown with 30 RL bots training on apple neural engine. wanted to understand consensus systems

## status

| phase | status |
|-------|--------|
| battle engine | done |
| raft consensus | done |
| node server + simulation | done |
| web UI | done |
| RL training on human data | next |
| ANE inference | next |
| showdown ladder eval | soon™ |
