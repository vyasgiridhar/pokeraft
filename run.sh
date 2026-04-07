#!/bin/bash
# Launch a real 3-node PokeRaft cluster. All three nodes share one inference
# server; only the elected leader proposes actions, followers apply committed
# entries via Raft replication.
#
# Ports:
#   inference   :8020
#   node 1      http :8001  raft :9001  (this is where the UI goes)
#   node 2      http :8002  raft :9002
#   node 3      http :8003  raft :9003
set -e
cd "$(dirname "$0")"

AGENT="${1:-random}"

GREEN='\033[0;32m'
CYAN='\033[0;36m'
DIM='\033[2m'
NC='\033[0m'

PIDS=()

# Aggressively kill any PokeRaft processes — both the ones this script spawned
# (tracked in PIDS) and any orphans from previous runs (matched by command
# line via pkill -f). We pipe node stdout through sed, which puts each node
# in a subshell; when this script dies, SIGTERM only reaches the sed process
# and the Rust binary can survive. pkill -f catches those stragglers by
# matching the full argv.
kill_everything() {
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    # Match by the exact binary path so we don't accidentally kill unrelated
    # `node` processes (like nodejs) running on the machine.
    pkill -f "target/debug/node --id" 2>/dev/null || true
    pkill -f "python inference_server.py" 2>/dev/null || true
    # Give them a moment to unbind their ports before we return.
    sleep 0.3
}

cleanup() {
    echo
    echo "Shutting down..."
    kill_everything
    wait 2>/dev/null || true
    echo "Done."
}
trap cleanup EXIT INT TERM

# Kill any survivors from a previous run BEFORE building, so the new binary
# gets a clean port space (8001-8003 for HTTP, 9001-9003 for raft, 8020 for
# the inference server). Without this, a restart fails with AddrInUse and
# you're left hunting PIDs by hand.
echo -e "${CYAN}=== Cleaning up any stale processes ===${NC}"
kill_everything

# Build once up-front so all three nodes come up together.
echo -e "${CYAN}=== Building ===${NC}"
cargo build -p node --quiet

INFERENCE_URL="http://127.0.0.1:8020"
PEERS_1="2=127.0.0.1:9002,3=127.0.0.1:9003"
PEERS_2="1=127.0.0.1:9001,3=127.0.0.1:9003"
PEERS_3="1=127.0.0.1:9001,2=127.0.0.1:9002"

if [ "$AGENT" = "rl" ]; then
    echo -e "${CYAN}=== PokeRaft + Kakuna (142M) — 3-node cluster ===${NC}"

    # Cache sudo credentials so the metrics collector can spawn powermetrics
    # for GPU clock/power readings. If the user cancels, we still run — the
    # metrics thread silently skips the powermetrics subprocess and we lose
    # only the GPU clock/power fields (mps memory still works without sudo).
    echo -e "${DIM}powermetrics needs sudo for GPU clock/power metrics${NC}"
    sudo -v 2>/dev/null || echo -e "${DIM}(skipped — will run without GPU clock/power metrics)${NC}"

    (cd training && source .venv/bin/activate && \
     METAMON_CACHE_DIR="$(pwd)/models" \
     PYTORCH_ENABLE_MPS_FALLBACK=1 \
     python inference_server.py) &
    PIDS+=($!)

    echo "Waiting for inference server..."
    for i in $(seq 1 120); do
        if curl -s "${INFERENCE_URL}/health" > /dev/null 2>&1; then
            echo -e "${GREEN}Kakuna ready!${NC}"
            break
        fi
        if ! kill -0 "${PIDS[0]}" 2>/dev/null; then
            echo "Inference server died."
            exit 1
        fi
        sleep 1
    done

    AGENT_FLAG="--agent rl --inference-url ${INFERENCE_URL}"
else
    echo -e "${CYAN}=== PokeRaft — 3-node cluster (random agent) ===${NC}"
    AGENT_FLAG=""
fi

echo -e "${CYAN}=== Starting Raft cluster ===${NC}"
echo -e "${DIM}node 1 → http://127.0.0.1:8001${NC}"
echo -e "${DIM}node 2 → http://127.0.0.1:8002${NC}"
echo -e "${DIM}node 3 → http://127.0.0.1:8003${NC}"

# Launch all three nodes. Each gets the full bot count — only the leader
# actually drives the sim, the others wait in run_simulation's leader check.
for id in 1 2 3; do
    case $id in
        1) peers=$PEERS_1 ;;
        2) peers=$PEERS_2 ;;
        3) peers=$PEERS_3 ;;
    esac
    raft_port=$((9000 + id))
    http_port=$((8000 + id))
    prefix="[n${id}]"
    cargo run -p node --quiet -- \
        --id $id \
        --raft-port $raft_port \
        --http-port $http_port \
        --peers "$peers" \
        --bots 30 \
        $AGENT_FLAG \
        2>&1 | sed "s/^/${prefix} /" &
    PIDS+=($!)
done

# Block until the user kills the script (the trap handles the rest).
# macOS default bash (3.2) has no `wait -n`, so we just wait on all.
wait
