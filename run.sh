#!/bin/bash
set -e
cd "$(dirname "$0")"

AGENT="${1:-random}"

GREEN='\033[0;32m'
CYAN='\033[0;36m'
NC='\033[0m'

if [ "$AGENT" = "rl" ]; then
    echo -e "${CYAN}=== PokeRaft + Kakuna (142M) ===${NC}"

    # Start inference server (Python 3.10 venv)
    (cd training && source .venv/bin/activate && \
     METAMON_CACHE_DIR="$(pwd)/models" python inference_server.py) &
    INFERENCE_PID=$!
    trap "kill $INFERENCE_PID 2>/dev/null; echo 'Inference server stopped.'" EXIT

    echo "Waiting for inference server..."
    for i in $(seq 1 120); do
        if curl -s "http://127.0.0.1:8002/health" > /dev/null 2>&1; then
            echo -e "${GREEN}Kakuna ready!${NC}"
            break
        fi
        if ! kill -0 $INFERENCE_PID 2>/dev/null; then
            echo "Inference server died."
            exit 1
        fi
        sleep 1
    done

    echo -e "${CYAN}=== Starting Raft node ===${NC}"
    cargo run -p node -- --standalone --bots 30 --agent rl --inference-url "http://127.0.0.1:8002"
else
    echo -e "${CYAN}=== PokeRaft (random agent) ===${NC}"
    cargo run -p node -- --standalone --bots 30
fi
