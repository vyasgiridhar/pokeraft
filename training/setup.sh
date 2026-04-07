#!/bin/bash
set -e
cd "$(dirname "$0")"

echo "=== PokeRaft Training Setup ==="

# Create venv
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi
source .venv/bin/activate

# Install deps
echo "Installing dependencies (this takes a while - amago + metamon from git)..."
pip install --upgrade pip
pip install -r requirements.txt

# Download pretrained model
echo "Downloading Kakuna (142M) from HuggingFace..."
python download_model.py

echo ""
echo "=== Setup complete ==="
echo "Run inference server:"
echo "  source .venv/bin/activate"
echo "  python inference_server.py"
echo ""
echo "Then start the Raft node with RL agent:"
echo "  cargo run -p node -- --standalone --bots 30 --agent rl"
