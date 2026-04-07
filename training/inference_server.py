"""FastAPI inference server for PokeRaft.

Loads Kakuna (142M) on startup, serves action predictions via HTTP.
The Rust node's RLAgent calls POST /predict for each bot's turn.

Usage:
    cd training && source .venv/bin/activate
    METAMON_CACHE_DIR=$(pwd)/models python inference_server.py
"""
import os
import time
from pathlib import Path

os.environ.setdefault("METAMON_CACHE_DIR", str(Path(__file__).parent / "models"))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import metrics as metrics_mod

ROOT = Path(__file__).parent.parent

model_instance = None
bridge_instance = None


def get_model():
    global model_instance
    if model_instance is None:
        from model import MetamonPolicy
        t0 = time.time()
        model_instance = MetamonPolicy()
        print(f"Model loaded in {time.time() - t0:.1f}s")
    return model_instance


def get_bridge():
    global bridge_instance
    if bridge_instance is None:
        from obs_bridge import ObservationBridge
        bridge_instance = ObservationBridge(str(ROOT / "data"))
        print("Observation bridge ready")
    return bridge_instance


app = FastAPI(title="PokeRaft Inference")

# The UI lives on one of the Rust node HTTP ports (8001/8002/8003) and fetches
# /metrics directly from this server. Permissive CORS is fine — we only ever
# bind to 127.0.0.1 anyway.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    battle_state: dict
    player_id: int
    battle_id: int = 0


class PredictResponse(BaseModel):
    action_type: str
    index: int
    raw_action: int
    inference_ms: float


@app.on_event("startup")
async def startup():
    # Kick off GPU metrics collectors first so they have a reading by the time
    # the browser polls /metrics.
    metrics_mod.start()
    get_bridge()
    get_model()
    snap = metrics_mod.snapshot()
    print(f"Metrics: device={snap['device']} powermetrics={'yes' if snap['powermetrics_available'] else 'no (run sudo -v for GPU clock/power)'}")
    print("\n=== Inference server ready on :8020 ===")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": model_instance is not None,
        "battles": len(model_instance.hidden_states) if model_instance else 0,
    }


@app.get("/metrics")
async def metrics():
    return metrics_mod.snapshot()


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    bridge = get_bridge()
    model = get_model()
    t0 = time.time()

    obs = bridge.encode(req.battle_state, req.player_id)
    raw_action = model.predict(obs, battle_id=req.battle_id)

    player = None
    p1 = req.battle_state.get("player1")
    p2 = req.battle_state.get("player2")
    if p1 and p1["id"] == req.player_id:
        player = p1
    elif p2 and p2["id"] == req.player_id:
        player = p2
    if player is None:
        raise HTTPException(400, "player_id not found in battle_state")

    action = bridge.decode_action(raw_action, player)
    elapsed_ms = (time.time() - t0) * 1000

    return PredictResponse(
        action_type=action["type"],
        index=action.get("move_index", action.get("slot", 0)),
        raw_action=raw_action,
        inference_ms=elapsed_ms,
    )


@app.post("/clear")
async def clear_trajectories(battle_id: int = -1):
    model = get_model()
    if battle_id >= 0:
        model.clear_trajectory(battle_id)
        return {"cleared": battle_id}
    else:
        model.clear_all()
        return {"cleared": "all"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8020, log_level="info")
