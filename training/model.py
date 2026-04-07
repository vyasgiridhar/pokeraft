"""Kakuna (142M) inference wrapper for PokeRaft.

Loads via metamon API, runs on Apple Silicon GPU (MPS) when available,
CPU as fallback. Maintains per-battle KV cache so the causal transformer
attends to full battle history.
"""
import os
from pathlib import Path

os.environ.setdefault("METAMON_CACHE_DIR", str(Path(__file__).parent / "models"))
# Allow MPS to fall back to CPU for ops it hasn't implemented yet instead of
# crashing. Rare ops inside AMAGO (e.g. some indexing patterns) may hit this.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# Disable TorchDynamo / TorchInductor entirely. Reason: at batch=1 inference
# torch.compile is a net loss, and the MPS Inductor backend tries to fuse
# LayerNorm into a single Metal shader that hits the Metal compute kernel
# buffer binding limit (31 buffers). The compile fails, suppress_errors
# catches it and falls back to eager — which works, but spams the log with
# a thousand lines of Metal shader source on every fallback. Setting the
# env var before torch import makes torch.compile / @torch.compile
# decorators become no-ops project-wide. Must be set BEFORE torch import.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import torch


def _pick_device() -> torch.device:
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = _pick_device()


class MetamonPolicy:
    def __init__(self):
        self.policy = None
        self.device = DEVICE
        self.hidden_states: dict[int, object] = {}
        self._load()

    def _load(self):
        from metamon.rl.pretrained import get_pretrained_model

        print(f"Loading Kakuna (142M) onto {self.device}...")
        config = get_pretrained_model("Kakuna")
        exp = config.initialize_agent(checkpoint=34, log=False, action_temperature=1.0)
        self.policy = exp.policy
        self.policy.to(self.device)
        self.policy.eval()
        n = sum(p.numel() for p in self.policy.parameters())
        print(f"Kakuna ready: {n:,} params on {self.device}")

    def _get_hidden(self, battle_id: int):
        if battle_id not in self.hidden_states:
            self.hidden_states[battle_id] = (
                self.policy.traj_encoder.init_hidden_state(
                    batch_size=1, device=self.device
                )
            )
        return self.hidden_states[battle_id]

    def predict(self, obs: dict, battle_id: int = 0) -> int:
        hidden = self._get_hidden(battle_id)

        # Build tensors directly on the target device to skip a host→device
        # copy for every /predict call. On MPS this is zero-cost because the
        # allocator lives in unified memory, but the torch.as_tensor path
        # still pays host→device for the initial construction.
        text_t = torch.as_tensor(
            obs["text_tokens"], dtype=torch.long, device=self.device
        ).unsqueeze(0).unsqueeze(0)
        nums_t = torch.as_tensor(
            obs["numbers"], dtype=torch.float32, device=self.device
        ).unsqueeze(0).unsqueeze(0)
        illegal_t = torch.as_tensor(
            obs["illegal_actions"], dtype=torch.bool, device=self.device
        ).unsqueeze(0).unsqueeze(0)

        obs_dict = {
            "text_tokens": text_t,
            "numbers": nums_t,
            "illegal_actions": illegal_t,
        }
        rl2s = torch.zeros(1, 1, 14, device=self.device)
        time_idxs = torch.zeros(1, 1, 1, dtype=torch.long, device=self.device)

        with torch.no_grad():
            actions, hidden = self.policy.get_actions(
                obs_dict, rl2s, time_idxs, hidden_state=hidden, sample=True
            )

        self.hidden_states[battle_id] = hidden
        # .item() pulls the scalar back to CPU for the JSON response.
        return int(actions[0, 0].item())

    def clear_trajectory(self, battle_id: int):
        self.hidden_states.pop(battle_id, None)

    def clear_all(self):
        self.hidden_states.clear()
