"""Kakuna (142M) inference wrapper for PokeRaft.

Loads via metamon API, runs on CPU. Maintains per-battle KV cache
so the causal transformer attends to full battle history.
"""
import os
from pathlib import Path

os.environ.setdefault("METAMON_CACHE_DIR", str(Path(__file__).parent / "models"))

import numpy as np
import torch

torch._dynamo.config.suppress_errors = True


class MetamonPolicy:
    def __init__(self):
        self.policy = None
        self.hidden_states: dict[int, object] = {}
        self._load()

    def _load(self):
        from metamon.rl.pretrained import get_pretrained_model

        print("Loading Kakuna (142M)...")
        config = get_pretrained_model("Kakuna")
        exp = config.initialize_agent(checkpoint=34, log=False, action_temperature=1.0)
        self.policy = exp.policy
        self.policy.cpu()
        self.policy.eval()
        n = sum(p.numel() for p in self.policy.parameters())
        print(f"Kakuna ready: {n:,} params on CPU")

    def _get_hidden(self, battle_id: int):
        if battle_id not in self.hidden_states:
            self.hidden_states[battle_id] = (
                self.policy.traj_encoder.init_hidden_state(
                    batch_size=1, device=torch.device("cpu")
                )
            )
        return self.hidden_states[battle_id]

    def predict(self, obs: dict, battle_id: int = 0) -> int:
        hidden = self._get_hidden(battle_id)

        text_t = torch.tensor(obs["text_tokens"], dtype=torch.long).unsqueeze(0).unsqueeze(0)
        nums_t = torch.tensor(obs["numbers"], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        illegal_t = torch.tensor(obs["illegal_actions"], dtype=torch.bool).unsqueeze(0).unsqueeze(0)

        obs_dict = {
            "text_tokens": text_t,
            "numbers": nums_t,
            "illegal_actions": illegal_t,
        }
        rl2s = torch.zeros(1, 1, 14)
        time_idxs = torch.zeros(1, 1, 1, dtype=torch.long)

        with torch.no_grad():
            actions, hidden = self.policy.get_actions(
                obs_dict, rl2s, time_idxs, hidden_state=hidden, sample=True
            )

        self.hidden_states[battle_id] = hidden
        return actions[0, 0].item()

    def clear_trajectory(self, battle_id: int):
        self.hidden_states.pop(battle_id, None)

    def clear_all(self):
        self.hidden_states.clear()
