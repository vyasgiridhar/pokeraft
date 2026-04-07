"""Dump full checkpoint structure to understand the AMAGO architecture."""
import os
import sys
from pathlib import Path
from collections import defaultdict

import torch

CKPT = Path(__file__).parent / "models" / "kakuna" / "ckpts" / "policy_weights" / "policy_epoch_34.pt"

def main():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)

    # Group by top-level module
    groups = defaultdict(list)
    total_params = 0
    for key, val in ckpt.items():
        parts = key.split(".")
        group = parts[0]
        if hasattr(val, "shape"):
            n = val.numel()
            total_params += n
            groups[group].append((key, list(val.shape), val.dtype, n))
        else:
            groups[group].append((key, type(val).__name__, None, 0))

    print(f"Total parameter tensors: {len(ckpt)}")
    print(f"Total parameters: {total_params:,}")
    print(f"Total parameters (M): {total_params / 1e6:.1f}M")
    print()

    for group_name in sorted(groups.keys()):
        items = groups[group_name]
        group_params = sum(i[3] for i in items)
        print(f"=== {group_name} ({len(items)} tensors, {group_params:,} params) ===")
        for key, shape, dtype, n in items:
            print(f"  {key}: {shape} ({n:,})")
        print()

if __name__ == "__main__":
    main()
