"""Download Kakuna (142M) pretrained model from HuggingFace.

The model lives at jakegrigsby/metamon on HF. We download the checkpoint
and gin config needed to reconstruct the AMAGO architecture.
"""
import os
import sys

REPO_ID = "jakegrigsby/metamon"
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")


def download_kakuna():
    from huggingface_hub import snapshot_download, hf_hub_download

    os.makedirs(MODEL_DIR, exist_ok=True)

    print(f"Downloading Kakuna model from {REPO_ID}...")
    print(f"Destination: {MODEL_DIR}")

    # Download entire kakuna subfolder from the HF repo
    # This gets: config.gin, ckpts/policy_weights/policy_epoch_34.pt, etc.
    try:
        path = snapshot_download(
            repo_id=REPO_ID,
            allow_patterns=["kakuna/**"],
            local_dir=MODEL_DIR,
            local_dir_use_symlinks=False,
        )
        print(f"Downloaded to: {path}")
    except Exception as e:
        print(f"snapshot_download failed ({e}), trying individual files...")
        # Fallback: download specific files
        for filename in [
            "kakuna/ckpts/policy_weights/policy_epoch_34.pt",
            "kakuna/config.gin",
        ]:
            try:
                p = hf_hub_download(
                    repo_id=REPO_ID,
                    filename=filename,
                    local_dir=MODEL_DIR,
                    local_dir_use_symlinks=False,
                )
                print(f"  {filename} -> {p}")
            except Exception as inner:
                print(f"  FAILED {filename}: {inner}")

    # Verify
    ckpt_path = os.path.join(MODEL_DIR, "kakuna", "ckpts", "policy_weights", "policy_epoch_34.pt")
    if os.path.exists(ckpt_path):
        size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
        print(f"\nCheckpoint: {ckpt_path} ({size_mb:.1f} MB)")
    else:
        print(f"\nWARNING: Checkpoint not found at {ckpt_path}")
        print("Check the HF repo structure manually:")
        print(f"  https://huggingface.co/{REPO_ID}")
        # List what we did download
        for root, dirs, files in os.walk(MODEL_DIR):
            for f in files:
                fp = os.path.join(root, f)
                print(f"  Found: {fp}")


def inspect_checkpoint():
    """Inspect downloaded checkpoint structure."""
    import torch

    ckpt_path = os.path.join(MODEL_DIR, "kakuna", "ckpts", "policy_weights", "policy_epoch_34.pt")
    if not os.path.exists(ckpt_path):
        print("No checkpoint to inspect.")
        return

    print("\n=== Checkpoint Inspection ===")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if isinstance(ckpt, dict):
        print(f"Top-level keys: {list(ckpt.keys())}")
        for key in ckpt:
            val = ckpt[key]
            if isinstance(val, dict):
                print(f"  {key}: dict with {len(val)} keys")
                for k in list(val.keys())[:5]:
                    if hasattr(val[k], "shape"):
                        print(f"    {k}: {val[k].shape} {val[k].dtype}")
                if len(val) > 5:
                    print(f"    ... and {len(val) - 5} more")
            elif hasattr(val, "shape"):
                print(f"  {key}: {val.shape} {val.dtype}")
            else:
                print(f"  {key}: {type(val).__name__}")
    else:
        print(f"Checkpoint type: {type(ckpt).__name__}")


if __name__ == "__main__":
    download_kakuna()
    if "--inspect" in sys.argv:
        inspect_checkpoint()
