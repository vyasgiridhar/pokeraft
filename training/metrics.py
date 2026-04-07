"""GPU metrics collector for PokeRaft inference.

Exposes a single global METRICS dict that two background threads keep fresh:

1. _mem_loop — polls torch.mps.current_allocated_memory() every 500ms. No sudo,
   always available when MPS is present.

2. _powermetrics_loop — spawns `sudo -n powermetrics --samplers gpu_power` and
   parses its streaming output for GPU frequency, power, active residency, and
   CPU power. Requires cached sudo credentials (run `sudo -v` before launch,
   or let run.sh do it for you). Degrades gracefully: if sudo -n fails, the
   powermetrics-only fields stay None and the memory-only fields still update.
"""
import re
import subprocess
import threading
import time

_FREQ_RE = re.compile(r"GPU HW active frequency:\s+(\d+)\s*MHz")
_ACTIVE_RE = re.compile(r"GPU HW active residency:\s+([\d.]+)\s*%")
_GPU_POWER_RE = re.compile(r"GPU Power:\s+(\d+)\s*mW")
_CPU_POWER_RE = re.compile(r"CPU Power:\s+(\d+)\s*mW")

METRICS = {
    "device": "cpu",
    "mps_current_mb": None,
    "mps_driver_mb": None,
    "gpu_freq_mhz": None,
    "gpu_power_mw": None,
    "gpu_active_pct": None,
    "cpu_power_mw": None,
    "powermetrics_available": False,
    "last_update": 0.0,
}

_started = False
_lock = threading.Lock()


def _update_mps_memory() -> None:
    try:
        import torch

        if torch.backends.mps.is_available():
            with _lock:
                METRICS["device"] = "mps"
                METRICS["mps_current_mb"] = (
                    torch.mps.current_allocated_memory() / (1024 * 1024)
                )
                METRICS["mps_driver_mb"] = (
                    torch.mps.driver_allocated_memory() / (1024 * 1024)
                )
                METRICS["last_update"] = time.time()
    except Exception:
        pass


def _mem_loop() -> None:
    while True:
        _update_mps_memory()
        time.sleep(0.5)


def _powermetrics_loop() -> None:
    # Try sudo -n (non-interactive). If creds aren't cached, this exits
    # immediately with a non-zero status and we silently give up.
    try:
        proc = subprocess.Popen(
            [
                "sudo",
                "-n",
                "powermetrics",
                "--samplers",
                "gpu_power",
                "-i",
                "1000",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,  # line buffered
        )
    except FileNotFoundError:
        return

    # Give sudo a moment to either authenticate or fail.
    time.sleep(0.3)
    if proc.poll() is not None:
        # Exited already — sudo -n failed because creds weren't cached.
        return

    with _lock:
        METRICS["powermetrics_available"] = True

    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            if not line:
                continue
            with _lock:
                if m := _FREQ_RE.search(line):
                    METRICS["gpu_freq_mhz"] = int(m.group(1))
                elif m := _ACTIVE_RE.search(line):
                    METRICS["gpu_active_pct"] = float(m.group(1))
                elif m := _GPU_POWER_RE.search(line):
                    METRICS["gpu_power_mw"] = int(m.group(1))
                elif m := _CPU_POWER_RE.search(line):
                    METRICS["cpu_power_mw"] = int(m.group(1))
                METRICS["last_update"] = time.time()
    except Exception:
        pass
    finally:
        try:
            proc.terminate()
        except Exception:
            pass


def start() -> None:
    """Kick off the background collectors. Idempotent."""
    global _started
    if _started:
        return
    _started = True
    threading.Thread(target=_mem_loop, daemon=True, name="metrics-mem").start()
    threading.Thread(
        target=_powermetrics_loop, daemon=True, name="metrics-power"
    ).start()


def snapshot() -> dict:
    """Return a copy of the current metrics dict."""
    with _lock:
        return dict(METRICS)
