#!/usr/bin/env python3
"""Master one-command orchestrator (AEA Data Editor style)."""

import subprocess
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent


def run_step(script_name: str):
    path = CODE_DIR / script_name
    print(f"\n=== Running {script_name} ===", flush=True)
    res = subprocess.run([sys.executable, str(path)], check=True)
    return res.returncode


def main():
    run_step("01_generate_synthetic_panel.py")
    run_step("02_clean_and_audit.py")
    run_step("03_estimate_did_iv_event_study.py")
    print("\n[MASTER] Full replication succeeded! Check output/tables/ and output/figures/.")


if __name__ == "__main__":
    main()
