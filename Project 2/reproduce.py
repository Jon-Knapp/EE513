"""Reproduce every Project 2 number, figure and results2.json with one command.

    uv sync --group learning
    uv pip install ultralytics          # the detector (Part C); weights download once from GitHub
    cd "Project 2"
    uv run python reproduce.py          # everything, including training (~45 min on a laptop CPU)
    uv run python reproduce.py --fast   # reuse the trained models in models/ (~25 min)

Needs the captures in Project 2 Captures/ (bursts, dark frames, detector pairs) and the Project 1
LED white sheet (../Project 1/Homework 4 Image Captures/LED/white.DNG). DNGs are not in git.
"""

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(*args):
    print(f"\n=== {' '.join(args)}", flush=True)
    t = time.perf_counter()
    subprocess.run([sys.executable, *args], cwd=HERE, check=True)
    print(f"=== {time.perf_counter() - t:.0f} s", flush=True)


def main():
    fast = "--fast" in sys.argv
    run("-m", "pytest", "-q", "tests")
    run("p2_partA.py")
    run("p2_partB.py", *(["--eval-only"] if fast else []), "--lpips")
    run("p2_partB_diag.py")
    run("p2_partC.py", "latency")
    run("p2_quant.py", "--lpips")
    run("p2_partC.py", "detector")
    run("make_results2.py")


if __name__ == "__main__":
    main()
