"""Runs the lean v2 plan (100 runs instead of about 295). Every stage skips finished runs, so it can be stopped and restarted.

  1. tune     gap thresholds (3 pairs) and entadapt boost (gap signal, 2 values) on `shifted`, seeds 0-4: 25 runs
  2. pick     best settings into <root>/picked.json (entropyScale 0.003 is already there)
  3. eval     fixed15, gap, yoked_gap, entadapt, entyoked
              reversed, seeds 0-9: 50 runs (the main test)
              noisy 0.25, seeds 0-4: 25 runs (secondary)
  4. reports  paired against gap, per rule

What is left out compared with run_all.py, and why:
  - entropy 0.01: going from 0.001 to 0.003 added only +0.18, so the grid is close to flat
  - KL `adaptive` and its yoked control: v1 already tested KL on reversed
  - fixed5, fixed10, random: yoked_gap already answers whether the timing matters; v1 has these at the old entropy
  - a second noise level, and seeds 5-9 on noisy: cut to save about 5 hours
  - disagree and openloop: openloop was too noisy; disagree is dropped to save time
  - --ensemble 0: the ensemble heads are only needed for disagree; they never change the agent (own optimizer, detached input)

Usage: python run_lean.py --device cuda --parallel 5
Progress goes to <root>/pipeline_log.txt.
"""
import argparse
import ctypes
import os
import run_all
from run_all import log, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="runs_v2")
    parser.add_argument("--baseRoot", default="runs")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--parallel", type=int, default=5)
    parser.add_argument("--seeds", nargs="+", default=[str(s) for s in range(10)])
    parser.add_argument("--tuneSeeds", nargs="+", default=["0", "1", "2", "3", "4"])
    parser.add_argument("--noisySeeds", nargs="+", default=["0", "1", "2", "3", "4"])
    args = parser.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    run_all.root = args.root
    os.makedirs(args.root, exist_ok=True)
    if os.name == "nt":
        # ask Windows not to idle-sleep while this process runs (released automatically when it exits)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    common = ["--root", args.root, "--baseRoot", args.baseRoot, "--parallel", str(args.parallel), "--device", args.device, "--ensemble", "0"]
    tune = ["--tuneMethods", "gap", "entadapt", "--entSignals", "gap"]

    methods = ["fixed15", "gap", "entadapt", "yoked_gap", "entyoked"]
    log("lean plan: tune 25, eval 75 runs (finished ones are skipped)")
    run(["experiment.py", "--stage", "tune", "--seeds", *args.tuneSeeds, *tune, *common])
    run(["experiment.py", "--stage", "pick", *tune, *common])
    run(["experiment.py", "--stage", "eval", "--seeds", *args.seeds, "--rules", "reversed", "--methods", *methods, *common])
    run(["experiment.py", "--stage", "eval", "--seeds", *args.noisySeeds, "--rules", "noisy", "--methods", *methods, *common])
    for rule in ["reversed", "noisy"]:
        run(["report.py", "--root", args.root, "--baseRoot", args.baseRoot, "--rule", rule, "--ref", "gap"])
    run(["report.py", "--root", args.root, "--baseRoot", args.baseRoot, "--rule", "tune_shifted"])
    log("LEAN PLAN DONE")


if __name__ == "__main__":
    main()
