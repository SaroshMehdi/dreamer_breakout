"""Confirmation run on new seeds (see "Confirmation run" in the README; the test was fixed before running).

  1. base   seeds 10-19, normal rules, 25,000 steps, entropy 0.0003, fixed 15 (same settings as seeds 0-9): 10 runs
  2. eval   fixed15, entadapt, entyoked on `reversed`, seeds 10-19, settings from runs_v2/picked.json: 30 runs
  3. report paired tables for `reversed`

Every stage skips finished runs, so it can be stopped and restarted.
Usage: python run_confirm.py --device cuda --parallel 5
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
    parser.add_argument("--seeds", nargs="+", default=[str(s) for s in range(10, 20)])
    args = parser.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    run_all.root = args.root
    if os.name == "nt":
        # ask Windows not to idle-sleep while this process runs (released automatically when it exits)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    common = ["--root", args.root, "--baseRoot", args.baseRoot, "--parallel", str(args.parallel), "--device", args.device, "--ensemble", "0"]
    log("confirmation run: 10 baselines, then 30 evaluation runs (finished ones are skipped)")
    # baselines use the DreamerV3 entropy, like seeds 0-9; picked.json's 0.003 applies only after the change
    run(["experiment.py", "--stage", "base", "--seeds", *args.seeds, "--entropyScale", "0.0003", *common])
    run(["experiment.py", "--stage", "eval", "--seeds", *args.seeds, "--rules", "reversed", "--methods", "fixed15", "entadapt", "entyoked", *common])
    run(["report.py", "--root", args.root, "--baseRoot", args.baseRoot, "--rule", "reversed", "--ref", "fixed15"])
    log("CONFIRMATION RUN DONE")


if __name__ == "__main__":
    main()
