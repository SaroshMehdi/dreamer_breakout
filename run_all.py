"""Runs the whole v2 protocol in one command. Every stage skips finished runs, so it can be stopped and restarted.

  1. base          normal-rules baselines (skipped when --baseRoot already has them, e.g. the v1 runs/ folder)
  2. tune_entropy  entropy bonus for every method, on `shifted` with fixed15
  3. tune          thresholds for each error signal, on `shifted`
  4. eval          all methods on the evaluation rules, plus extra noise levels
  5. reports       one per rule, each with a paired table, recovery rates and a signal check

Usage: python run_all.py --device cuda --parallel 4
       python run_all.py --root runs_v2 --baseRoot runs --seeds 0 1 2 3 4 5 6 7 8 9
Progress goes to <root>/pipeline_log.txt, picked settings to <root>/picked.json.
"""
import argparse
import ctypes
import os
import subprocess
import sys
import time

root = "runs_v2"


def log(text):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    print(line, flush=True)
    with open(os.path.join(root, "pipeline_log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(command):
    log("running: " + " ".join(command))
    start = time.time()
    subprocess.run([sys.executable] + command, check=True)
    log(f"finished in {(time.time() - start) / 60:.1f} min")


def main():
    global root
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="runs_v2")
    parser.add_argument("--baseRoot", default="runs", help="reuse these seed*/base checkpoints (the v1 baselines by default)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--seeds", nargs="+", default=[str(s) for s in range(10)])
    parser.add_argument("--tuneSeeds", nargs="+", default=["0", "1", "2", "3", "4"])
    parser.add_argument("--rules", nargs="+", default=["reversed", "noisy"])
    parser.add_argument("--extraNoise", nargs="*", default=["0.1", "0.5"], help="extra noise levels evaluated besides 0.25")
    parser.add_argument("--signals", nargs="+", default=["adaptive", "disagree", "gap", "openloop", "entadapt"], help="error-signal methods to tune and evaluate (entadapt adapts exploration instead of length); drop the ones the tune_entropy signal table shows are useless")
    parser.add_argument("--horizonMap", default="discrete", choices=["discrete", "continuous"])
    parser.add_argument("--skipTuning", action="store_true", help="reuse <root>/picked.json")
    args = parser.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    root = args.root
    os.makedirs(root, exist_ok=True)
    if os.name == "nt":
        # ask Windows not to idle-sleep while this process runs (released automatically when it exits)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    common = ["--root", root, "--baseRoot", args.baseRoot, "--parallel", str(args.parallel), "--device", args.device, "--horizonMap", args.horizonMap]

    from experiment import tuneSettings, entropyGrid
    methods = ["fixed5", "fixed10", "fixed15", *args.signals, "random", "yoked"] + (["entyoked"] if "entadapt" in args.signals else [])
    counts = {"tune_entropy": 0 if args.skipTuning else len(args.tuneSeeds) * len(entropyGrid),
              "tune": 0 if args.skipTuning else len(args.tuneSeeds) * sum(len(tuneSettings(m)) for m in args.signals),
              "eval": len(args.seeds) * len(methods) * (len(args.rules) + len(args.extraNoise))}
    # about 15 minutes per run per parallel slot on the RX 9060 XT
    hours = sum(counts.values()) * 15 / 60 / args.parallel
    log("runs to do (finished ones are skipped): " + ", ".join(f"{k} {v}" for k, v in counts.items()) + f" | roughly {hours:.0f} h at --parallel {args.parallel}")
    run(["experiment.py", "--stage", "base", "--seeds", *args.seeds, *common])
    if not args.skipTuning:
        run(["experiment.py", "--stage", "tune_entropy", "--seeds", *args.tuneSeeds, *common])
        run(["experiment.py", "--stage", "pick_entropy", *common])
        run(["experiment.py", "--stage", "tune", "--seeds", *args.tuneSeeds, "--tuneMethods", *args.signals, *common])
        run(["experiment.py", "--stage", "pick", "--tuneMethods", *args.signals, *common])
    run(["experiment.py", "--stage", "eval", "--seeds", *args.seeds, "--rules", *args.rules, "--methods", *methods, *common])
    for p in args.extraNoise:
        run(["experiment.py", "--stage", "eval", "--seeds", *args.seeds, "--rules", "noisy", "--noiseProb", p, "--methods", *methods, *common])
    reportRules = list(args.rules) + [f"noisy{float(p):g}" for p in args.extraNoise] + ["tune_entropy", "tune_shifted"]
    for rule in reportRules:
        run(["report.py", "--root", root, "--baseRoot", args.baseRoot, "--rule", rule])
    log("ALL DONE")


if __name__ == "__main__":
    main()
