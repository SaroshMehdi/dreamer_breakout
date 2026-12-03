"""Runs the whole protocol overnight: baselines, threshold tuning on `shifted`, threshold pick, evaluation, reports.

Usage: python run_all.py --device cuda --parallel 4
       python run_all.py --seeds 3 4 5 --rules reversed --lowRatio 1.25 --highRatio 1.5   (extra seeds, reuse thresholds)
Stages skip finished runs, so it can be restarted. Progress goes to runs/pipeline_log.txt.
"""
import argparse
import csv
import ctypes
import os
import subprocess
import sys
import time

seeds = ["0", "1", "2"]
evalRules = ["reversed", "noisy"]
methods = ["fixed5", "fixed10", "fixed15", "adaptive", "random", "yoked"]
tuneGrid = [(1.1, 1.25), (1.25, 1.5), (1.5, 2.0)]


def log(text):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}"
    print(line, flush=True)
    with open(os.path.join("runs", "pipeline_log.txt"), "a") as f:
        f.write(line + "\n")


def run(command):
    log("running: " + " ".join(command))
    start = time.time()
    subprocess.run([sys.executable] + command, check=True)
    log(f"finished in {(time.time() - start) / 60:.1f} min")


def requireDone(dirs, stage):
    missing = [d for d in dirs if not os.path.exists(os.path.join(d, "done.txt"))]
    if missing:
        log(f"STOPPING: {stage} has {len(missing)} unfinished runs, see log.txt in: " + ", ".join(missing))
        sys.exit(1)


def meanOf(cell):
    return float(cell.split("±")[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--seeds", nargs="+", default=seeds)
    parser.add_argument("--rules", nargs="+", default=evalRules)
    # give both to skip tuning and reuse thresholds picked earlier
    parser.add_argument("--lowRatio", default="")
    parser.add_argument("--highRatio", default="")
    args = parser.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("runs", exist_ok=True)
    if os.name == "nt":
        # ask Windows not to idle-sleep while this process runs (released automatically when it exits)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    common = ["--seeds", *args.seeds, "--parallel", str(args.parallel), "--device", args.device]

    run(["experiment.py", "--stage", "base", *common])
    requireDone([f"runs/seed{s}/base" for s in args.seeds], "base")

    if args.lowRatio and args.highRatio:
        low, high = args.lowRatio, args.highRatio
        log(f"using given thresholds lowRatio {low}, highRatio {high} (no tuning)")
    else:
        run(["experiment.py", "--stage", "tune", *common])
        requireDone([f"runs/seed{s}/tune_shifted/adaptive_{lo}_{hi}" for s in args.seeds for lo, hi in tuneGrid], "tune")
        run(["report.py", "--rule", "tune_shifted"])
        with open("runs/report_tune_shifted.csv") as f:
            rows = list(csv.DictReader(f))
        # the protocol's rule: highest mean score after the change, averaged over seeds
        best = max(rows, key=lambda r: meanOf(r["mean score after"]))
        low, high = best["method"].split("_")[1:]
        log("tuning results (mean score after, over seeds): " + "; ".join(f"{r['method']} {r['mean score after']}" for r in rows))
        log(f"PICKED lowRatio {low}, highRatio {high}")
        with open("runs/picked_thresholds.txt", "w") as f:
            f.write(f"lowRatio {low}\nhighRatio {high}\npicked from: {best['method']} mean score after {best['mean score after']}\n")

    run(["experiment.py", "--stage", "eval", *common, "--rules", *args.rules, "--lowRatio", low, "--highRatio", high])
    requireDone([f"runs/seed{s}/{r}/{m}" for s in args.seeds for r in args.rules for m in methods], "eval")
    for rule in args.rules:
        run(["report.py", "--rule", rule])
    log("ALL DONE")


if __name__ == "__main__":
    main()
