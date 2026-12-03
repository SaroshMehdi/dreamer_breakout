import argparse
import csv
import os
import shutil
import subprocess
import sys
import time

methods = ["fixed5", "fixed10", "fixed15", "adaptive", "random", "yoked"]
tuneRule = "shifted"
tuneGrid = [(1.1, 1.25), (1.25, 1.5), (1.5, 2.0)]


def yokedProbs(adaptiveDir):
    # share of 5, 10 and 15 step updates in the adaptive run of the same seed and rule
    with open(os.path.join(adaptiveDir, "train.csv")) as f:
        last = list(csv.DictReader(f))[-1]
    counts = [float(last[c]) for c in ["count5", "count10", "count15"]]
    return ",".join(f"{c / sum(counts):.4f}" for c in counts)


def methodArgs(method, ruleDir, low, high):
    if method.startswith("fixed"):
        return ["--horizonMode", "fixed", "--horizon", method[5:]]
    if method == "adaptive":
        return ["--horizonMode", "adaptive", "--lowRatio", str(low), "--highRatio", str(high)]
    if method == "random":
        return ["--horizonMode", "random"]
    return ["--horizonMode", "random", "--horizonProbs", yokedProbs(os.path.join(ruleDir, "adaptive"))]


def runJobs(jobs, parallel, device):
    pending = [j for j in jobs if not os.path.exists(os.path.join(j[0], "done.txt"))]
    print(f"{len(jobs) - len(pending)} already done, {len(pending)} to run")
    running = []
    while pending or running:
        while pending and len(running) < parallel:
            logDir, args = pending.pop(0)
            # a half finished run is started again from scratch
            shutil.rmtree(logDir, ignore_errors=True)
            os.makedirs(logDir)
            out = open(os.path.join(logDir, "log.txt"), "w")
            command = [sys.executable, "train.py", "--logDir", logDir, "--device", device] + args()
            running.append((subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT), logDir))
            print("started", logDir, flush=True)
        time.sleep(2)
        for process, logDir in running:
            if process.poll() is not None:
                print("finished" if process.returncode == 0 else "FAILED, see log.txt in", logDir, flush=True)
        running = [(p, d) for p, d in running if p.poll() is None]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["base", "tune", "eval"])
    parser.add_argument("--root", default="runs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--rules", nargs="+", default=["reversed", "noisy"])
    parser.add_argument("--methods", nargs="+", default=methods)
    parser.add_argument("--baseSteps", type=int, default=25000)
    parser.add_argument("--postSteps", type=int, default=12000)
    parser.add_argument("--replayKeep", type=int, default=1000)
    parser.add_argument("--lowRatio", type=float, default=1.25)
    parser.add_argument("--highRatio", type=float, default=1.5)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    def branch(seed, rule, extra):
        base = os.path.join(args.root, f"seed{seed}", "base", "latest.pt")
        return ["--seed", str(seed), "--resume", base, "--rule", rule, "--replayKeep", str(args.replayKeep), "--totalSteps", str(args.baseSteps + args.postSteps)] + extra

    if args.stage == "base":
        jobs = [(os.path.join(args.root, f"seed{s}", "base"), lambda s=s: ["--seed", str(s), "--totalSteps", str(args.baseSteps)]) for s in args.seeds]
        runJobs(jobs, args.parallel, args.device)
    if args.stage == "tune":
        jobs = []
        for s in args.seeds:
            for low, high in tuneGrid:
                logDir = os.path.join(args.root, f"seed{s}", "tune_" + tuneRule, f"adaptive_{low}_{high}")
                jobs.append((logDir, lambda s=s, low=low, high=high: branch(s, tuneRule, methodArgs("adaptive", "", low, high))))
        runJobs(jobs, args.parallel, args.device)
    if args.stage == "eval":
        assert tuneRule not in args.rules, "the tuning rule must stay out of the evaluation"
        # yoked runs need the finished adaptive run, so they go in a second pass
        for group in [[m for m in args.methods if m != "yoked"], [m for m in args.methods if m == "yoked"]]:
            jobs = []
            for s in args.seeds:
                for rule in args.rules:
                    ruleDir = os.path.join(args.root, f"seed{s}", rule)
                    for method in group:
                        jobs.append((os.path.join(ruleDir, method), lambda s=s, rule=rule, ruleDir=ruleDir, method=method: branch(s, rule, methodArgs(method, ruleDir, args.lowRatio, args.highRatio))))
            runJobs(jobs, args.parallel, args.device)


if __name__ == "__main__":
    main()
