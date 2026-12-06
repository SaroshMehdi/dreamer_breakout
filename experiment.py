import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from config import Config

# adaptive uses the latent KL (the original signal); disagree, gap and openloop are the newer signals
signalMethods = ["adaptive", "disagree", "gap", "openloop"]
# entadapt keeps 15 steps and instead raises the entropy bonus while an error signal is high;
# entyoked uses the same average entropy as entadapt, held constant, so only the timing differs
entropyMethods = ["entadapt"]
methods = ["fixed5", "fixed10", "fixed15", "adaptive", "disagree", "gap", "openloop", "random", "yoked", "entadapt", "entyoked"]
tuneRule = "shifted"
ratioGrid = [(1.1, 1.25), (1.25, 1.5), (1.5, 2.0)]
tauGrid = [1.25, 1.5, 2.0, 3.0]
entSignalGrid = ["kl", "gap"]
entBoostGrid = [3.0, 10.0]
entropyGrid = [3e-4, 1e-3, 3e-3]
defaults = {"adaptive": {"lowRatio": 1.25, "highRatio": 1.5}, "disagree": {"lowRatio": 1.25, "highRatio": 1.5},
            "gap": {"lowRatio": 1.25, "highRatio": 1.5}, "openloop": {"openTau": 1.5}, "entadapt": {"entSignal": "kl", "entBoost": 5.0}}


def pickedPath(root):
    return os.path.join(root, "picked.json")


def loadPicked(root):
    if os.path.exists(pickedPath(root)):
        with open(pickedPath(root)) as f:
            return json.load(f)
    return {}


def tuneSettings(method, entSignals=None):
    # (folder suffix, settings) for every grid point of a signal method; entSignals narrows the entadapt grid (lean plan: gap only)
    if method == "openloop":
        return [(f"{tau}", {"openTau": tau}) for tau in tauGrid]
    if method == "entadapt":
        return [(f"{sig}_{b:g}", {"entSignal": sig, "entBoost": b}) for sig in (entSignals or entSignalGrid) for b in entBoostGrid]
    return [(f"{lo}_{hi}", {"lowRatio": lo, "highRatio": hi}) for lo, hi in ratioGrid]


def flags(settings):
    return [x for k, v in settings.items() for x in ("--" + k, str(v))]


def yokedProbs(targetDir):
    # share of each length in the target run of the same seed and rule
    with open(os.path.join(targetDir, "train.csv")) as f:
        last = list(csv.DictReader(f))[-1]
    if "lengthCounts" in last:
        counts = [float(c) for c in last["lengthCounts"].split()]
    else:
        counts = [float(last[c]) for c in ["count5", "count10", "count15"]]
    return ",".join(f"{c / sum(counts):.4f}" for c in counts)


def baseEntropy(picked):
    return float(picked.get("entropyScale", Config.entropyScale))


def entropyMethodArgs(method, settings):
    return ["--horizonMode", "fixed", "--horizon", "15", "--entMode", "adaptive"] + flags(settings)


def yokedEntropy(targetDir, picked):
    # the average entropy multiplier the target run used, applied as a constant
    with open(os.path.join(targetDir, "train.csv")) as f:
        last = list(csv.DictReader(f))[-1]
    return baseEntropy(picked) * float(last["entMultMean"])


def methodArgs(method, ruleDir, picked):
    if method.startswith("fixed"):
        return ["--horizonMode", "fixed", "--horizon", method[5:]]
    if method in signalMethods:
        return ["--horizonMode", method] + flags(picked.get(method, defaults[method]))
    if method in entropyMethods:
        return entropyMethodArgs(method, picked.get(method, defaults[method]))
    if method == "entyoked":
        return ["--horizonMode", "fixed", "--horizon", "15", "--entropyScale", f"{yokedEntropy(os.path.join(ruleDir, 'entadapt'), picked):.6g}"]
    if method == "random":
        return ["--horizonMode", "random"]
    if method.startswith("yoked"):
        # yoked copies the length shares of an adaptive run (yoked_gap copies the gap run, and so on)
        target = method.split("_", 1)[1] if "_" in method else "adaptive"
        return ["--horizonMode", "random", "--horizonProbs", yokedProbs(os.path.join(ruleDir, target))]
    raise ValueError(method)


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


def pickBest(root, baseRoot, rule, prefix):
    """Grid point with the highest mean score after the change, averaged over seeds. Ties go to the earlier grid point."""
    from report import loadRuns
    import numpy as np
    runs = {m: rs for m, rs in loadRuns(root, rule, baseRoot).items() if m.startswith(prefix)}
    if not runs:
        raise SystemExit(f"no finished tuning runs for {prefix} under {root}/seed*/{rule}")
    scores = {m: float(np.mean([r["meanScore"] for r in rs])) for m, rs in runs.items()}
    recovered = {m: f"{sum(r['recovered'] for r in rs)}/{len(rs)}" for m, rs in runs.items()}
    for m in sorted(scores):
        print(f"  {m}: mean score after {scores[m]:.2f}, recovered {recovered[m]}")
    return max(scores, key=scores.get)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["base", "tune_entropy", "pick_entropy", "tune", "pick", "eval"])
    parser.add_argument("--root", default="runs")
    parser.add_argument("--baseRoot", default="", help="where seed*/base checkpoints live (default: root), so old baselines can be reused")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--rules", nargs="+", default=["reversed", "noisy"])
    parser.add_argument("--methods", nargs="+", default=methods)
    parser.add_argument("--tuneMethods", nargs="+", default=signalMethods + entropyMethods)
    parser.add_argument("--entSignals", nargs="+", default=entSignalGrid, help="signals the entadapt tuning grid tries (lean plan: gap)")
    parser.add_argument("--baseSteps", type=int, default=25000)
    parser.add_argument("--postSteps", type=int, default=12000)
    parser.add_argument("--replayKeep", type=int, default=1000)
    parser.add_argument("--noiseProb", type=float, default=0.25)
    # applied to every run this call starts; leave empty to use picked.json, then the train.py default
    parser.add_argument("--entropyScale", default="")
    parser.add_argument("--ensemble", type=int, default=5)
    parser.add_argument("--horizonMap", default="discrete", choices=["discrete", "continuous"])
    parser.add_argument("--lowRatio", type=float, default=None, help="override the adaptive thresholds instead of using picked.json")
    parser.add_argument("--highRatio", type=float, default=None)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    baseRoot = args.baseRoot or args.root
    os.makedirs(args.root, exist_ok=True)
    picked = loadPicked(args.root)
    if args.lowRatio is not None and args.highRatio is not None:
        picked["adaptive"] = {"lowRatio": args.lowRatio, "highRatio": args.highRatio}
    entropy = args.entropyScale or str(picked.get("entropyScale", ""))
    common = ["--ensemble", str(args.ensemble), "--horizonMap", args.horizonMap, "--noiseProb", str(args.noiseProb)] + (["--entropyScale", entropy] if entropy else [])

    def branch(seed, rule, extra, entropyOverride=None):
        base = os.path.join(baseRoot, f"seed{seed}", "base", "latest.pt")
        out = ["--seed", str(seed), "--resume", base, "--rule", rule, "--replayKeep", str(args.replayKeep), "--totalSteps", str(args.baseSteps + args.postSteps)] + common + extra
        if entropyOverride is not None:
            out += ["--entropyScale", str(entropyOverride)]
        return out

    def seedDir(seed):
        return os.path.join(args.root, f"seed{seed}")

    def ruleFolder(rule):
        # other noise levels get their own folder, e.g. noisy0.5
        return f"noisy{args.noiseProb:g}" if rule == "noisy" and args.noiseProb != 0.25 else rule

    if args.stage == "base":
        jobs = [(os.path.join(baseRoot, f"seed{s}", "base"), lambda s=s: ["--seed", str(s), "--totalSteps", str(args.baseSteps)] + common) for s in args.seeds]
        runJobs(jobs, args.parallel, args.device)

    if args.stage == "tune_entropy":
        # entropy is a setting shared by every method, so it is tuned once, with the DreamerV3 default length
        jobs = [(os.path.join(seedDir(s), "tune_entropy", f"fixed15_ent{e}"), lambda s=s, e=e: branch(s, tuneRule, methodArgs("fixed15", "", picked), e)) for s in args.seeds for e in entropyGrid]
        runJobs(jobs, args.parallel, args.device)

    if args.stage == "pick_entropy":
        best = pickBest(args.root, baseRoot, "tune_entropy", "fixed15_ent")
        picked["entropyScale"] = float(best.split("_ent")[1])
        print("PICKED entropyScale", picked["entropyScale"])

    if args.stage == "tune":
        jobs = []
        for s in args.seeds:
            for method in args.tuneMethods:
                for suffix, settings in tuneSettings(method, args.entSignals):
                    logDir = os.path.join(seedDir(s), "tune_" + tuneRule, f"{method}_{suffix}")
                    args_ = entropyMethodArgs(method, settings) if method in entropyMethods else ["--horizonMode", method] + flags(settings)
                    jobs.append((logDir, lambda s=s, args_=args_: branch(s, tuneRule, args_)))
        runJobs(jobs, args.parallel, args.device)

    if args.stage == "pick":
        for method in args.tuneMethods:
            print(method)
            best = pickBest(args.root, baseRoot, "tune_" + tuneRule, method + "_")
            suffix = best[len(method) + 1:]
            picked[method] = dict(next(s for x, s in tuneSettings(method, args.entSignals) if x == suffix))
            print("PICKED", method, picked[method])

    if args.stage in ("pick", "pick_entropy"):
        with open(pickedPath(args.root), "w") as f:
            json.dump(picked, f, indent=2)
        print("saved", pickedPath(args.root))

    if args.stage == "eval":
        assert tuneRule not in args.rules, "the tuning rule must stay out of the evaluation"
        # yoked runs need their finished target run, so they go in a second pass
        isYoked = lambda m: m.startswith("yoked") or m == "entyoked"
        for group in [[m for m in args.methods if not isYoked(m)], [m for m in args.methods if isYoked(m)]]:
            jobs = []
            for s in args.seeds:
                for rule in args.rules:
                    ruleDir = os.path.join(seedDir(s), ruleFolder(rule))
                    for method in group:
                        jobs.append((os.path.join(ruleDir, method), lambda s=s, rule=rule, ruleDir=ruleDir, method=method: branch(s, rule, methodArgs(method, ruleDir, picked))))
            runJobs(jobs, args.parallel, args.device)


if __name__ == "__main__":
    main()
