"""Early warning: does an error signal in the first steps after the rule change predict which runs stay stuck?

For every finished run under <root>/seed*/<rule>/*, this averages gapRatio, klRatio and the game score over early windows
after the change, then measures how well each one separates runs that end stuck from runs that recover.
AUC = chance that a stuck run has a higher value than a recovered one: 0.5 is no information, 1 is perfect,
and a value near 0 means the signal works in the opposite direction (lower in stuck runs).
The score in the same window is the reference: a signal only helps as a warning if it adds to what the score shows,
so the AUC is also computed separately within the runs whose early score is below and above the median.
The CIs resample seeds, not runs, because runs from one seed share a checkpoint.

Usage: python early_warning.py --root runs_v2 --baseRoot runs --rule reversed
"""
import argparse
import csv
import os
import numpy as np
from report import loadRuns, readCsv, column, doneSteps


def auc(values, stuck):
    # Mann-Whitney AUC: chance a stuck run's value is higher than a recovered run's (ties count half)
    ok = ~np.isnan(values)
    pos, neg = values[ok & stuck], values[ok & ~stuck]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="runs_v2")
    parser.add_argument("--baseRoot", default="runs")
    parser.add_argument("--rule", default="reversed")
    parser.add_argument("--methods", nargs="*", default=[], help="only these methods (default: all)")
    parser.add_argument("--windows", default="0-2000,2000-4000")
    parser.add_argument("--boot", type=int, default=5000)
    args = parser.parse_args()
    runs = loadRuns(args.root, args.rule, args.baseRoot)
    rows = []
    for method, rs in runs.items():
        if args.methods and method not in args.methods:
            continue
        for r in rs:
            train = readCsv(os.path.join(r["dir"], "train.csv"))
            episodes = readCsv(os.path.join(r["dir"], "episodes.csv"))
            change = doneSteps(os.path.join(args.baseRoot, r["seed"], "base"))
            tSteps = column(train, "step") - change
            eSteps = column(episodes, "step") - change
            row = {"method": method, "seed": r["seed"], "stuck": not r["recovered"]}
            for w in args.windows.split(","):
                lo, hi = map(int, w.split("-"))
                inT = (tSteps > lo) & (tSteps <= hi)
                inE = (eSteps > lo) & (eSteps <= hi)
                row[f"gap {w}"] = np.nanmean(column(train, "gapRatio")[inT])
                row[f"kl {w}"] = np.nanmean(column(train, "klRatio")[inT])
                # lower score means more likely stuck, so it is negated to point the same way as the signals
                row[f"-score {w}"] = -np.nanmean(column(episodes, "score")[inE])
            rows.append(row)
    stuck = np.array([r["stuck"] for r in rows])
    seeds = np.array([r["seed"] for r in rows])
    keys = [k for k in rows[0] if k not in ("method", "seed", "stuck")]
    print(f"{args.rule}: {len(rows)} runs from {len(np.unique(seeds))} seeds, {stuck.sum()} stuck")
    for m in sorted(set(r["method"] for r in rows)):
        sel = [r for r in rows if r["method"] == m]
        print(f"  {m}: {sum(r['stuck'] for r in sel)}/{len(sel)} stuck")
    rng = np.random.RandomState(0)
    uniq = np.unique(seeds)
    bootIdx = [np.concatenate([np.where(seeds == s)[0] for s in rng.choice(uniq, len(uniq))]) for _ in range(args.boot)]

    def withCi(v, mask=None):
        mask = np.ones(len(v), bool) if mask is None else mask
        a = auc(v[mask], stuck[mask])
        lo, hi = np.nanpercentile([auc(v[i][mask[i]], stuck[i][mask[i]]) for i in bootIdx], [2.5, 97.5])
        return f"{a:.2f}", f"[{lo:.2f}, {hi:.2f}]"

    header = ["predictor", "runs", "stuck", "AUC (stuck higher)", "95% CI (seeds resampled)", "mean if stuck", "mean if recovered"]
    out = []
    for k in keys:
        v = np.array([r[k] for r in rows])
        out.append([k, str(len(v)), str(stuck.sum()), *withCi(v), f"{np.nanmean(v[stuck]):.2f}", f"{np.nanmean(v[~stuck]):.2f}"])
    # does the signal add to the score? look within runs with a similar early score
    for w in args.windows.split(","):
        sc = np.array([r[f"-score {w}"] for r in rows])
        low = sc >= np.median(sc)  # sc is the negated score, so this is the low-score half
        for k in [f"gap {w}", f"kl {w}"]:
            v = np.array([r[k] for r in rows])
            for name, mask in [("low-score half", low), ("high-score half", ~low)]:
                out.append([f"{k}, {name}", str(mask.sum()), str((stuck & mask).sum()), *withCi(v, mask), f"{np.nanmean(v[stuck & mask]):.2f}", f"{np.nanmean(v[~stuck & mask]):.2f}"])
    widths = [max(len(x[i]) for x in [header] + out) for i in range(len(header))]
    for x in [header] + out:
        print("  ".join(c.ljust(wd) for c, wd in zip(x, widths)))
    suffix = "_" + "_".join(args.methods) if args.methods else ""
    path = os.path.join(args.root, f"early_warning_{args.rule}{suffix}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header] + out)
    print("saved", path)


if __name__ == "__main__":
    main()
