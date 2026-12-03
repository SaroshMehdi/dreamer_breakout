import argparse
import csv
import glob
import os
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

methodColors = {"fixed5": "#2a78d6", "fixed10": "#eb6834", "fixed15": "#1baf7a", "adaptive": "#eda100", "disagree": "#7c4dff", "gap": "#c0392b", "openloop": "#00838f", "random": "#e87ba4", "yoked": "#008300", "entadapt": "#8d6e63", "entyoked": "#546e7a"}
spareColors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7c4dff", "#c0392b", "#00838f"]
surface, ink, mutedInk, gridColor = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
signalKeys = ["klRatio", "disRatio", "gapRatio", "openH"]


def readCsv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def column(rows, key):
    return np.array([float(r[key]) if r[key] not in ("", "None") else np.nan for r in rows])


def doneSteps(runDir):
    with open(os.path.join(runDir, "done.txt")) as f:
        return int(f.read().split()[0])


def binMeans(steps, values, edges):
    out = np.full(len(edges) - 1, np.nan)
    for i in range(len(edges) - 1):
        inside = (steps > edges[i]) & (steps <= edges[i + 1])
        if inside.any():
            out[i] = np.nanmean(values[inside])
    return out


def loadRuns(root, rule, baseRoot=None, binSize=2000, baseWindow=5000):
    """One summary per finished run under root/seed*/rule/*, grouped by method (the folder name)."""
    warnings.simplefilter("ignore", RuntimeWarning)
    runs = {}
    for runDir in sorted(glob.glob(os.path.join(root, "seed*", rule, "*"))):
        if not os.path.exists(os.path.join(runDir, "done.txt")):
            continue
        seedName = os.path.basename(os.path.dirname(os.path.dirname(runDir)))
        baseDir = os.path.join(baseRoot or root, seedName, "base")
        base = readCsv(os.path.join(baseDir, "episodes.csv"))
        baseSteps, baseScore = column(base, "step"), column(base, "score")
        changeStep = doneSteps(baseDir)
        before = baseScore[baseSteps > changeStep - baseWindow].mean()
        episodes = readCsv(os.path.join(runDir, "episodes.csv"))
        train = readCsv(os.path.join(runDir, "train.csv"))
        steps = column(episodes, "step") - changeStep
        envSteps = doneSteps(runDir) - changeStep
        edges = np.arange(0, envSteps + 1, binSize)
        if len(edges) < 2:
            print(f"skipping {runDir}: only {envSteps} steps after the change, shorter than one --bin of {binSize}")
            continue
        trainSteps = column(train, "step") - changeStep
        updates = column(train, "updates")
        if "lengthSum" in train[0]:
            lengthSum = np.diff(column(train, "lengthSum"), prepend=0)
            updateSum = np.diff(updates, prepend=updates[0] - (updates[1] - updates[0] if len(updates) > 1 else 1))
            counts = np.array([float(c) for c in train[-1]["lengthCounts"].split()])
        else:
            # older runs only count 5, 10 and 15
            used = np.array([[float(r[c]) for c in ["count5", "count10", "count15"]] for r in train])
            lengthSum, updateSum = np.diff(used @ [5, 10, 15], prepend=0), np.diff(used.sum(1), prepend=0)
            counts = np.zeros(15)
            counts[[4, 9, 14]] = used[-1]
        lengths = np.arange(1, len(counts) + 1)
        score = binMeans(steps, column(episodes, "score"), edges)
        reached = np.where(score >= 0.5 * before)[0]
        run = {
            "seed": seedName, "dir": runDir, "before": before, "score": score, "edges": edges,
            "error": binMeans(steps, column(episodes, "surprise"), edges),
            "length": binMeans(trainSteps, lengthSum / np.maximum(updateSum, 1), edges),
            "meanScore": np.nanmean(score), "finalScore": score[-1],
            # recovered: the last block is back to at least half the score before the change
            "recovered": bool(score[-1] >= 0.5 * before),
            # not reached is censored at the end of the window, not dropped
            "stepsToHalf": edges[reached[0] + 1] if len(reached) else np.inf,
            "meanLength": (counts * lengths).sum() / counts.sum(), "counts": counts,
            "envSteps": envSteps, "minutes": float(train[-1]["seconds"]) / 60,
        }
        for key in signalKeys:
            if key in train[0]:
                run[key] = (trainSteps, column(train, key))
        runs.setdefault(os.path.basename(runDir), []).append(run)
    return runs


def methodOrder(runs):
    return [m for m in methodColors if m in runs] + sorted(m for m in runs if m not in methodColors)


def meanStd(values, digits=2):
    values = np.asarray(values, dtype=float)
    if np.isnan(values).all():
        return "n/a"
    return f"{np.nanmean(values):.{digits}f} ± {np.nanstd(values):.{digits}f}"


def censoredMedian(values, limit):
    median = np.median(values)
    return f"> {limit}" if np.isinf(median) else f"{median:.0f}"


def bootstrapCi(diffs, rng, n=10000):
    means = rng.choice(diffs, size=(n, len(diffs)), replace=True).mean(1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def writeTable(path, header, table):
    widths = [max(len(row[i]) for row in [header] + table) for i in range(len(header))]
    for row in [header] + table:
        print("  ".join(cell.ljust(w) for cell, w in zip(row, widths)))
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header] + table)
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="runs")
    parser.add_argument("--baseRoot", default="")
    parser.add_argument("--rule", default="reversed")
    parser.add_argument("--ref", default="", help="method every other method is paired against (default: adaptive if present)")
    parser.add_argument("--bin", type=int, default=2000)
    parser.add_argument("--baseWindow", type=int, default=5000)
    args = parser.parse_args()
    runs = loadRuns(args.root, args.rule, args.baseRoot or None, args.bin, args.baseWindow)
    if not runs:
        print("no finished runs found under", os.path.join(args.root, "seed*", args.rule))
        return
    order = methodOrder(runs)
    outBase = os.path.join(args.root, f"report_{args.rule}")
    limit = max(r["envSteps"] for m in order for r in runs[m])

    # 1. per-method summary; outcomes split into runs that recover and runs that stay stuck, so both are shown
    header = ["method", "seeds", "recovered", "score before", "mean score after", "mean after (recovered only)", "final score", "median steps to 50%", "mean length", "minutes"]
    table = []
    for m in order:
        rs = runs[m]
        rec = [r for r in rs if r["recovered"]]
        table.append([m, str(len(rs)), f"{len(rec)}/{len(rs)}", meanStd([r["before"] for r in rs]), meanStd([r["meanScore"] for r in rs]),
                      meanStd([r["meanScore"] for r in rec]) if rec else "n/a", meanStd([r["finalScore"] for r in rs]),
                      censoredMedian([r["stepsToHalf"] for r in rs], limit), meanStd([r["meanLength"] for r in rs]), meanStd([r["minutes"] for r in rs])])
    writeTable(outBase + ".csv", header, table)

    # 2. paired comparison: every method starts from the same checkpoint per seed, so compare seed by seed
    ref = args.ref or ("adaptive" if "adaptive" in runs else order[0])
    rng = np.random.RandomState(0)
    refBySeed = {r["seed"]: r for r in runs[ref]}
    header = ["method", f"minus {ref}: mean score after", "95% bootstrap CI", "wins", "seeds"]
    table = []
    for m in order:
        if m == ref:
            continue
        pairs = [(r["meanScore"], refBySeed[r["seed"]]["meanScore"]) for r in runs[m] if r["seed"] in refBySeed]
        if len(pairs) < 2:
            continue
        diffs = np.array([a - b for a, b in pairs])
        lo, hi = bootstrapCi(diffs, rng)
        table.append([m, f"{diffs.mean():+.2f}", f"[{lo:+.2f}, {hi:+.2f}]", f"{int((diffs > 0).sum())}/{len(diffs)}", str(len(diffs))])
    if table:
        print(f"Paired differences against {ref} (positive means the method scored higher than {ref})")
        writeTable(outBase + "_paired.csv", header, table)

    # 3. does each signal tell stuck runs from recovered ones? pooled over all methods
    allRuns = [r for m in order for r in runs[m]]
    header = ["signal", "first 2000 steps, all runs", "last 4000 steps, recovered", "last 4000 steps, stuck", "runs (recovered/stuck)"]
    table = []
    for key in signalKeys:
        have = [r for r in allRuns if key in r]
        if not have:
            continue

        def window(r, lo, hi):
            s, v = r[key]
            inside = (s > lo) & (s <= hi)
            return np.nanmean(v[inside]) if inside.any() else np.nan
        early = [window(r, 0, 2000) for r in have]
        rec = [window(r, r["envSteps"] - 4000, r["envSteps"]) for r in have if r["recovered"]]
        stuck = [window(r, r["envSteps"] - 4000, r["envSteps"]) for r in have if not r["recovered"]]
        table.append([key, meanStd(early), meanStd(rec), meanStd(stuck), f"{len(rec)}/{len(stuck)}"])
    if table:
        print("Signals (ratios are x normal level; openH is the length the open-loop rule would pick)")
        writeTable(outBase + "_signals.csv", header, table)

    panels = [("score", "Game score per episode after the rule change"), ("error", "Prediction error on real gameplay (KL, nats)"), ("length", "Imagination length used")]
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True, facecolor=surface)
    for i, method in enumerate(order):
        color = methodColors.get(method, spareColors[i % len(spareColors)])
        for ax, (key, _) in zip(axes, panels):
            n = min(len(r[key]) for r in runs[method])
            stack = np.array([r[key][:n] for r in runs[method]])
            x = (runs[method][0]["edges"][:n] + runs[method][0]["edges"][1:n + 1]) / 2
            ax.plot(x, np.nanmean(stack, 0), color=color, linewidth=2, label=method)
            if len(stack) > 1:
                ax.fill_between(x, np.nanmin(stack, 0), np.nanmax(stack, 0), color=color, alpha=0.12, linewidth=0)
    before = np.mean([r["before"] for m in order for r in runs[m]])
    axes[0].axhline(before, color=mutedInk, linewidth=1, linestyle=(0, (4, 3)))
    axes[0].annotate("score before the change", (0, before), xycoords=("axes fraction", "data"), xytext=(6, -12), textcoords="offset points", color=mutedInk, fontsize=9)
    for ax, (_, title) in zip(axes, panels):
        ax.set_facecolor(surface)
        ax.set_title(title, loc="left", fontsize=11, color=ink)
        ax.grid(axis="y", color=gridColor, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=mutedInk, labelsize=9, length=0)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(gridColor)
        ax.set_ylim(bottom=0)
    axes[-1].set_xlabel("Environment steps after the rule change (lines are the mean over seeds, bands show min to max)", color=mutedInk, fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, labelcolor=mutedInk, loc="upper center", ncols=min(len(order), 9))
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(outBase + ".png", dpi=150, facecolor=surface)
    print("saved", outBase + ".csv and", outBase + ".png")


if __name__ == "__main__":
    main()
