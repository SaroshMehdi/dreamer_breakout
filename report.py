import argparse
import csv
import glob
import os
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

methodColors = {"fixed5": "#2a78d6", "fixed10": "#eb6834", "fixed15": "#1baf7a", "adaptive": "#eda100", "random": "#e87ba4", "yoked": "#008300"}
spareColors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
surface, ink, mutedInk, gridColor = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def readCsv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def column(rows, key):
    return np.array([float(r[key]) for r in rows])


def doneSteps(runDir):
    with open(os.path.join(runDir, "done.txt")) as f:
        return int(f.read().split()[0])


def binMeans(steps, values, edges):
    out = np.full(len(edges) - 1, np.nan)
    for i in range(len(edges) - 1):
        inside = (steps > edges[i]) & (steps <= edges[i + 1])
        if inside.any():
            out[i] = values[inside].mean()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="runs")
    parser.add_argument("--rule", default="reversed")
    parser.add_argument("--bin", type=int, default=2000)
    parser.add_argument("--baseWindow", type=int, default=5000)
    args = parser.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)
    runs = {}
    for runDir in sorted(glob.glob(os.path.join(args.root, "seed*", args.rule, "*"))):
        if not os.path.exists(os.path.join(runDir, "done.txt")):
            continue
        seedDir = os.path.dirname(os.path.dirname(runDir))
        base = readCsv(os.path.join(seedDir, "base", "episodes.csv"))
        baseSteps, baseScore = column(base, "step"), column(base, "score")
        changeStep = doneSteps(os.path.join(seedDir, "base"))
        before = baseScore[baseSteps > changeStep - args.baseWindow].mean()
        episodes = readCsv(os.path.join(runDir, "episodes.csv"))
        train = readCsv(os.path.join(runDir, "train.csv"))
        steps = column(episodes, "step") - changeStep
        envSteps = doneSteps(runDir) - changeStep
        edges = np.arange(0, envSteps + 1, args.bin)
        # mean imagination length between two log rows, from the running counts of each length
        used = np.array([[float(r[c]) for c in ["count5", "count10", "count15"]] for r in train])
        lengthSum, updateSum = np.diff(used @ [5, 10, 15], prepend=0), np.diff(used.sum(1), prepend=0)
        score = binMeans(steps, column(episodes, "score"), edges)
        counts = np.array([float(train[-1][c]) for c in ["count5", "count10", "count15"]])
        reached = np.where(score >= 0.5 * before)[0]
        runs.setdefault(os.path.basename(runDir), []).append({
            "before": before, "score": score, "edges": edges,
            "error": binMeans(steps, column(episodes, "surprise"), edges),
            "length": binMeans(column(train, "step") - changeStep, lengthSum / updateSum, edges),
            "meanScore": np.nanmean(score), "finalScore": score[-1],
            "stepsToHalf": edges[reached[0] + 1] if len(reached) else np.nan,
            "meanLength": (counts * [5, 10, 15]).sum() / counts.sum(), "updates": counts.sum(),
            "envSteps": envSteps, "minutes": float(train[-1]["seconds"]) / 60,
        })
    if not runs:
        print("no finished runs found under", os.path.join(args.root, "seed*", args.rule))
        return
    order = [m for m in methodColors if m in runs] + sorted(m for m in runs if m not in methodColors)

    def stat(method, key):
        values = np.array([r[key] for r in runs[method]])
        if np.isnan(values).all():
            return "not reached"
        digits = 0 if np.nanmean(values) >= 100 else 2
        text = f"{np.nanmean(values):.{digits}f} ± {np.nanstd(values):.{digits}f}"
        missing = int(np.isnan(values).sum())
        return text + (f" ({missing} not reached)" if missing else "")

    header = ["method", "seeds", "score before", "mean score after", "final score", "steps to 50%", "mean length", "updates", "env steps", "minutes"]
    keys = ["before", "meanScore", "finalScore", "stepsToHalf", "meanLength", "updates", "envSteps", "minutes"]
    table = [[m, str(len(runs[m]))] + [stat(m, k) for k in keys] for m in order]
    widths = [max(len(row[i]) for row in [header] + table) for i in range(len(header))]
    for row in [header] + table:
        print("  ".join(cell.ljust(w) for cell, w in zip(row, widths)))
    outBase = os.path.join(args.root, f"report_{args.rule}")
    with open(outBase + ".csv", "w", newline="") as f:
        csv.writer(f).writerows([header] + table)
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
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, labelcolor=mutedInk, loc="upper center", ncols=6)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(outBase + ".png", dpi=150, facecolor=surface)
    print("saved", outBase + ".csv and", outBase + ".png")


if __name__ == "__main__":
    main()
