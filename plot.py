import argparse
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

seriesColors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
surface, ink, mutedInk, gridColor = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def loadRun(runDir):
    with open(os.path.join(runDir, "episodes.csv")) as f:
        rows = list(csv.DictReader(f))
    data = {k: np.array([float(r[k]) for r in rows]) for k in ["step", "score", "surprise", "bound", "novelFrac", "obsError"]}
    rules = [r["rule"] for r in rows]
    changeStep = next((data["step"][i - 1] for i in range(1, len(rules)) if rules[i] != rules[i - 1]), None)
    changeRule = next((rules[i] for i in range(1, len(rules)) if rules[i] != rules[i - 1]), None)
    return data, changeStep, changeRule


def binned(steps, values, binSize):
    # average of all episodes that ended inside each block of env steps
    bins = (steps // binSize).astype(int)
    keys = np.unique(bins)
    return (keys + 0.5) * binSize, np.array([values[bins == k].mean() for k in keys])


def summary(name, data, changeStep, window, before):
    steps, score = data["step"], data["score"]
    if (steps <= changeStep).any():
        before = score[(steps > changeStep - window) & (steps <= changeStep)].mean()
    if before is None or not (steps > changeStep).any():
        return before
    after = score[(steps > changeStep) & (steps <= changeStep + window)].mean()
    x, y = binned(steps[steps > changeStep], score[steps > changeStep], window)
    recovered = x[y >= 0.9 * before]
    recovery = f"{int(recovered[0] - changeStep)} steps" if len(recovered) else "not yet"
    print(f"{name}: score before change {before:.2f} | right after {after:.2f} | drop {before - after:.2f} | back to 90% after {recovery}")
    return before


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", default="results.png")
    parser.add_argument("--bin", type=int, default=2000)
    parser.add_argument("--changeStep", type=int, default=-1)
    parser.add_argument("--changeRule", default="reversed")
    args = parser.parse_args()
    panels = [("score", "Game score per episode"), ("surprise", "Prediction error on real gameplay (KL, nats)"), ("obsError", "Wrongly predicted grid cells per frame")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(9, 8.5), sharex=True, facecolor=surface)
    before = None
    for i, runDir in enumerate(args.runs):
        name = os.path.basename(os.path.normpath(runDir))
        data, changeStep, changeRule = loadRun(runDir)
        if args.changeStep >= 0:
            changeStep, changeRule = args.changeStep, changeRule or args.changeRule
        for ax, (key, _) in zip(axes, panels):
            x, y = binned(data["step"], data[key], args.bin)
            ax.plot(x, y, color=seriesColors[i], linewidth=2, label=name)
        if len(args.runs) == 1:
            x, y = binned(data["step"], data["bound"], args.bin)
            axes[1].plot(x, y, color=seriesColors[1], linewidth=2, label="novelty bound")
            axes[1].lines[0].set_label("prediction error")
        if changeStep is not None:
            for ax in axes:
                ax.axvline(changeStep, color=mutedInk, linewidth=1, linestyle=(0, (4, 3)))
            if i == len(args.runs) - 1:
                axes[0].annotate(f"rule change: {changeRule}", (changeStep, 1), xycoords=("data", "axes fraction"), xytext=(6, -12), textcoords="offset points", color=mutedInk, fontsize=9)
            before = summary(name, data, changeStep, 5 * args.bin, before)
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
        if (len(args.runs) > 1 and ax is axes[0]) or (len(args.runs) == 1 and ax is axes[1]):
            ax.legend(frameon=False, fontsize=9, labelcolor=mutedInk, loc="lower right", bbox_to_anchor=(1, 1), ncols=4)
    axes[-1].set_xlabel("Environment steps", color=mutedInk, fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150, facecolor=surface)
    print("saved", args.out)


if __name__ == "__main__":
    main()
