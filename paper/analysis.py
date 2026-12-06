"""Numbers and figures for the IEEE report (paper/main.tex).

Every paired comparison gets three things: the percentile bootstrap CI (the test fixed before the
confirmation run), a t-interval, and an exact two-sided sign-flip permutation p-value
(all 2^n sign patterns; n <= 20). Also a sign test on the win count.
Writes paper/stats.txt and paper/figs/*.pdf.
Usage (from the repo root): python paper/analysis.py
"""
import itertools
import os
import sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from report import loadRuns, bootstrapCi, readCsv, column, doneSteps  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(OUT, "figs")
os.makedirs(FIGS, exist_ok=True)
lines = []


def say(text=""):
    print(text)
    lines.append(text)


def bySeed(runs, key="meanScore"):
    return {m: {r["seed"]: r[key] for r in rs} for m, rs in runs.items()}


def exactPerm(d):
    n = len(d)
    if n <= 20:
        signs = np.array(list(itertools.product([1.0, -1.0], repeat=n)), dtype=np.float32)
        means = np.abs(signs @ d.astype(np.float32)) / n
    else:
        means = np.abs((np.random.RandomState(0).choice([1.0, -1.0], (500000, n)) * d).mean(1))
    return float((means >= abs(d.mean()) - 1e-6).mean())


def paired(by, a, b, seeds, label):
    ids = [f"seed{s}" for s in seeds if f"seed{s}" in by.get(a, {}) and f"seed{s}" in by.get(b, {})]
    d = np.array([by[a][s] - by[b][s] for s in ids])
    n = len(d)
    lo, hi = bootstrapCi(d, np.random.RandomState(0))
    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    pT = stats.ttest_1samp(d, 0).pvalue
    wins = int((d > 0).sum())
    pSign = stats.binomtest(wins, n).pvalue
    say(f"{label:44s} n={n:2d} mean {d.mean():+.2f} | boot [{lo:+.2f}, {hi:+.2f}] | t [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}] "
        f"p_t={pT:.3f} | perm p={exactPerm(d):.3f} | wins {wins}/{n} sign p={pSign:.2f}")
    return d


def summary(runs, methods, seeds, label):
    say(f"\n{label}")
    for m in methods:
        rs = [r for r in runs[m] if int(r["seed"][4:]) in seeds]
        steps = np.array([r["stepsToHalf"] for r in rs])
        med = np.median(steps)
        say(f"  {m:10s} n={len(rs):2d} recovered {sum(r['recovered'] for r in rs):2d}/{len(rs)} | before {np.mean([r['before'] for r in rs]):.2f} | "
            f"mean after {np.mean([r['meanScore'] for r in rs]):.2f} +- {np.std([r['meanScore'] for r in rs], ddof=1):.2f} | "
            f"final {np.mean([r['finalScore'] for r in rs]):.2f} | median steps to 50% {'>12000' if np.isinf(med) else int(med)} | "
            f"mean length {np.mean([r['meanLength'] for r in rs]):.1f} | minutes {np.mean([r['minutes'] for r in rs]):.1f}")


S09, S1019, S019, S04, S59 = range(10), range(10, 20), range(20), range(5), range(5, 10)

# ---------- v1 (runs/, entropy 3e-4) ----------
v1 = loadRuns("runs", "reversed", "runs")
summary(v1, ["fixed5", "fixed10", "fixed15", "adaptive", "random", "yoked"], S09, "v1 reversed, seeds 0-9 (entropy 3e-4)")
b1 = bySeed(v1)
for m in ["fixed5", "fixed10", "fixed15", "random", "yoked"]:
    paired(b1, m, "adaptive", S09, f"v1 {m} - adaptive")
say(f"  v1 runs never recovered: {sum(not r['recovered'] for rs in v1.values() for r in rs)}/{sum(len(rs) for rs in v1.values())}")

# ---------- entropy tuning on shifted ----------
te = loadRuns("runs_v2", "tune_entropy", "runs")
say(f"\ntune_entropy methods: {sorted(te)}")
bte = bySeed(te)
names = sorted(te)
for m in names:
    rs = te[m]
    say(f"  {m}: recovered {sum(r['recovered'] for r in rs)}/{len(rs)}, mean after {np.mean([r['meanScore'] for r in rs]):.2f}")

# ---------- v2 reversed ----------
rv = loadRuns("runs_v2", "reversed", "runs")
br = bySeed(rv)
bf = bySeed(rv, "finalScore")
summary(rv, ["fixed15", "gap", "yoked_gap", "entadapt", "entyoked"], S09, "v2 reversed, seeds 0-9")
summary(rv, ["fixed15", "entadapt", "entyoked"], S1019, "v2 reversed, seeds 10-19 (confirmation)")
summary(rv, ["fixed15", "entadapt", "entyoked"], S019, "v2 reversed, seeds 0-19")
say("\nPaired, mean score after the change")
for grp, seeds in [("0-9", S09), ("5-9", S59)]:
    paired(br, "gap", "fixed15", seeds, f"gap - fixed15 [{grp}]")
    paired(br, "gap", "yoked_gap", seeds, f"gap - yoked_gap [{grp}]")
for grp, seeds in [("0-9", S09), ("5-9", S59), ("10-19", S1019), ("0-19", S019)]:
    paired(br, "entadapt", "entyoked", seeds, f"entadapt - entyoked [{grp}]")
    paired(br, "entadapt", "fixed15", seeds, f"entadapt - fixed15 [{grp}]")
    paired(br, "entyoked", "fixed15", seeds, f"entyoked - fixed15 [{grp}]")
say("\nPaired, final score (last 2,000 steps)")
for grp, seeds in [("10-19", S1019), ("0-19", S019)]:
    paired(bf, "entadapt", "entyoked", seeds, f"final entadapt - entyoked [{grp}]")
    paired(bf, "entadapt", "fixed15", seeds, f"final entadapt - fixed15 [{grp}]")

# recovery: McNemar exact on discordant pairs
rec = bySeed(rv, "recovered")
for a, b in [("entadapt", "fixed15"), ("entyoked", "fixed15")]:
    ids = [f"seed{s}" for s in S019]
    onlyA = sum(rec[a][s] and not rec[b][s] for s in ids)
    onlyB = sum(rec[b][s] and not rec[a][s] for s in ids)
    p = stats.binomtest(onlyA, onlyA + onlyB).pvalue if onlyA + onlyB else 1.0
    say(f"recovery {a} vs {b} (0-19): only {a} {onlyA}, only {b} {onlyB}, exact McNemar p={p:.3f}")

# ---------- noisy ----------
nz = loadRuns("runs_v2", "noisy", "runs")
bn = bySeed(nz)
summary(nz, ["fixed15", "gap", "yoked_gap", "entadapt", "entyoked"], S04, "v2 noisy 0.25, seeds 0-4")
for m in ["gap", "yoked_gap", "entadapt", "entyoked"]:
    paired(bn, m, "fixed15", S04, f"noisy {m} - fixed15")

# ---------- entropy timing (entadapt vs entyoked) ----------
say("\nEntropy multiplier and policy entropy by block after the change (mean over seeds 0-19)")
edges = np.arange(0, 12001, 2000)


def blockSeries(method, key):
    out = []
    for r in rv[method]:
        train = readCsv(os.path.join(r["dir"], "train.csv"))
        change = doneSteps(os.path.join("runs", r["seed"], "base"))
        t = column(train, "step") - change
        v = column(train, key)
        out.append([np.nanmean(v[(t > lo) & (t <= hi)]) for lo, hi in zip(edges[:-1], edges[1:])])
    return np.array(out)


multA = blockSeries("entadapt", "entMult")
entA = blockSeries("entadapt", "entropy")
entY = blockSeries("entyoked", "entropy")
entF = blockSeries("fixed15", "entropy")
yokedLevel = np.array([float(readCsv(os.path.join(r["dir"], "train.csv"))[-1]["entMultMean"]) for r in rv["entadapt"]])
say("  entadapt multiplier per block: " + " ".join(f"{x:.2f}" for x in multA.mean(0)))
say(f"  entadapt mean multiplier over the run: {yokedLevel.mean():.2f} (range {yokedLevel.min():.2f}-{yokedLevel.max():.2f}); entyoked holds this constant")
say("  policy entropy per block, entadapt: " + " ".join(f"{x:.3f}" for x in entA.mean(0)))
say("  policy entropy per block, entyoked: " + " ".join(f"{x:.3f}" for x in entY.mean(0)))
say("  policy entropy per block, fixed15:  " + " ".join(f"{x:.3f}" for x in entF.mean(0)))
say(f"  mean policy entropy over the run: entadapt {entA.mean():.3f}, entyoked {entY.mean():.3f}, fixed15 {entF.mean():.3f}")

# gap ratio by block for the gap method, and mean length
gapG = blockSeries("gap", "gapRatio")
say("  gap method: gapRatio per block " + " ".join(f"{x:.2f}" for x in gapG.mean(0)))

with open(os.path.join(OUT, "stats.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

# ---------- figures ----------
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555555", "axes.linewidth": 0.6, "xtick.color": "#333333", "ytick.color": "#333333",
                     "legend.frameon": False, "pdf.fonttype": 42})
GRAY, BLUE, ORANGE, AQUA, YELLOW = "#6b6b6b", "#257de0", "#f47230", "#00b894", "#f2a600"
style = {"fixed15": (GRAY, "--", "s"), "gap": (AQUA, "-", "o"), "yoked_gap": (YELLOW, ":", "^"),
         "entadapt": (BLUE, "-", "o"), "entyoked": (ORANGE, ":", "^")}
centers = (edges[:-1] + edges[1:]) / 2 / 1000


def curve(ax, method, seeds, label):
    rs = [r for r in rv[method] if int(r["seed"][4:]) in seeds]
    sc = np.array([r["score"] for r in rs])
    m, se = sc.mean(0), sc.std(0, ddof=1) / np.sqrt(len(sc))
    c, ls, mk = style[method]
    ax.fill_between(centers, m - se, m + se, color=c, alpha=0.15, lw=0)
    ax.plot(centers, m, color=c, ls=ls, marker=mk, ms=3.5, lw=1.4, label=label)


before09 = np.mean([r["before"] for r in rv["fixed15"] if int(r["seed"][4:]) in S09])
before019 = np.mean([r["before"] for r in rv["fixed15"]])
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
for m, lab in [("fixed15", "fixed15"), ("gap", "gap (adaptive length)"), ("yoked_gap", "yoked_gap")]:
    curve(axes[0], m, S09, lab)
axes[0].axhline(before09, color="#999999", lw=0.6)
axes[0].text(4.2, before09 - 0.3, "score before the change", fontsize=6.5, color="#555555")
axes[0].set_title("(a) Imagination length, seeds 0–9", fontsize=8)
for m, lab in [("fixed15", "fixed15"), ("entadapt", "entadapt"), ("entyoked", "entyoked")]:
    curve(axes[1], m, S019, lab)
axes[1].axhline(before019, color="#999999", lw=0.6)
axes[1].set_title("(b) Exploration, seeds 0–19", fontsize=8)
for ax in axes:
    ax.set_xlabel("Thousands of steps after the change")
    ax.set_xticks(centers)
    ax.set_xticklabels([f"{int(a / 1000)}–{int(b / 1000)}" for a, b in zip(edges[:-1], edges[1:])], fontsize=6.5)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=6.5)
    ax.grid(axis="y", color="#e5e5e5", lw=0.5)
axes[0].set_ylabel("Mean score per game")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "curves.pdf"))

# paired per-seed differences
fig, ax = plt.subplots(figsize=(3.4, 2.3))
rows = [("entadapt", "entyoked", "entadapt − entyoked"), ("entadapt", "fixed15", "entadapt − fixed15"), ("entyoked", "fixed15", "entyoked − fixed15")]
rng = np.random.RandomState(1)
for i, (a, b, lab) in enumerate(rows):
    for seeds, filled in [(S09, False), (S1019, True)]:
        d = np.array([br[a][f"seed{s}"] - br[b][f"seed{s}"] for s in seeds])
        y = i + rng.uniform(-0.12, 0.12, len(d))
        ax.scatter(d, y, s=12, facecolors=BLUE if filled else "white", edgecolors=BLUE, linewidths=0.8, zorder=3,
                   label=("seeds 10–19 (confirmation)" if filled else "seeds 0–9") if i == 0 else None)
    d = np.array([br[a][f"seed{s}"] - br[b][f"seed{s}"] for s in S019])
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    ax.errorbar(d.mean(), i + 0.3, xerr=half, fmt="D", color="#222222", ms=3.5, capsize=2, lw=1, zorder=4,
                label="mean, 95% t-interval (seeds 0–19)" if i == 0 else None)
ax.axvline(0, color="#999999", lw=0.7)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([r[2] for r in rows])
ax.invert_yaxis()
ax.set_xlabel("Difference in mean score after the change")
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.3, -0.3), ncol=1, handletextpad=0.3, columnspacing=0.8)
ax.grid(axis="x", color="#e5e5e5", lw=0.5)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "paired.pdf"), bbox_inches="tight")

# when the exploration happens
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1))
# entyoked logs no multiplier: its constant bonus is 0.003 x the mean multiplier of the same seed's entadapt run
for arr, method, lab in [(multA, "entadapt", "entadapt"), (np.tile(yokedLevel[:, None], (1, len(centers))), "entyoked", "entyoked (constant, same average)")]:
    c, ls, mk = style[method]
    axes[0].plot(centers, arr.mean(0), color=c, ls=ls, marker=mk, ms=3.5, lw=1.4, label=lab)
axes[0].axhline(1, color="#999999", lw=0.6)
axes[0].text(2.6, 1.1, "fixed15 (x1)", fontsize=6.5, color="#555555")
axes[0].set_ylabel("Entropy bonus / 0.003")
axes[0].set_title("(a) Entropy bonus (multiple of 0.003)", fontsize=8)
for arr, method, lab in [(entA, "entadapt", "entadapt"), (entY, "entyoked", "entyoked"), (entF, "fixed15", "fixed15")]:
    c, ls, mk = style[method]
    axes[1].plot(centers, arr.mean(0), color=c, ls=ls, marker=mk, ms=3.5, lw=1.4, label=lab)
axes[1].set_ylabel("Policy entropy (nats)")
axes[1].set_title("(b) Policy entropy", fontsize=8)
for ax in axes:
    ax.set_xlabel("Thousands of steps after the change")
    ax.set_xticks(centers)
    ax.set_xticklabels([f"{int(a / 1000)}–{int(b / 1000)}" for a, b in zip(edges[:-1], edges[1:])], fontsize=6.5)
    ax.legend(fontsize=6.5)
    ax.grid(axis="y", color="#e5e5e5", lw=0.5)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "entropy.pdf"))
print("saved figures to", FIGS)
