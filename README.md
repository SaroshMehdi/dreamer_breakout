# When the Rules Change: Adaptive Imagination in DreamerV3 Game Agents

CS/CE 351/363 Artificial Intelligence, Fall 2026, Group 27 (Bilal Ayub, Sarosh Mehdi, Mustafa Farhan).

A small DreamerV3-style agent, written in PyTorch, plays MinAtar Breakout. After it has learned the game, we change the rules (for example, swap the left and right controls) and measure how well it recovers.

**Question:** does the agent recover faster if it imagines fewer steps ahead while its world model is wrong?

**Answer:** no. Choosing the imagination length from the world model's error was no better than a fixed 15 steps. The failures came with a policy that had almost stopped exploring. Using the same error signal to raise the policy's entropy bonus did help. It also beat a control given the same average bonus as a constant, on ten new seeds with the test fixed in advance.

- Paper (IEEE format): [`paper/main.pdf`](paper/main.pdf)
- Full project context (decisions, all results, caveats, related work, next steps): [`CONTEXT.md`](CONTEXT.md)

## Results at a glance (controls reversed)

| Comparison (mean score per game after the change) | Seeds | Difference | 95% t-interval | p |
|---|---|---|---|---|
| adaptive length (`gap`) - fixed 15 | 0-9 | -0.45 | [-0.97, +0.07] | 0.09 |
| `gap` - its yoked control | 0-9 | +0.06 | [-0.45, +0.57] | 0.80 |
| error-driven exploration (`entadapt`) - fixed 15 | 0-19 | +0.83 | [+0.37, +1.28] | 0.001 |
| `entadapt` - same average bonus held constant (`entyoked`), **primary test** | 10-19 | +0.51 | [+0.07, +0.95] | 0.028 |

`entadapt` recovered on 20/20 seeds against 16/20 for fixed 15. Under random action noise, no method differed. See `CONTEXT.md` for the caveats: only seeds 10-19 are fully independent of design decisions, and only the primary test was fixed in advance.

## Setup

Python 3.12. The model is under 1M parameters, so the CPU works; on an AMD GPU, install AMD's PyTorch for Windows build instead of the regular `torch`.

```
pip install -r requirements.txt
```

## Reproduce

Every stage skips finished runs, so it can be stopped and restarted. Baselines live in `runs/seed*/base`; v2 runs go to `runs_v2/`.

```
python run_lean.py --device cuda --parallel 5      # tune on `shifted`, evaluate on `reversed` and `noisy` (100 runs, ~8 h)
python run_confirm.py --device cuda --parallel 5   # new seeds 10-19: baselines + 30 runs (~4 h)
python report.py --root runs_v2 --baseRoot runs --rule reversed --ref fixed15   # per-rule tables and plots
python early_warning.py --rule reversed           # early-warning AUCs
python paper/analysis.py                          # every number and figure in the paper
```

A single run by hand:

```
python train.py --resume runs/seed0/base/latest.pt --rule reversed --horizonMode gap --replayKeep 1000 --logDir runs_v2/test --totalSteps 37000
```

Gameplay demo GIF: `python play.py runs/seed0/base/latest.pt --steps 300 --switchAt 150 --switchTo reversed --out demo.gif`

## Layout

| Path | What it is |
|---|---|
| `config.py` | All settings; each is also a command-line flag |
| `envs.py` | MinAtar Breakout and the rule changes (`normal`, `shifted`, `reversed`, `noisy`) |
| `nets.py`, `replay.py`, `agent.py` | RSSM world model, replay buffer, world-model / actor / critic losses |
| `train.py` | Main loop: play, store, error signals, imagination length and entropy schedule, logging |
| `experiment.py` | Baseline, tuning and evaluation stages over seeds; writes `runs_v2/picked.json` |
| `run_all.py`, `run_lean.py`, `run_confirm.py` | Full plan (not run), the lean plan, and the confirmation run |
| `report.py` | Per-method tables, paired tables, signal tables and plots |
| `early_warning.py` | Whether early error signals predict which runs stay stuck |
| `plot.py`, `play.py` | Plots for single runs; gameplay demo GIF |
| `paper/` | IEEE paper (`main.tex`, `main.pdf`), `analysis.py`, `stats.txt`, figures |
| `docs/` | Proposal, interim Team Guide, IEEE template, demo GIF, full-replay test plot (third-party papers are git-ignored) |
| `runs/`, `runs_v2/` | v1 and v2 run logs (only summary reports are committed) |
