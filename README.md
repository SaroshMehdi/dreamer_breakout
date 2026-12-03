# Adaptive Imagination in DreamerV3 Game Agents (Group 27)

A small DreamerV3-style agent in PyTorch on MinAtar Breakout. After a controlled rule change, it can imagine a fixed 5, 10 or 15 steps, a random length, or an adaptive length chosen from its own prediction error. The main outcome is how well each method recovers after the rule change.

## Setup

Python 3.12 is the safe choice (AMD's GPU build of PyTorch needs it).

```
pip install -r requirements.txt
```

That gives CPU PyTorch, which is enough: the model is under 1M parameters. To try the RX 9060 XT, install AMD's PyTorch for Windows build instead of the normal `torch` (steps on AMD's page: https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installryz/windows/install-pytorch.html). The code uses the GPU by itself when `torch.cuda.is_available()` is True. Force one with `--device cpu` or `--device cuda`.

## Run the full experiment

Each stage skips runs that are already finished, so you can stop and restart. `--parallel 4` runs four trainings at once on CPU.

1. Baseline under normal rules, one per seed.
```
python experiment.py --stage base --seeds 0 1 2 --parallel 3
```
2. Tune the adaptive thresholds on the tuning rule only.
```
python experiment.py --stage tune --seeds 0 1 2 --parallel 3
python report.py --rule tune_shifted
```
3. Evaluate all methods on the evaluation rules, using the best thresholds from step 2.
```
python experiment.py --stage eval --seeds 0 1 2 --rules reversed noisy --lowRatio 1.25 --highRatio 1.5 --parallel 3
```
4. Tables and plots, one per rule.
```
python report.py --rule reversed
python report.py --rule noisy
```
5. Gameplay demo: real game, what the model expected, and prediction error, with the rule switched halfway.
```
python play.py runs/seed0/base/latest.pt --steps 300 --switchAt 150 --switchTo reversed --out demo.gif
```

Results land in `runs/seed<N>/<rule>/<method>/`, and the report in `runs/report_<rule>.csv` and `.png`.

For a single run by hand, use `train.py` directly, for example:
```
python train.py --resume runs/seed0/base/latest.pt --rule reversed --horizonMode adaptive --replayKeep 1000 --logDir runs/test --totalSteps 37000
```
`plot.py runs/seed0/base runs/test --changeStep 25000` plots individual runs.

## Prediction error signal and length rule

All of this is in `train.py` (`pickHorizon`) and `agent.py` (`act`).

- **Raw error.** At every real game step `t`, before acting, the world model has a guess for the next latent state, `p(z_t | h_t)`. After seeing the frame it has `q(z_t | h_t, x_t)`. The raw error is `s_t = KL[ q(z_t | h_t, x_t) || p(z_t | h_t) ]` in nats, summed over the 16 latents.
- **Smoothed error.** `e_t = 0.99 * e_(t-1) + 0.01 * s_t`, carried across games.
- **Baseline.** `b` is the mean of `s_t` over the last 5,000 real steps under normal rules. It is frozen at the moment of the rule change and never updated after, and `e` starts from `b`.
- **Length rule.** Before each training update: imagine 15 steps if `e_t / b <= lowRatio`, 10 steps if `lowRatio < e_t / b <= highRatio`, and 5 steps if `e_t / b > highRatio`.
- **Thresholds.** Defaults are `lowRatio = 1.25` and `highRatio = 1.5`. They are tuned over the grid (1.1, 1.25), (1.25, 1.5), (1.5, 2.0) on the `shifted` rule only, picking the pair with the highest mean score after the change. `shifted` is never used for evaluation, and `experiment.py` refuses to evaluate on it.

## Experiment protocol

**Rules**

| Rule | What changes | Used for |
|---|---|---|
| `normal` | nothing | baseline training |
| `shifted` | each button does the next button's job (stay moves left, left moves right, right stays) | tuning thresholds only |
| `reversed` | left and right swapped | evaluation |
| `noisy` | each action replaced by a random one with probability 0.25 | evaluation |

**Methods**

| Method | Imagination length |
|---|---|
| `fixed5`, `fixed10`, `fixed15` | always that length |
| `adaptive` | chosen from prediction error by the rule above |
| `random` | 5, 10 or 15 picked uniformly at random for each update |
| `yoked` | random, but with the same share of 5, 10 and 15 that the adaptive run of the same seed and rule used |

**What each comparison tells us**

- adaptive vs `fixed15`: does adapting help at all.
- adaptive vs `fixed5`: is the gain just from shorter imagination.
- adaptive vs `random`: is the gain just from mixing lengths.
- adaptive vs `yoked`: same amount of each length, only the timing differs. A gain here comes from the error signal itself.

**Budgets (the same for every method)**

- All methods for a seed start from the same baseline checkpoint: 25,000 real steps under normal rules.
- After the change: 12,000 real steps, one training update every 2 steps (6,000 updates), batch of 8 sequences of 16 steps.
- Replay keeps only the newest 1,000 steps at the change (`--replayKeep 1000`).
- Computation differs between methods and is reported: mean imagination length (each update imagines length x 128 steps) and wall-clock minutes.
- 3 seeds per method, reported as mean ± standard deviation.

**Outcomes (from `report.py`)**

- Mean score after the change: average of the score over the 12,000 steps in 2,000-step blocks. This is the main recovery number.
- Final score: the last 2,000-step block.
- Steps to 50%: steps until the score is back to half of its value before the change.
- Score before: last 5,000 steps of the baseline.

## Files

| File | What it does |
|---|---|
| `config.py` | All settings. Every one is also a command line flag. |
| `envs.py` | MinAtar Breakout plus the rule changes. |
| `replay.py` | Stores real gameplay and samples short sequences from it. |
| `nets.py` | Building blocks: MLP, the RSSM world model, twohot bins. |
| `agent.py` | World model loss, imagination, actor and critic losses, the optimizer. |
| `train.py` | Main loop: play, store, pick the imagination length, train, log, checkpoint. |
| `experiment.py` | Runs the baseline, tuning and evaluation stages over seeds. |
| `report.py` | Tables and plots across seeds. |
| `plot.py` | Plots for individual runs. |
| `play.py` | Gameplay demo GIF. |

Each run folder has `episodes.csv` (one row per game) and `train.csv` (losses, error, length used, counts of each length, seconds).

## What comes from which paper

**DreamerV3 (Hafner et al.)**, in `nets.py` and `agent.py`:

- World model (Eq. 1): encoder, sequence model `h`, categorical latent `z` with straight-through gradients, and reward, continue and decoder heads.
- World model loss (Eq. 2 and 3): prediction loss, dynamics loss and representation loss with weights 1, 1 and 0.1, free bits of 1 nat, 1% uniform mix on the categoricals.
- Symexp twohot loss for the reward head and critic (Eq. 10 and 11), with their output weights starting at zero.
- Actor and critic trained only on imagined rollouts that start from replayed states, lambda returns (Eq. 5) with discount 0.997 and lambda 0.95.
- Actor loss (Eq. 6) with return normalisation from the 5th to 95th percentile (Eq. 7) and entropy scale 3e-4.
- Critic regularised toward a slow moving copy of itself (decay 0.98).
- RMSNorm + SiLU layers, LaProp optimizer, adaptive gradient clipping at 0.3.

**COPlanner (Wang et al.)**: they measure world model error in DreamerV3 as the KL between the latent the model predicted and the latent it got after seeing the frame (their Section 5.4). Our raw error `s_t` is that quantity on real gameplay. The paper's point that inaccurate rollouts hurt the policy is the reason for shortening imagination when error is high.

**Novelty detection (Zollicoffer et al.)**: their KL bound (Eq. 4) flags a step as novel when that same KL is larger than a bound computed by wiping the model's memory `h`. We log the bound as `bound` and the share of flagged steps per game as `novelFrac`, to check whether prediction error works as a warning signal.

## How this differs from DreamerV3

| | DreamerV3 paper | This project | Why |
|---|---|---|---|
| Model size | 256+ hidden units, 32 latents | 128 hidden units, 16 latents of 16 classes | 10x10 game, short training |
| Encoder and decoder | CNN for images | MLP on the flattened 10x10x4 grid, squared error on cells | the grid is tiny |
| Sequence model | block GRU | plain GRU | simpler |
| Batch | 16 sequences of 64 steps | 8 sequences of 16 steps | CPU speed |
| Learning rate | 4e-5 | 1e-3 | far fewer updates |
| Critic | also trained on replay returns | imagined returns only | simpler |
| Replay | stores latent states, online queue | plain uniform replay, sequences start from an empty state | simpler |
| Replay at a rule change | not covered | keeps the newest 1,000 steps | with all old data the agent did not recover in 12,000 steps |
| Imagination length | fixed 15 | fixed, random or adaptive | our extension |

## First results (seed 0 only, reversed controls, CPU test run in `sample_run/`)

Baseline: score per game rose from about 0.4 (random play) to about 5 in 25,000 steps, in 22 minutes on one slow CPU core. Reversing the controls dropped it to about 0.5. The smoothed prediction error peaked at roughly 1.5 to 2 times its normal level in the first few hundred steps, then fell back near normal within about 2,000 steps as the model retrained on new data. So the adaptive method only shortens imagination for a short window (mean length 13.2).

| Method | Mean score after | Final score | Steps to 50% | Mean length | Minutes |
|---|---|---|---|---|---|
| fixed5 | 1.33 | 2.66 | 10,000 | 5.0 | 6.2 |
| fixed10 | 0.92 | 2.79 | 12,000 | 10.0 | 8.5 |
| fixed15 | 1.14 | 2.73 | 12,000 | 15.0 | 11.0 |
| adaptive | 1.46 | 3.18 | 10,000 | 13.2 | 10.0 |
| random | 1.07 | 2.59 | 12,000 | 9.9 | 8.4 |
| yoked | 1.19 | 2.55 | not reached | 13.2 | 10.1 |

This is one seed with untuned default thresholds, so the gaps between methods are not evidence yet. It shows that every method runs, drops and starts to recover inside the 12,000-step budget. The three-seed run is what answers the question.

Replay check (same seed, lengths 5 and 15): with all old replay data kept, neither recovered within 12,000 steps (`sample_run/results_full_replay.png`). That is why the protocol keeps only the newest 1,000 steps.

## Not done yet

- Threshold tuning on `shifted` (the tune stage is written and tested, but only on a tiny run).
- Seeds 1 and 2, and the `noisy` evaluation.
