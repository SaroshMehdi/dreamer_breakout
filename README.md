# Adaptive Imagination in DreamerV3 Game Agents (Group 27)

A small DreamerV3-style agent in PyTorch on MinAtar Breakout. After a controlled rule change, it can imagine a fixed 5, 10 or 15 steps, a random length, or an adaptive length chosen from its own prediction error. The main outcome is how well each method recovers after the rule change.

## Setup

Python 3.12 is the safe choice (AMD's GPU build of PyTorch needs it).

```
pip install -r requirements.txt
```

That gives CPU PyTorch, which is enough: the model is under 1M parameters. To try the RX 9060 XT, install AMD's PyTorch for Windows build instead of the normal `torch` (steps on AMD's page: https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installryz/windows/install-pytorch.html). The code uses the GPU by itself when `torch.cuda.is_available()` is True. Force one with `--device cpu` or `--device cuda`.

## Run the full experiment (v2)

v2 writes to `runs_v2/` and reuses the v1 baseline checkpoints in `runs/seed*/base` (`--baseRoot runs`), so no baseline has to be retrained. Every stage skips finished runs, so you can stop and restart. The v1 code is kept in `v1_backup/`.

One command runs everything and prints how many runs that is and roughly how long it takes:
```
python run_all.py --root runs_v2 --baseRoot runs --device cuda --parallel 4
```
The cheaper order, by hand:

1. Tune the entropy bonus on `shifted` (fixed15, 5 seeds x 3 values). These runs also log every error signal, so the signal table shows which signals are worth tuning.
```
python experiment.py --stage tune_entropy --root runs_v2 --baseRoot runs --seeds 0 1 2 3 4 --parallel 5 --device cuda
python report.py --root runs_v2 --baseRoot runs --rule tune_entropy
python experiment.py --stage pick_entropy --root runs_v2 --baseRoot runs
```
2. Tune thresholds for the signals that separate stuck from recovered runs (picked settings go to `runs_v2/picked.json`).
```
python experiment.py --stage tune --root runs_v2 --baseRoot runs --seeds 0 1 2 3 4 --tuneMethods gap disagree --parallel 5 --device cuda
python experiment.py --stage pick --root runs_v2 --baseRoot runs --tuneMethods gap disagree
```
3. Evaluate on the evaluation rules, plus a second and third noise level.
```
python experiment.py --stage eval --root runs_v2 --baseRoot runs --seeds 0 1 2 3 4 5 6 7 8 9 --rules reversed noisy --methods fixed5 fixed10 fixed15 adaptive gap disagree random yoked --parallel 5 --device cuda
python experiment.py --stage eval --root runs_v2 --baseRoot runs --seeds 0 1 2 3 4 5 6 7 8 9 --rules noisy --noiseProb 0.5 --methods fixed5 fixed15 adaptive gap disagree random --parallel 5 --device cuda
```
4. Reports: per-method table, paired table and signal table, one set per rule (`noisy0.5` for the extra level).
```
python report.py --root runs_v2 --baseRoot runs --rule reversed
```
5. Gameplay demo: real game, what the model expected, and prediction error, with the rule switched halfway.
```
python play.py runs/seed0/base/latest.pt --steps 300 --switchAt 150 --switchTo reversed --out demo.gif
```

For a single run by hand, use `train.py` directly, for example:
```
python train.py --resume runs/seed0/base/latest.pt --rule reversed --horizonMode gap --ensemble 5 --replayKeep 1000 --logDir runs_v2/test --totalSteps 37000
```

## Error signals and length rules

All of this is in `train.py` (`Signals`, `calibrate`, `pickHorizon`) and `agent.py` (`act`, `probe`, `disagreement`).

**Why v1's signal did not work.** v1 used one signal: the latent KL `s_t = KL[q(z_t | h_t, x_t) || p(z_t | h_t)]`, smoothed and divided by its normal-rules level. The 10-seed `reversed` data showed three problems:
- It measures one step ahead over the whole screen, not whether imagination is wrong about reward. In runs that never recovered, the KL was *lower* (0.65-0.81) than in runs that did (0.83-1.27).
- It depends on how the agent plays. The first step of every game has KL ~4.5 against ~1.05 elsewhere (empty memory). A stuck agent's games last 11 steps instead of ~70, so these steps are ~9% of the data instead of ~1.4%.
- It cannot tell "still learning" from "cannot be predicted", so under `noisy` it never falls back.

**v2 signals.** Each is divided by its own normal-rules level, so 1 means "as accurate as usual". All four are logged in every run, whatever the method, so they can be compared as change detectors.

| Method | Signal | What it measures |
|---|---|---|
| `adaptive` | `klRatio` | the v1 latent KL, now leaving out the first `warmSteps` (3) steps of every game |
| `disagree` | `disRatio` | spread of `--ensemble` extra prior heads around their mean. They read only `h` and have their own optimizer, so they never change the world model. They agree on a broad guess for noise that cannot be predicted, and disagree on what they have not learned yet (COPlanner's idea). |
| `gap` | `gapRatio` | imagined reward per step divided by real reward per step. In v1's stuck runs imagination promised 1.3-2x the reward the agent actually got; in recovered runs the two matched. |
| `openloop` | `openH` | blind multi-step error: follow 5 real frames, then predict 15 steps with the real actions and no frames, and record reward + frame error at each depth. The length is the depth just before the first one whose error is more than `openTau` times its normal level. |

**Normal-rules levels (calibration).** At the rule change, before replay is trimmed, `calibrate` plays 5,000 steps under normal rules on a separate game without training or storing anything (KL, disagreement, real reward), and runs 100 probes on the newest normal-rules replay (imagined reward, open-loop curve). Older checkpoints have no ensemble heads, so they are fitted first on the same replay (2,000 updates of the heads only).

**Length rules.** `--horizonMap discrete` (default) uses 15 / 10 / 5 with `lowRatio` and `highRatio` as before; `continuous` uses any length from `minHorizon` (5) to `maxHorizon` (15), on a straight line between the two thresholds. `random` and `yoked` follow the same set of lengths.

**Error-driven exploration (`entadapt`).** The v1 data pointed at the actor, not the model, as what decides recovery. So `entadapt` uses the same error signals to raise the entropy bonus instead of changing the imagination length. `entSignal` and `entBoost` are tuned on `shifted` (grid: kl or gap, x 3 or 10). This follows Adaptive Entropy Scheduling (Tracking Drift, ICML 2026), so it is a baseline taken from prior work, not our contribution.

**What else changed in v2.**
- `--entropyScale` is tuned on `shifted` (`tune_entropy`). v1's policy had entropy 0.05-0.09 nats out of 1.10, so after a change it almost never tried the other button. 18 of 60 `reversed` runs never recovered at all, and that decided most of the differences between methods.
- A resumed run never goes back to random prefill (v1 would, for any `--replayKeep` under `prefillSteps`).
- Novelty bound: the wiped memory is now the state every game starts from (`rssm.step` of zeros). v1 used a plain zero `h` that the model never sees in training, which is likely why it flagged 35-39% of normal steps.
- `report.py` reports how many runs recovered, the mean among recovered runs, paired per-seed differences with bootstrap 95% intervals (all methods start from the same checkpoint per seed), and a median steps-to-50% where "not reached" counts as "later than the window" instead of being dropped.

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
| `adaptive`, `disagree`, `gap`, `openloop` | chosen from that error signal by the rules above |
| `random` | 5, 10 or 15 picked uniformly at random for each update |
| `yoked` | random, but with the same share of each length that the adaptive run of the same seed and rule used (`yoked_gap` copies the gap run, and so on) |
| `entadapt` | always 15, but the entropy bonus is multiplied by `1 + entBoost x (ratio - 1)` (at most 10x) while the `entSignal` ratio (kl, disagree or gap) is above normal |
| `entyoked` | always 15, with a constant entropy bonus equal to the average that the entadapt run of the same seed and rule used |

**What each comparison tells us**

- adaptive vs `fixed15`: does adapting help at all.
- adaptive vs `fixed5`: is the gain just from shorter imagination.
- adaptive vs `random`: is the gain just from mixing lengths.
- adaptive vs `yoked`: same amount of each length, only the timing differs. A gain here comes from the error signal itself.
- `entadapt` vs `fixed15`: does using the error signal to drive exploration help, instead of the imagination length?
- `entadapt` vs `entyoked`: same average exploration, only the timing differs.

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

## Related work (searched Dec 2026)

No paper found does this exact study: choosing Dreamer's imagination length from prediction error to recover after an abrupt rule change, with yoked controls. Each part has prior work, so the contribution is the recovery question and the controls, not the adaptive-horizon idea itself.

- **Adapting the horizon from model error, under fixed rules.** Jiang et al. (IJCAI 2016) show a shorter horizon can beat the true one when the model is learned (theory for our hypothesis). STEVE (NeurIPS 2018) weights horizons by ensemble uncertainty. DMVE (arXiv 2009.09593) picks the horizon per state from reconstruction error in a Dreamer-style agent, the closest earlier method. Also AdaMVE (1912.11206), Bhatia et al. (2206.02380), M2AC (NeurIPS 2020), MACURA (2405.19014), Infoprop (ICLR 2025; separates noise that cannot be predicted from model error), COPlanner (ICLR 2024), ELVIS (2605.04709; shrinks lambda instead of H), LucidWM (2609.37156).
- **World models after a change.** LoCA (ICML 2022): DreamerV2 adapts poorly to local changes. Curious Replay (ICML 2023). Changepoint-Aware World Models (2609.18950): DreamerV3 detects a change from its own prediction error and flushes stale replay, which is the "use the error to trim replay" idea, already published. Replay retention under dynamics shift (2609.18167): forgetting helps after large permanent shifts. Imagined rollouts are kinematic (2607.05966): the model's error stays flat while reward collapses, like our low KL in stuck runs. Zollicoffer et al. (ICML 2025): novelty bound.
- **The actor is the bottleneck.** Dream Rehearsal (2607.19749): in DreamerV3 the world model keeps old knowledge while the actor loses the behavior. Primacy bias in model-based RL (2310.15017). Tracking Drift / AES (ICML 2026, 2601.19624): raise the entropy bonus when prediction error rises.

## v1 results (in `runs/`)

10 seeds on `reversed`, 3 on `noisy`, thresholds 1.25 / 1.5. Paired against adaptive, no method differs reliably: `random` +0.41 (95% CI -0.03 to +0.84), `yoked` +0.17, `fixed5` +0.08, `fixed15` -0.10. Recovered within 12,000 steps: fixed5 6/10, fixed10 4/10, fixed15 4/10, adaptive 7/10, random 8/10, yoked 6/10. On `noisy` every method scores 2.25-2.37. Full tables: `runs/report_reversed*.csv`; the v1 report files as first written are in `v1_backup/runs/`.

The v1 tuning on `shifted` was also decided by stuck runs: seed 1 never recovered with two of the three threshold pairs.
