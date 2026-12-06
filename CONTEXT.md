# Project context

The full record of the project: what we asked, what we built, every decision and why, all results with their caveats, and what is left. The short version is in `README.md`; the write-up is `paper/main.pdf`.

## 1. The project

- **Course:** CS/CE 351/363 Artificial Intelligence, Fall 2026, original AI project, Group 27 (Bilal Ayub, Sarosh Mehdi, Mustafa Farhan). Proposal: `docs/AI_project_proposal_group_27.pdf`. Interim demo notes: `docs/Team Guide ...pdf`.
- **Question (from the proposal):** can a DreamerV3-style agent recover faster after a game-rule change by imagining fewer steps when its predictions are unreliable? Also: is prediction error a useful early-warning signal?
- **Core papers:** DreamerV3 (Hafner et al., Nature 2025; arXiv 2301.04104), COPlanner (Wang et al., ICLR 2024), Novelty Detection with World Models (Zollicoffer et al., ICML 2025). Closest prior work for the second method: Tracking Drift / AES (Wang et al., ICML 2026, arXiv 2601.19624).
- **Grading items to keep in mind:** problem formulation with clear inputs/outputs, a literature review of 3 papers, training/testing/results with metrics and baselines, a presentation, and a research-paper report that is checked for AI-generated content.

## 2. Timeline

| When | What |
|---|---|
| Nov 2026 | v1 built and run: agent, four rules, six imagination-length methods, 10 seeds on `reversed`, 3 on `noisy`. Adaptive length did not beat any baseline. (First git commit.) |
| Early Dec | v1 logs analysed (Section 6). v2 code: new error signals, error-driven exploration (`entadapt`) and its control (`entyoked`), entropy tuning, paired statistics, prefill bug fix on resume. (Second git commit.) |
| 5 Dec | Entropy tuned on `shifted` (0.003 picked). Lean plan run instead of the full ~295-run plan: tune gap and entadapt, evaluate 5 methods on `reversed` (seeds 0-9) and `noisy` (seeds 0-4). |
| 6 Dec | Confirmation run on new seeds 10-19, with the test written down before running. Early-warning analysis. Stricter statistics. IEEE paper written and reviewed. |

## 3. Results in one place

**Main findings (rule `reversed`; mean score per game over the 12,000 steps after the change):**

1. **Hypothesis not supported.** Choosing the imagination length from the reward gap (`gap`) was no better than a fixed 15 steps: -0.45, t-interval [-0.97, +0.07], p = 0.09, 2/10 wins, seeds 0-9. It matched its yoked control (+0.06, p = 0.80). v1's KL-driven length also showed no effect.
2. **Error-driven exploration helped.** `entadapt` (entropy bonus raised when the reward gap is high) beat fixed15 by +0.83 over 20 seeds (t [+0.37, +1.28], p = 0.001, 16/20 wins), recovered on 20/20 seeds against 16/20 (McNemar p = 0.125, not significant alone).
3. **Timing of the boost matters, not only its amount.** Primary test, fixed before running: `entadapt` minus `entyoked` on new seeds 10-19 = +0.51, pre-registered bootstrap CI [+0.16, +0.88] (passed); t [+0.07, +0.95], p = 0.028; exact permutation p = 0.027; but only 7/10 wins (sign test p = 0.34), and a few seeds (15, 10, 17) carry much of the mean. Pooled 0-19: +0.44, p = 0.005.
4. **Amount part is borderline.** `entyoked` minus fixed15 pooled: +0.39, p = 0.049. As point estimates, about half of entadapt's gain is amount and half timing.
5. **Under `noisy`, no method differed** (5 seeds; all t-test p > 0.1, permutation p >= 0.25).
6. **Early warning:** the reward gap predicts stuck runs about as well as the score at steps 2,000-4,000 (AUC 0.90 vs 0.87); the latent KL works backwards (lower in stuck runs).

**`reversed`, per method**

| Seeds | Method | Recovered | Mean after | Final | Median steps to 50% | Mean length |
|---|---|---|---|---|---|---|
| 0-9 | fixed15 | 7/10 | 2.30 ± 1.57 | 3.66 | 9,000 | 15.0 |
| 0-9 | gap | 5/10 | 1.86 ± 1.37 | 2.89 | > 12,000 | 12.1 |
| 0-9 | yoked_gap | 6/10 | 1.80 ± 1.23 | 3.08 | 11,000 | 12.1 |
| 0-9 | entadapt | 10/10 | 3.18 ± 0.62 | 4.89 | 6,000 | 15.0 |
| 0-9 | entyoked | 10/10 | 2.81 ± 0.90 | 4.41 | 7,000 | 15.0 |
| 10-19 | fixed15 | 9/10 | 2.17 ± 0.92 | 3.73 | 7,000 | 15.0 |
| 10-19 | entadapt | 10/10 | 2.95 ± 0.56 | 4.64 | 6,000 | 15.0 |
| 10-19 | entyoked | 10/10 | 2.44 ± 0.46 | 4.19 | 8,000 | 15.0 |

Score before the change: 5.13 (seeds 0-9), 4.41 (seeds 10-19). Right after the change every method drops to 0.62-0.71 in the first 2,000 steps.

**Paired differences, mean score after (t-interval, p, wins)**

| Comparison | Seeds 0-9 | Seeds 10-19 | Seeds 0-19 |
|---|---|---|---|
| gap - fixed15 | -0.45 [-0.97, +0.07], 0.085, 2/10 | | |
| gap - yoked_gap | +0.06 [-0.45, +0.57], 0.80, 5/10 | | |
| entadapt - entyoked | +0.37 [-0.09, +0.82], 0.10, 7/10 | **+0.51 [+0.07, +0.95], 0.028, 7/10** | +0.44 [+0.15, +0.73], 0.005, 14/20 |
| entadapt - fixed15 | +0.87 [+0.03, +1.71], 0.044, 8/10 | +0.78 [+0.22, +1.34], 0.011, 8/10 | +0.83 [+0.37, +1.28], 0.001, 16/20 |
| entyoked - fixed15 | +0.51 [-0.20, +1.21], 0.14, 6/10 | +0.27 [-0.20, +0.74], 0.23, 7/10 | +0.39 [+0.00, +0.77], 0.049, 13/20 |

Seeds 5-9 only (never used for tuning): entadapt - fixed15 +0.99 (p = 0.18), entadapt - entyoked +0.37 (p = 0.26), gap - fixed15 -0.32 (p = 0.45). Final score (last block), entadapt - entyoked: +0.45 (p = 0.20) on 10-19, +0.47 (p = 0.031) pooled.

**How the exploration differs over time (seeds 0-19, per 2,000-step block)**

| | 0-2k | 2-4k | 4-6k | 6-8k | 8-10k | 10-12k |
|---|---|---|---|---|---|---|
| entadapt bonus multiplier | 3.74 | 3.30 | 1.94 | 1.42 | 1.26 | 1.20 |
| entadapt policy entropy (nats) | 0.166 | 0.290 | 0.232 | 0.232 | 0.267 | 0.298 |
| entyoked policy entropy | 0.094 | 0.165 | 0.194 | 0.219 | 0.304 | 0.382 |
| fixed15 policy entropy | 0.074 | 0.082 | 0.083 | 0.085 | 0.080 | 0.095 |

entyoked's constant multiplier is 2.14 on average (1.30-3.11 by seed). Whole-window entropy: entadapt 0.25, entyoked 0.23. So entadapt explores more than entyoked for the first 8,000 steps and less at the end.

All of these numbers are regenerated by `python paper/analysis.py` into `paper/stats.txt`.

## 4. Problem and protocol

**Environment.** MinAtar Breakout: input a 10x10x4 binary grid (paddle, ball, trail, bricks); 3 actions (stay, left, right); +1 per brick; game ends when the ball is missed. Output: the policy. Scores are from the games played during training.

**Rules** (`envs.py`)

| Rule | What changes | Used for |
|---|---|---|
| `normal` | nothing | baseline training |
| `shifted` | each button does the next one's job (stay moves left, left moves right, right stays) | tuning only; `experiment.py` refuses to evaluate on it |
| `reversed` | left and right swapped | main evaluation |
| `noisy` | each action replaced by a random one with probability 0.25 | secondary evaluation |

**Budgets (same for every method).**
- Every method for a seed starts from the same baseline checkpoint: 25,000 real steps under normal rules, entropy 3e-4, fixed 15.
- After the change: 12,000 real steps, one update every 2 steps (6,000 updates), batch 8 sequences x 16 steps; each update imagines length x 128 start states.
- Replay keeps only the newest 1,000 steps at the change (`--replayKeep 1000`). With all old data the agent did not recover in 12,000 steps (`docs/full_replay_test.png`).
- Entropy bonus after the change: 0.003 for all methods, except `entadapt`/`entyoked`, which change it by design.

**Outcomes** (`report.py`)
- Mean score after the change: average over the six 2,000-step blocks (main measure).
- Final score: last block.
- Recovered: last block at least half the score before the change (last 5,000 baseline steps). Reported as k/n.
- Steps to 50%: median; never reaching it counts as "later than the window", not dropped.
- Paired differences per seed (all methods share the checkpoint per seed).

## 5. Agent and methods

**Agent** (written by us in PyTorch, DreamerV3 code used only as reference):
- World model (`nets.py`, `agent.py`): encoder, GRU state `h`, categorical latent `z` with straight-through gradients, reward / continue / decoder heads. Loss: prediction, dynamics, representation with weights 1, 1, 0.1; free bits 1 nat; 1% uniform mix.
- Symexp two-hot loss for reward head and critic, output weights start at zero.
- Actor and critic trained only on imagined rollouts from replayed states; lambda returns (discount 0.997, lambda 0.95).
- Actor loss (DreamerV3 Eq. 6): `-(sg(A) log pi + eta H[pi])`, advantage normalised by max(1, S), S = 95th-5th percentile of returns. Critic regularised toward a slow copy (decay 0.98). RMSNorm + SiLU, LaProp, adaptive gradient clipping 0.3.

| | DreamerV3 | Ours | Why |
|---|---|---|---|
| Model size | 256+ units, 32 latents x d/16 classes | 128 units, 16 x 16 | 10x10 game, short training |
| Encoder / decoder | CNN | MLP on the flat grid | tiny grid |
| Sequence model | block GRU | GRU | simpler |
| Batch | 16 x 64 | 8 x 16 | speed |
| Learning rate | 4e-5 | 1e-3 | far fewer updates |
| Critic | also replay returns | imagined returns only | simpler |
| Replay at a rule change | not covered | newest 1,000 steps | full replay did not recover |
| Imagination length | 15 | fixed, random or adaptive | our extension |
| Entropy bonus | 3e-4 | 3e-4 before, 3e-3 after | 3e-4 left the policy nearly deterministic |

**Error signals** (`train.py`: `Signals`, `calibrate`; `agent.py`: `probe`). Each is divided by its normal-rules level (1 = as accurate as usual). Levels are measured at the change, before replay is trimmed: KL and real reward on a separate 5,000-step normal-rules game without training; imagined reward from 100 probes on the newest normal-rules replay. (v1 took the KL level from the last 5,000 training steps.)

| Method | Signal | What it measures |
|---|---|---|
| `adaptive` | `klRatio` | latent KL between prior and posterior (the v1 signal; v2 skips the first 3 steps of each game) |
| `disagree` | `disRatio` | spread of extra ensemble prior heads (own optimizer, never change the model) |
| `gap` | `gapRatio` | imagined reward per step (probe every 4th update on recent replay) / real reward per step (EMA) |
| `openloop` | `openH` | blind multi-step error; length = depth before error exceeds `openTau` x normal |

**Methods**

| Method | What it does |
|---|---|
| `fixed5/10/15` | always that length |
| `adaptive`, `disagree`, `gap`, `openloop` | length 15 / 10 / 5 when the ratio is below `lowRatio` / between / above `highRatio` (1.25 / 1.5) |
| `random` | 5, 10 or 15 uniformly per update |
| `yoked` / `yoked_gap` | random, with the same share of each length as the adaptive run of that seed |
| `entadapt` | length 15; entropy bonus x clip(1 + beta (ratio - 1), 1, 10), beta = 10, signal = gap. Linear form and cap are our choices; only beta was tuned |
| `entyoked` | length 15; constant bonus = the average of the matching entadapt run |

**What each comparison tells us:** adaptive vs fixed15 (does adapting help), vs fixed5 (just shorter?), vs random (just mixing?), vs yoked (same amounts, only timing differs); entadapt vs fixed15 (does error-driven exploration help); entadapt vs entyoked (same average exploration, only timing differs). Note: entyoked does not rule out a fixed schedule that starts high and decays without using the error.

## 6. What the v1 data showed (why v2 changed)

From the 10-seed `reversed` runs (60 runs) plus a probe of the seed-0 checkpoint.

1. **Outcomes split in two.** 25 of 60 runs ended below half their earlier score; stuck runs sat near 0.48 per game. Their games lasted ~11 steps instead of ~60, because the old policy moved the paddle the wrong way. Seed 3 was stuck under 5 of 6 methods. Mean ± std hides this split, so reports now show a recovery rate.
2. **The policy was nearly deterministic** (entropy 0.05-0.09 nats of 1.10, ~99% on one button). After the swap it kept pressing the wrong button in the game and in imagination; the critic learned the value of the bad behaviour, so the advantage was near zero and the actor got little signal. Recovery depended on rare tries of the other button.
3. **The KL pointed the wrong way:** lower in stuck runs (0.65-0.81 nats) than in recovered ones (0.83-1.27). By step 2,000 the ratio was often below 1, so adaptive went back to 15 while still failing.
4. **The KL depended on play style:** first step of every game has KL ~4.5 vs ~1.05 elsewhere (empty memory); 9% of data in 11-step games vs 1.4% in 70-step games.
5. **Imagination over-promised in stuck runs:** imagined reward per step 0.057-0.084 vs real 0.043-0.047 (about 1.2-2x); in recovered runs about 1.0. This became the `gap` signal.
6. **The KL cannot tell "still learning" from "unpredictable":** under `noisy` adaptive sat at 5 steps 77-97% of the time.
7. **Threshold tuning was decided by luck** (seed 1 stuck under two of three pairs on `shifted`).
8. **Length mattered little:** fixed5 minus fixed15 was +0.18.

v1 `reversed` table (entropy 3e-4): fixed5 6/10 recovered, 1.74 mean after; fixed10 4/10, 1.43; fixed15 4/10, 1.56; adaptive 7/10, 1.66; random 8/10, 2.07; yoked 6/10, 1.83. Paired against adaptive: -0.23 to +0.41, all p > 0.1. `noisy` (3 seeds): all methods 2.25-2.37.

## 7. v2 tuning (on `shifted`, seeds 0-4)

- **Entropy:** 3e-4 -> 3/5 recovered, 2.56; 1e-3 -> 5/5, 3.13; **3e-3 -> 5/5, 3.31 (picked)**. 3e-3 vs 3e-4: +0.75, 5/5 wins, t-test p = 0.049, exact permutation p = 0.0625 (the minimum with 5 seeds); best of three values, chosen after the fact. Even at 3e-3 the entropy only reached 0.06-0.14 nats; 0.01 was never tried.
- **Signals on the 15 entropy runs (13 recovered, 2 stuck, last 4,000 steps):** klRatio 1.14 vs 1.89, disRatio 1.35 vs 2.06, gapRatio 1.02 vs 1.27 (cleanest), openH noisy and dropped. Tentative (2 stuck runs).
- **gap thresholds:** 1.25/1.5 picked (mean after 3.81 vs 2.94 and 3.26). **entadapt boost:** 10 picked over 3 (3.76 vs 3.35). All 25 tuning runs recovered. Settings in `runs_v2/picked.json`.

## 8. The lean plan and what was left out

The full plan (`run_all.py`) was ~295 runs, ~24 hours. The lean plan (`run_lean.py`) ran 100: the tuning above, then fixed15, gap, yoked_gap, entadapt, entyoked on `reversed` seeds 0-9 and `noisy` seeds 0-4. Left out and why:
- entropy 0.01 (0.001 -> 0.003 added only +0.18);
- KL `adaptive` and `yoked` (v1 already tested KL on `reversed`);
- fixed5, fixed10, random (yoked_gap answers the timing question; v1 has them at the old entropy);
- a second noise level and seeds 5-9 on `noisy` (cut to save ~5 hours);
- `disagree` and `openloop` (disagree overlapped more than gap; openloop too noisy); ensemble heads off (`--ensemble 0`).

Known limitation: tuning used seeds 0-4, which are also evaluation seeds.

## 9. Confirmation run (written before running, 6 Dec 2026)

- Seeds 10-19, never used before. Baselines trained like seeds 0-9 (normal rules, 25,000 steps, entropy 3e-4, fixed 15) with the current code, whose learning step is unchanged from v1 for fixed-length runs.
- Rule `reversed`; methods fixed15, entadapt, entyoked; settings from `picked.json`, no retuning.
- **Primary test:** paired entadapt - entyoked in mean score after, seeds 10-19, 95% bootstrap CI; supported only if the lower end is above zero.
- Secondary: entadapt - fixed15 on the same seeds; both comparisons pooled over 0-19.
- No more seeds afterwards, whatever the result.
- Early warning (no new runs): gapRatio and klRatio averaged over steps 0-2,000 and 2,000-4,000; reference predictor the game score in the same window; AUC for "not recovered" over all `reversed` runs.

This was an internal note in this repo, not an external registration. Command: `python run_confirm.py --device cuda --parallel 5` (~4 hours).

## 10. Statistics: how to read the results

- Each comparison uses per-seed differences: mean, 95% t-interval, paired t-test p; an exact sign-flip permutation test as a check (agrees closely at 10 and 20 seeds; at 5 seeds it cannot go below p = 0.0625).
- The pre-registered criterion was a percentile bootstrap CI, which is too narrow with 5-10 seeds. That is why the t-intervals were added afterwards. For gap - fixed15 the bootstrap CI [-0.88, -0.04] excludes zero, but the t-interval does not: treat it as a trend.
- Only the primary test is confirmatory. Everything else is exploratory and uncorrected for multiple comparisons; entyoked - fixed15 (p = 0.049) and pooled final score (p = 0.031) would not survive a Holm correction.
- Seeds 0-9 share checkpoints with the v1 runs used to design the gap signal and the higher entropy, so they are exploratory; only seeds 10-19 are untouched by design decisions.
- Baselines for seeds 10-19 scored lower before the change (4.41 vs 5.13, p ≈ 0.09); same code and settings, most likely seed variation.

## 11. Early warning (80 `reversed` runs, 13 stuck: 4 fixed15, 5 gap, 4 yoked_gap)

AUC = chance a stuck run has the higher value; CIs resample seeds (`early_warning.py`, `runs_v2/early_warning_reversed.csv`).

| Predictor | Steps 0-2,000 | Steps 2,000-4,000 |
|---|---|---|
| gapRatio | 0.75 [0.59, 0.88] | 0.90 [0.80, 0.97] |
| klRatio | 0.31 [0.16, 0.49] | 0.18 [0.07, 0.34] |
| game score (negated) | 0.73 [0.58, 0.88] | 0.87 [0.76, 0.95] |

- By the planned comparison the gap does not clearly add to the score. A post-hoc split: within the low-score half at 2,000-4,000 (all 13 stuck runs) gap AUC 0.75 [0.56, 0.91]; at 0-2,000, 0.54 [0.32, 0.78].
- The KL is lower in stuck runs. Likely reason: a stuck agent loses the ball within a few steps, which is easy to predict, so the KL tracks novelty rather than failure. This is why a KL-driven length rule returned to long horizons while the agent was still failing.
- Caveats: stuck runs come only from methods without the boost; the gap signal was designed from v1 runs on the same checkpoints.

## 12. Related work and what is new

No paper found does this exact study. Each part has prior work, so the contribution is the recovery question and the controls.

- **Horizon from model error, fixed rules:** Jiang et al. (AAMAS 2015; shorter effective horizon via a smaller discount), STEVE (NeurIPS 2018), DMVE (arXiv 2009.09593, closest to our adaptive length), MACURA, Infoprop, COPlanner, ELVIS, LucidWM.
- **World models after a change:** LoCA (ICML 2022, DreamerV2 adapts poorly), Curious Replay (ICML 2023), Changepoint-Aware World Models (arXiv 2609.18950; DreamerV3 detects a change from prediction error and flushes stale replay), replay retention under dynamics shift (arXiv 2609.18167), Zollicoffer et al. (novelty bound).
- **The actor as bottleneck:** Dream Rehearsal (arXiv 2607.19749), primacy bias (Nikishin et al., ICML 2022).
- **Exploration from an error signal (prior work for entadapt):** AES / Tracking Drift is closest: entropy coefficient set online from a TD-error quantile, model-free agents (SAC, PPO, SQL, MEow) on MuJoCo/Isaac Gym, goal/mass/friction/gravity drift, 5 seeds reported as means, no replay trim. Its ablation: a linear schedule (like entadapt) scored nAUC 0.76, below its square-root schedule (0.84) and a fixed coefficient (0.78). AES has no matched-average-entropy control. Also VDBE (Tokic, KI 2010), Reactive Exploration (Steinparz et al., CoLLAs 2022, arXiv 2207.05742), Plan2Explore and Latent Bayesian Surprise (intrinsic reward, a different mechanism), Tempo Adaptation (NeurIPS 2023), epsilon-WM (adapts the model, not exploration).
- **What entadapt adds:** the signal comes from the world model (imagined vs real reward) in a DreamerV3-style agent, after an abrupt control remap, and entyoked separates timing from amount.

## 13. Open items and possible next steps

- Test a fixed schedule that starts high and decays at the (known) change time, to see whether the error signal itself is needed for the timing gain.
- Try AES's square-root schedule instead of the linear one.
- Rerun fixed5/fixed10 at entropy 3e-3, so the length comparison covers short fixed horizons.
- Another MinAtar game or another kind of change; a second noise level (the proposal promised two).
- Optional: entropy 0.01; replay-trim sensitivity (`--replayKeep 500` / `5000`); continuous lengths (`--horizonMap continuous`).
- Paper: the Acknowledgment is a placeholder; add an AI-use statement if the course requires one. Student IDs are in the title footnote.

## 14. Data, git and compute

- Hardware: one AMD Radeon RX 9060 XT (AMD's PyTorch for Windows). One post-change run takes ~20 minutes (17-24) with 5 in parallel; v2 + confirmation = 145 post-change runs plus 10 new baselines.
- `runs/` holds v1 (seed 0-19 baselines in `runs/seed*/base`; v1 evaluation runs for seeds 0-9). `runs_v2/` holds v2 tuning, evaluation and confirmation runs. Each run folder has `episodes.csv` (one row per game), `train.csv` (losses, entropy, signal ratios, entropy multiplier, lengths used, seconds), `log.txt`, and `done.txt` when finished.
- Git ignores checkpoints (`*.pt`), replay buffers (`*.npz`), GIFs and the per-run folders (about 2.6 GB, local only); only summary reports and `picked.json` are committed. To reproduce elsewhere, the baselines must be retrained or copied.
- Third-party papers in `docs/` are git-ignored (copyrighted); our proposal and Team Guide are committed.
- v1 code is the first git commit.
