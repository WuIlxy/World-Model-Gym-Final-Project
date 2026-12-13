# Planning Track: Plan and Results Log

**Status (Dec 11).** The final config, `noise=0.6`, scores **2.03** mean boxes vs. 1.40 for our baseline run on the official 300 × 3 set, at 0.99× compute. Twelve other planner changes did not improve on it. A simulator oracle shows that the world model already ranks the candidates well; the candidates themselves are the limit. The report draft is [REPORT.md](REPORT.md); open items are in [section 6](#6-open-items).

| Section | Contents |
|---|---|
| [1. Task and baseline](#1-task-and-baseline) | What we change and the numbers to beat |
| [2. Plan](#2-plan) | Hypothesis, planner changes H1–H7 and later ideas |
| [3. Protocol](#3-protocol) | Data splits, statistics, compute, hardware, timeline |
| [4. Results](#4-results) | Every run, as tables |
| [5. What we learned](#5-what-we-learned) | Conclusions from section 4 |
| [6. Open items](#6-open-items) | Checklist to Dec 17 |
| [7. Considered, not run](#7-considered-not-run) | Ideas dropped and why |

## 1. Task and baseline

A 22-joint hand stacks 4 boxes using only wrist-camera RGB. The world model (`smwm-c3`), the policy (`df-smwm-c1-sigma04`) and `goals.npz` are frozen. We change only `GoalPlanningAgent`: how candidates are sampled, scored, refined and executed, and how subgoals are tracked.

**Baseline planner.** A control step is 0.1 s and an episode is 1,795 steps. Every 5 steps (one decision, 0.5 s):
1. Encode the frame to `z`.
2. Advance subgoal `m` once `‖z − g_m‖² < 0.25 · ‖g_m − g_{m−1}‖²`. The index never goes back.
3. Sample 16 policy chunks of 16 blocks each (80 steps, 8 s), starting the sampler from `N(0, I)`.
4. Roll each chunk out in the world model; keep the one whose **final** latent is closest to `g_m`.
5. Execute 1 block (5 steps), then replan from scratch.

**Numbers to beat** (300 val scenes × seeds 0, 2, 3): policy alone 1.27, baseline planner **1.41** mean boxes. Grasping works (99%), stacking does not: ≥ 1 box in 85% of episodes, ≥ 2 boxes in 41%.

## 2. Plan

### 2.1 Hypothesis

The baseline under-uses the world model in five ways. Fixing them adds stacked boxes within 3× the baseline's compute.

| # | Weakness | Fix |
|---|---|---|
| W1 | Scores only the last predicted latent (the most drifted one) and only one subgoal | H1 |
| W2 | Subgoal index is monotonic: after a slip or collapse it chases a stale subgoal | H2, H6 |
| W3 | 16 random samples, no refinement | H3, H4 |
| W4 | Fresh resample every 0.5 s, no memory, likely dithering near a placement | H5 |
| W5 | Ignores how wrong the model's predictions currently are | H6, H7 |

### 2.2 Planner changes

Each change is one constructor argument of `GoalPlanningAgent` whose default reproduces the baseline, so every change can be ablated through `--configs`. None uses privileged state or extra data.

Notation: `ẑ_1 … ẑ_H` are the predicted latents of one candidate; `d̃_j(x) = ‖x − g_j‖² / gap_j` with `gap_j = ‖g_j − g_{j−1}‖²`.

| # | Change | Arguments | Definition |
|---|---|---|---|
| H1 | Trajectory cost over upcoming subgoals | `cost='traj'`, `lookahead=K`, `beta`, `gamma`, `agg` | `C = Σ_t γ^(H−t) · min_{j=m..m+K} [d̃_j(ẑ_t) − β(j − m)]`; `agg='min'` takes the closest approach instead of the sum |
| H2 | Recoverable subgoal tracking | `track='window'`, `back`, `fwd`, `hold` | Set `m` to the best `j` in `[m − back, m + fwd]` by `d̃_j(z) − β j`; switch after `hold` consecutive wins |
| H3 | More candidates | `candidates=N`, `execute` | N = 32, 64; `execute=2` halves the replans to stay within the cap |
| H4 | Refinement in the policy's noise space | `refine='cem'`, `iters`, `elites`, `sigma` | Keep the top-k initial noises, resample around them, repeat. Re-implements `policy.sample`'s 10-step Euler loop with the frozen network |
| H5 | Temporal consistency | `warm=True` | Keep the unexecuted tail of the previous best chunk as a candidate, padded by holding its last block |
| H6 | Surprise detection | `surprise=κ`, `boost` | If `‖z − ẑ_prev‖² > κ ×` its running median: widen H2's backward window, drop the warm start, and use `boost` × candidates for a few decisions |
| H7 | Latent drift calibration | `calib=α` | Add an EMA of the residual `z − ẑ_prev` to every predicted latent |

Not implemented: MPPI weighting, gradient-guided refinement, `switch_penalty` (H5) and residual-variance weighting (H7); see [section 7](#7-considered-not-run).

### 2.3 Ideas added after the plan

| Change | Arguments | Definition |
|---|---|---|
| Reduced starting noise | `noise=s` | Start the policy sampler from `N(0, s² I)` instead of `N(0, I)`. **The final config uses s = 0.6** |
| Consensus | `consensus=k` | Among the k lowest-cost candidates, execute the one whose first block is closest to their mean |
| Dwell timeout | `dwell=T` | Advance the subgoal if it has not changed for T blocks |
| Clip | `clip=True` | Imagine candidates with raw actions clipped to [−1, 1], as they are executed |
| Regress penalty | `regress=l` | Add `l · gap_m` per stage that a candidate's imagined end falls behind the current frame's stage (stage = nearest anchor among the init frame and the subgoals) |
| Explore when stuck | `stuck=K` | If the index has not changed and `d̃_m(z)` has not improved by 0.05 for K decisions, the next 10 decisions add 16 candidates drawn at noise 1.0; the world model ranks all 32 |
| Simulator oracle | `oracle.py` (analysis only) | At a decision, run every candidate for its 80 steps in the simulator, encode the real end frame, log the real cost and boxes placed, and rewind. Modes: `log`, `act-real` (execute the lowest real cost), `act-task` (most boxes, then tower height within 5 mm, then real cost). Reads simulator state, so never a submitted config |

## 3. Protocol

- **Splits.** Dev (all tuning): first 50 val scenes × seeds 0, 2, 3 = 150 episodes. Screens: dev scenes × seed 0 = 50 episodes. Official: 300 val scenes × seeds 0, 2, 3 = 900 episodes, only for the final config and the baseline. Oracle: first 48 val scenes × seed 0.
- **Statistics.** Every Δ is paired by scene and seed, with a 95% bootstrap CI over scenes (all seeds of a scene resampled together).
- **Compute.** `ratio = mean agent_s / baseline mean agent_s`, same GPU type, 16 workers. It must stay ≤ 3.
- **Hardware.** RunPod RTX PRO 4500 Blackwell Server Edition. When it was sold out, later runs used the RTX PRO 4500 Blackwell (not Server Edition). Single episodes differ between machines, so each later batch carries its own noise-0.6 reference run (section 4.8).
- **Workflow.** Code changes go through branches. Dev and official evaluations run on RunPod with `run.sh`; JSONs and run logs are committed under `runs/` on `main` (`git add -f`, since `runs/` is git-ignored).
- **Held-out risk.** Performance is scored on 100 unseen scenes, so we prefer few tuned knobs and settings that hold across all three seeds over the single best dev number.

**Points:** 10 + 10 × Δ / 0.3, where Δ is our held-out mean minus the baseline planner's held-out score. A gain of +0.30 boxes earns the full 20.

| Rubric item | What we report |
|---|---|
| Official results | Final config on 300 × {0, 2, 3}, next to 1.27 and 1.41, with the config and compute ratio |
| Experiment A | Noise sweep; ranking vs. sampling; add-one-in on top of noise 0.6 (the final config changes one setting, so its leave-one-out ablation is the baseline) |
| Experiment B | Mean boxes vs. compute ratio for 1–64 candidates and CEM, with the 3× line |
| Analysis | Failure cases; simulator oracle; why each change failed; run-to-run noise |
| Writing | Every number has its command and JSON under `runs/` on `main` |

Command template (one config per JSON argument; `run.sh` logs the command, commit, GPU and workers):

```bash
bash assignment/training/planning/run.sh runs/dev 50 "0 2 3" '{"noise":0.6}' '{"noise":0.6,"stuck":10}'
```

| Dates | Work | Status |
|---|---|---|
| Dec 4–6 | Timing probe; implement H1, H2, H4; seed-0 screens | Done |
| Dec 7–9 | Dev runs; noise sweep; official 300 × 3 run; Experiment B | Done |
| Dec 10–11 | Add-one-in batches, explore when stuck, simulator oracle | Done |
| Dec 12–13 | Report | Draft in [REPORT.md](REPORT.md) |
| **Dec 14** | **Code freeze:** submit the commit hash and the report | |
| Dec 15–17 | Run the frozen code on the 100 held-out scenes × {0, 2, 3}; submit the JSONs | |

## 4. Results

All runs except the official one use the dev set. Δ is the paired difference from the reference named in each table.

### 4.1 Official: 300 val scenes × seeds 0, 2, 3 (900 episodes per config)

Server Edition, 16 workers, commit `5820607`.

| Config | Mean | Δ vs. baseline [95% CI] | ≥ 1 | ≥ 2 | ≥ 3 | 4 | Compute |
|---|---|---|---|---|---|---|---|
| Policy alone (published) | 1.27 | — | 81.4% | 35.7% | 8.6% | 1.1% | — |
| Baseline planner (published) | 1.41 | — | 85.2% | 41.4% | 11.8% | 2.4% | — |
| Baseline planner (our run) | 1.40 | — | 85.7% | 41.8% | 10.8% | 1.3% | 1.00× (204 s) |
| **Final: `noise=0.6`** | **2.03** | **+0.63 [+0.54, +0.73]** | 88.3% | 67.2% | 36.6% | 10.9% | 0.99× (202 s) |

Per seed (0, 2, 3): 2.08, 1.95, 2.06 for the final config and 1.37, 1.40, 1.42 for the baseline. On the 250 scenes not used for tuning: 2.01 vs. 1.40, +0.61 [+0.51, +0.72].

### 4.2 Noise sweep and first add-ons (dev set, 150 episodes each)

Δ vs. the baseline (1.40). The seed-0 baseline was run twice (1.20 and 1.14) and is averaged.

| Config | Mean | Δ vs. baseline [95% CI] | Compute |
|---|---|---|---|
| Baseline | 1.40 | — | 1.00× |
| noise 0.4 | 1.67 | +0.27 [+0.08, +0.45] | 1.01× |
| noise 0.5 | 1.95 | +0.55 [+0.30, +0.80] | 0.98× |
| **noise 0.6** | **2.04** | **+0.64 [+0.37, +0.90]** | 1.01× |
| noise 0.7 | 1.95 | +0.55 [+0.31, +0.79] | 1.01× |
| noise 0.8 | 1.95 | +0.54 [+0.32, +0.76] | 0.99× |
| consensus 4 | 1.73 | +0.33 [+0.11, +0.55] | 1.00× |
| noise 0.8 + consensus 4 | 1.91 | +0.50 [+0.32, +0.69] | 1.00× |
| noise 0.8 + consensus 4 + calib 0.1 | 1.80 | +0.40 [+0.18, +0.61] | 1.00× |
| noise 0.8 + consensus 4 + calib 0.1, 32 candidates | 2.03 | +0.63 [+0.41, +0.84] | 1.28× |

### 4.3 Experiment B: score vs. compute at noise 0.6 (dev set, 150 episodes each)

| Config | Compute | Mean | Δ vs. baseline [95% CI] | Δ vs. final config [95% CI] |
|---|---|---|---|---|
| 1 candidate (no ranking) | 0.30× | 1.74 | +0.34 [+0.12, +0.56] | −0.30 [−0.57, −0.03] |
| 4 candidates | 0.60× | 1.97 | +0.56 [+0.40, +0.72] | −0.07 [−0.32, +0.17] |
| 8 candidates | 0.72× | 1.89 | +0.49 [+0.25, +0.71] | −0.15 [−0.34, +0.05] |
| **16 candidates (final)** | 1.01× | **2.04** | +0.64 [+0.37, +0.89] | — |
| 32 candidates | 1.28× | 1.83 | +0.42 [+0.22, +0.62] | −0.21 [−0.44, +0.01] |
| CEM, 2 iterations, 16 candidates | 2.03× | 2.04 | +0.64 [+0.41, +0.86] | −0.00 [−0.27, +0.27] |
| 64 candidates | 2.09× | 2.01 | +0.60 [+0.36, +0.84] | −0.03 [−0.26, +0.21] |
| CEM, 2 iterations, 32 candidates | 2.62× | 2.05 | +0.64 [+0.43, +0.85] | +0.01 [−0.25, +0.26] |

Figures: `report/figures/noise_curve.png` and `report/figures/compute_curve.png`, made by `report/make_figures.py` from the JSONs.

### 4.4 Add-one-in on top of noise 0.6 (dev set, 150 episodes each)

Each block has its own noise-0.6 reference, and compute is relative to it. A: the original Server Edition runs (Dec 5–9). B: a Server Edition pod rented Dec 10, commit `875492d` = `062cbf0` (same tree). C: an RTX PRO 4500 Blackwell (not Server Edition) pod, 28 vCPUs, code = commit `ee977a3`.

| Block | Config | Mean | Δ vs. noise 0.6 [95% CI] | Compute |
|---|---|---|---|---|
| A | noise 0.6 (reference) | 2.04 | — | 1.00× |
| A | + calib 0.1 | 2.05 | +0.01 [−0.18, +0.21] | 0.99× |
| A | + consensus 4 | 1.86 | −0.18 [−0.43, +0.07] | 1.00× |
| A | + warm start | 1.61 | **−0.43 [−0.67, −0.20]** | 1.20× |
| A | 32 candidates | 1.83 | −0.21 [−0.45, +0.01] | 1.27× |
| A | 32 candidates + consensus 4 | 2.01 | −0.03 [−0.28, +0.21] | 1.27× |
| B | noise 0.6 (reference) | 1.93 | — | 1.00× |
| B | + stuck 10 | 1.96 | +0.03 [−0.13, +0.19] | 1.06× |
| B | + stuck 20 | 1.88 | −0.05 [−0.22, +0.12] | 1.05× |
| C | noise 0.6 (reference) | 2.11 | — | 1.00× |
| C | noise 0.6 again (`clip`, a no-op here) | 2.02 | −0.09 [−0.25, +0.08] | 1.01× |
| C | + regress 1.0 | 2.00 | −0.11 [−0.22, +0.01] | 1.02× |
| C | + window tracking (H2) | 1.88 | **−0.23 [−0.39, −0.06]** | 1.01× |
| C | + dwell 24 | 2.00 | −0.11 [−0.29, +0.08] | 1.00× |
| C | + closest approach (`cost=traj`, `agg=min`) | 2.04 | −0.07 [−0.26, +0.12] | 1.01× |

Block A rows against the baseline instead (1.40): + calib 0.1 +0.65 [+0.41, +0.87]; + consensus 4 +0.46 [+0.21, +0.70]; + warm start +0.21 [+0.03, +0.39]; 32 candidates + consensus 4 +0.60 [+0.41, +0.80].

Per-episode counters:
- `clip` changed at most 0.03% of action values in any episode. The raw limits sit 3.6–11.5 action standard deviations from the mean, so at noise 0.6 the policy almost never reaches them.
- `regress 1.0` changed the chosen candidate in 5% of decisions (up to 132 in one episode).
- Window tracking moved the index through 55% of the subgoals, against 42% for the reference. Dwell 24 pushed it to 95%.
- `stuck 10` explored on 33% of decisions: 45% in episodes that placed no box, 19% in episodes that placed four. In a seed-0 rerun with a counter (`josh-b3-counter`, 2.06 mean), an extra noise-1.0 candidate won 78% of exploring decisions (50% by chance).

### 4.5 Screens at noise 1.0 (seed 0, 50 episodes each)

Δ vs. the baseline (two runs, 1.17).

| Config | Mean | Δ [95% CI] | Compute |
|---|---|---|---|
| H1 trajectory cost | 0.94 | −0.23 [−0.51, +0.06] | 1.02× |
| H1 with `agg=min` | 1.00 | −0.17 [−0.44, +0.11] | 1.00× |
| H1 with `gamma=0.7` | 1.04 | −0.13 [−0.40, +0.14] | 1.00× |
| H2 window tracking | 1.34 | +0.17 [−0.05, +0.39] | 0.99× |
| H3 32 candidates | 1.46 | +0.29 [−0.03, +0.61] | 1.29× |
| H3 32 candidates, execute 2 | 1.08 | −0.09 [−0.38, +0.21] | 0.62× |
| H4 CEM, 2 iterations | 1.32 | +0.15 [−0.17, +0.47] | 2.06× |
| H5 warm start | 1.36 | +0.19 [−0.11, +0.51] | 1.20× |
| H6 surprise (with H2) | 1.28 | +0.11 [−0.12, +0.35] | 1.05× |
| H7 calib 0.1 | 1.46 | +0.29 [+0.05, +0.52] | 0.99× |
| Consensus 8 | 1.58 | +0.41 [+0.07, +0.77] | 1.02× |
| Dwell 48 | 1.14 | −0.03 [−0.22, +0.16] | 1.00× |
| H2 + CEM | 1.42 | +0.25 [−0.05, +0.54] | 2.09× |
| H2 + calib | 1.14 | −0.03 [−0.25, +0.18] | 1.00× |
| Calib, 32 candidates | 1.42 | +0.25 [−0.05, +0.55] | 1.27× |
| H2 + calib + warm | 1.26 | +0.09 [−0.18, +0.38] | 1.21× |
| H2 + calib + warm, 32 candidates | 1.46 | +0.29 [−0.02, +0.61] | 1.48× |

### 4.6 Simulator oracle (48 dev scenes × seed 0, noise 0.6)

**Decision level** (`log` mode: every 5th decision simulated, 3,245 decisions, Server Edition pod B):

| Boxes already placed | Decisions | WM choice = real best | In real top 3 | Rank correlation (imagined vs. real) | Spread of the 16 real costs (gaps, median) |
|---|---|---|---|---|---|
| 0 | 956 | 63% | 83% | 0.81 | 0.13 |
| 1 | 1,291 | 67% | 87% | 0.84 | 0.28 |
| 2 | 721 | 63% | 85% | 0.83 | 0.24 |
| 3 | 276 | 51% | 76% | 0.71 | 0.25 |
| All | 3,245 | 64% (chance 6%) | 85% | 0.82 (median 0.92) | 0.21 |

- When the world model misses the real best, the chosen candidate's real cost is on average 0.011 subgoal gaps higher (90th percentile 0.024).
- All 16 candidates end with the same box count in 91.6% of decisions. A candidate ends with more boxes than the world model's choice in only 2.7%.
- A candidate covers 80 steps (8 s); a box takes a median 352 steps (35 s) to place.

**Episode level** (same 48 episodes; `act` runs on an RTX PRO 4500 Blackwell, not Server Edition, 24 workers):

| Who chooses among the 16 | Mean | Δ vs. planner [95% CI] | ≥ 1 | ≥ 2 | ≥ 3 | 4 |
|---|---|---|---|---|---|---|
| World model (planner; `log` run) | 2.08 | — | 94% | 60% | 40% | 15% |
| Simulator, same objective (`act-real`) | 2.10 | +0.02 [−0.29, +0.31] | 92% | 69% | 44% | 6% |
| Simulator, boxes then height (`act-task`) | 2.23 | +0.15 [−0.19, +0.52] | 92% | 73% | 46% | 12% |

- `act-real` overrode the world model's choice in 37% of decisions; per episode it was better in 29%, equal in 44% and worse in 27%.
- Five planner runs on these 48 episodes scored 1.98–2.23.
- The first `act-task` run (1.88, `runs/oracle-act`) is superseded. Its tie-break compared raw tower heights, and sub-millimetre settling differences decided about half of its picks. Fixed in `33c4f89`.
- The fixed rerun (`runs/oracle-v2`) chose differently from `act-real` in 3.0% of decisions, all because a candidate placed more boxes. vs. `act-real`: +0.13 [−0.13, +0.40], with 4 boxes in 12% of episodes against 6%. Within noise.

### 4.7 Failure cases (final config, 900 official episodes)

- Peaks: 0 boxes in 105 episodes, 1 in 190, 2 in 276, 3 in 231, 4 in 98. Baseline: 129 with 0, 395 with 1.
- Towers fall after their peak: 37% of 2-box and 43% of 3-box episodes end below their peak.
- Time is rarely the limit: 79% of the episodes that peaked at 2 boxes got there with at least 800 steps left. Median steps to place boxes 1–4: 311, 690, 1,115, 1,570.
- The subgoal index lags: episodes that stacked all four ended a median 72% of the way through their subgoals.

### 4.8 Run-to-run noise

The same config, scenes and seeds reached the same peak in:
- 56% of episodes on the same machine (block C reference vs. its `clip` rerun; means 2.11 vs. 2.02);
- 30% on two machines of the same GPU type (block B vs. block A references; 1.93 vs. 2.04);
- 35% on different GPU types (block C vs. block A references; 2.11 vs. 2.04).

Means agree within noise in every case. With 150 episodes, a gap under about 0.15–0.2 boxes is within run-to-run noise, so only same-machine comparisons are reported as Δ.

## 5. What we learned

- **Better candidates helped more than better scoring or tracking.** Lowering the starting noise is the largest gain and costs no extra compute. Noise 0.5–0.8 all score 1.95–2.04, so the exact value matters little.
- **World-model ranking still matters.** At noise 0.6, one unranked sample scores 1.74 and ranking 16 raises it to 2.04. Lower noise and ranking each give about half of the total gain.
- **The world model ranks well; the candidates are the limit.** Its choice is the real best 64% of the time and in the real top 3 85%, and perfect prediction (`act-real`) adds nothing measurable. The 16 candidates end in similar places and rarely differ in boxes placed within their 8 s; choosing by boxes placed (`act-task`) changes 3% of choices and gains +0.13 over `act-real`, within noise.
- **Extra compute does not help.** From 4 to 64 candidates, and with CEM at up to 2.62×, nothing beats 16 candidates. This follows from the previous point: more samples of near-identical plans.
- **Nothing added to noise 0.6 improves it.** Warm start (−0.43) and window tracking (−0.23) are worse; everything else is within run-to-run noise.
- **The subgoal tracker is not the limit.** Advancing the index sooner (window tracking, dwell) moves further through the subgoals without placing more boxes, likely because the planner starts aiming at the next box's subgoals before the current one is placed.
- **Exploring when stuck finds no rescue.** The world model prefers the extra noise-1.0 candidates (78% of exploring decisions), but the score does not change.
- **Seed-0 screens are weak evidence.** The same baseline config matched on only 37 of 50 episodes when rerun, and the closest-approach form of H1, H2 and dwell all failed to help when rerun at noise 0.6 on three seeds.
- **The gain holds on scenes we did not tune on:** +0.61 [+0.51, +0.72] on the other 250 val scenes.

## 6. Open items

| | Item | Who | When |
|---|---|---|---|
| ☐ | Decide whether `noise=0.6` becomes the default in `evaluate.py`. Otherwise every command, including the held-out one, must pass `--configs '{"noise":0.6}'` | Josh, Zheng | Before Dec 14 |
| ☑ | Record the frozen commit hash (`33c4f89`) and the code link in REPORT.md section 7. Update the hash if the code changes before the freeze, e.g. if `noise=0.6` becomes the default | Josh | Done |
| ☐ | Review REPORT.md, add the team number and names, convert to PDF | Josh, Zheng | Dec 13–14 |
| ☐ | Held-out run: baseline and final config on 100 scenes × {0, 2, 3}, Server Edition, 16 workers. The Server Edition sells out often, so decide whose pod runs it and reserve one early | Josh, Zheng | Dec 15–17 |
| ☑ | Push the Dec 10–11 JSONs to `results` (`bd350e7`, `6528321`) | Josh | Done |
| ☑ | Merge `planner-clip-regress` (options off by default, oracle, tests), the report and all of `runs/` into `main` | Josh | Done |
| ☑ | Rerun `act-task` with the fixed tie-break; fill in 4.6 and REPORT.md 6.2 | Josh | Done |

## 7. Considered, not run

| Idea | Why not |
|---|---|
| Calib sweep (0.05, 0.2) | Calib 0.1 gave no gain on top of noise 0.6 |
| Surprise recovery (H6) at noise 0.6 | Needs window tracking, which is worse at noise 0.6 |
| MPPI, gradient-guided refinement | Not implemented; CEM gave no gain at 2× compute, and the oracle shows selection is not the limit |
| `switch_penalty` (H5), residual-variance weighting (H7) | Not implemented; the simpler versions did not help |
| Scripted pre-grasp reset when stalled | Largest and riskiest change, and a scripted controller that bypasses the world model |
| Per-decision trace for regular runs | Replaced by the oracle's per-decision logs and the per-episode counters |
| Longer-horizon candidates (two chunks per candidate) | Suggested by the oracle, but too large a change before the freeze |
