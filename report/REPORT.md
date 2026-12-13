# Planning Track Report

**Team 15:** <!-- TODO: names -->

**Result.** Of all the changes we tested, lowering the policy sampler's starting noise from 1.0 to 0.6 raises the goal planner from 1.40 to **2.03 mean boxes** on 300 val scenes × seeds 0, 2, 3, at **0.99×** the baseline's compute. Using a simulator oracle, we found that the world model already ranks the 16 candidates well, but the candidates rarely differ in boxes placed within their 8-second horizon.

## 1. Problem and hypothesis

A 22-joint Sharpa hand on a 3-DoF wrist stage must stack four boxes in a goal zone using only two wrist cameras. The world model (`smwm-c3`), the diffusion policy (`df-smwm-c1-sigma04`) and the subgoal images (`goals.npz`) are frozen, and we change only `GoalPlanningAgent`. The published baseline planner averages 1.41 boxes, and the policy alone 1.27. Grasping almost always works, but stacking often fails. The baseline places at least one box in 85% of episodes and at least two in only 41%.

**Hypothesis.** The baseline planner under-uses the world model in five ways, and fixing them should add boxes while staying within 3× the baseline's compute.

| Weakness of the baseline | Change we tested |
|---|---|
| Scores only the last imagined latent, against one subgoal | Trajectory cost over the next subgoals (H1) |
| The subgoal index never goes back | Windowed subgoal tracking (H2), surprise-triggered recovery (H6) |
| 16 random samples, no refinement | More candidates (H3), CEM in the policy's noise space (H4) |
| Replans from scratch every 0.5 s | Warm start from the previous plan (H5) |
| Ignores its own prediction error | Online latent drift calibration (H7) |

## 2. Method

### 2.1 Evaluation protocol

- **Metric.** An episode's score is the most boxes stacked at any point in it (`max_placed`), and we report the mean over episodes. An episode lasts 1,795 control steps of 0.1 s.
- **Sets.** Official results use 300 val scenes × seeds 0, 2, 3 (900 episodes). All tuning used a dev set of the first 50 of those scenes × the same seeds (150 episodes). The oracle runs use the first 48 val scenes with seed 0.
- **Paired comparisons.** Every Δ pairs episodes by scene and seed. CIs are 95% bootstrap intervals over scenes (4,000 draws, resampling all seeds of a scene together).
- **Compute ratio.** Mean planner time per episode (`agent_s`) divided by the baseline's, on the same GPU type with 16 workers.
- **Commands.** Every number comes from `run.sh OUT_DIR SCENES "SEEDS" CONFIG_JSON...` (Section 7), which runs `evaluate.py` and writes one JSON per config and seed. Each table row names its config, and the first lines of each folder's `run.log` record the exact command, commit, GPU and worker count. Section 7 maps folders to sections.
- **Hardware.** The official run and most dev runs used a RunPod RTX PRO 4500 Blackwell Server Edition. Later add-one-in runs used a second Server Edition machine and an RTX PRO 4500 Blackwell (not Server Edition), and each of those is compared only with a noise-0.6 reference run on the same machine (Section 6.4).

### 2.2 Planner changes

**Baseline planner.** The course's `GoalPlanningAgent` replans every 5 control steps (0.5 s). It tiles the two 128 px wrist-camera images into one frame and encodes it to a 192-D latent `z`. It advances the subgoal index `m` while `‖z − g_m‖² < 0.25 · ‖g_m − g_{m−1}‖²`, and the index never moves back. The subgoals `g_0 … g_{M−1}` are the encoded frames of `goals.npz`, which the course provides. They were rendered every 80 control steps from a run of the course's scripted reference controller on the same scene, which reads privileged simulator state, so every planner here, the baseline included, relies on privileged information through them. It then samples 16 **candidates** from the frozen diffusion policy. Each candidate is 16 blocks of 5 actions × 25 joints, or 80 control steps (8 s). The frozen world model imagines each candidate from the last 3 frame latents, and the planner executes the first block of the candidate whose last imagined latent is closest to `g_m`.

Every change below is a constructor argument of `GoalPlanningAgent`. Its default reproduces the baseline, so each one can be switched on alone through `--configs`. Changes H1–H7 come from our hypothesis (Section 1). The others, including the lower starting noise, were added after the first results. We write `d̃_j(x) = ‖x − g_j‖² / gap_j` for the distance to subgoal `j`, normalized by `gap_j = ‖g_j − g_{j−1}‖²`, and `ẑ_t` for a candidate's imagined latents.

**Which candidates are sampled**

- **Lower starting noise** (`noise=s`). The policy turns Gaussian noise into an action chunk with a 10-step Euler sampler that starts from `N(0, I)`. We start it from `N(0, s² I)` instead, so the candidates stay closer to the policy's typical behavior. `policy.sample` cannot take a given starting noise, so the agent runs the same loop with the frozen network. The final agent uses s = 0.6.
- **More candidates (H3)** (`candidates=N`, `execute=E`). Samples 32 or 64 candidates instead of 16, so the world model has more to choose from. `execute=2` runs two blocks per decision, which halves the number of decisions and offsets the extra cost.
- **Explore when stuck** (`stuck=K`). If `m` has not changed and `d̃_m(z)` has not improved by 0.05 for K decisions, the next 10 decisions add 16 candidates drawn at noise 1.0, and the world model ranks all 32. Progress ends it early. The aim is to search more widely only when the planner stops making progress.

**How candidates are scored**

- **Trajectory cost (H1)** (`cost='traj'`, `lookahead=K`, `beta`, `gamma`, `agg`). The baseline scores only the last imagined latent, which is the least accurate prediction, against a single subgoal. H1 scores every imagined step against subgoals `m … m+K` with `C = Σ_t w_t · min_j [d̃_j(ẑ_t) − β(j − m)]`, where `w_t ∝ γ^(H−1−t)` and β rewards reaching later subgoals. With `agg='min'` it uses the closest approach along the chunk instead of the weighted sum.
- **Latent drift calibration (H7)** (`calib=α`). The world model's predictions drift from the real latents. H7 keeps a running bias `b ← b + α(z − ẑ)`, where `ẑ` is the latent the model predicted for the current frame, and adds `b` to every imagined latent before scoring.
- **Clip** (`clip=True`). The simulator clips raw actions to [−1, 1], but the baseline imagines the unclipped actions. With `clip`, the world model sees the actions that will actually run.
- **Regress penalty** (`regress=l`). Penalizes candidates whose imagined end is at an earlier stage than the current frame, for example a box knocked off the tower. The stage is the nearest anchor among the start frame and the subgoals, and the cost grows by `l · gap_m` per stage lost.
- **Consensus** (`consensus=k`). Among the k lowest-cost candidates, executes the one whose first block is closest to their mean. This guards against a single candidate that the world model happens to overrate.

**How the subgoal index moves**

- **Window tracking (H2)** (`track='window'`, `back`, `fwd`, `hold`). Because the baseline index only moves forward, after a slip or a fallen tower the planner keeps chasing a subgoal that no longer matches the scene. H2 re-estimates the index from the closest subgoal in `[m − back, m + fwd]`, so it can move back, and switches only after `hold` consecutive decisions agree.
- **Surprise recovery (H6)** (`surprise=κ`, `boost`). When the real latent is much further from the predicted one than usual (above κ times the recent median error), H6 treats it as a slip or collapse. It re-indexes at once with twice the backward window, drops the warm-start plan, and uses `boost` times as many candidates for the next 10 decisions.
- **Dwell timeout** (`dwell=T`). If the index has not changed for T blocks, it advances by one, so the planner cannot stall on a subgoal it never quite reaches.

**Refining and reusing plans**

- **CEM (H4)** (`refine='cem'`, `iters`, `elites`, `sigma`). Refines the candidates in the policy's noise space, so every candidate is still a policy output. Each round keeps the `elites` starting noises with the lowest cost, resamples around them as `√(1−σ²)·x + σ·ε`, and runs the policy and the world model again.
- **Warm start (H5)** (`warm=True`). The baseline replans from scratch every 0.5 s, which can make it dither. H5 keeps the unexecuted rest of the previous plan, padded by holding its last block, as an extra candidate.

### 2.3 Simulator oracle

After the add-one-in runs, no change beat noise 0.6, and scores alone could not tell us why. A planner like ours can fall short in three ways. The world model may mispredict where the candidates end, the cost may favor the wrong candidate, or none of the 16 candidates may be any good. To separate these, we built a simulator oracle (`oracle.py`) that replaces one part of the planner at a time with the real simulator.

At a decision, the oracle saves the full MuJoCo state, runs each of the 16 candidates for its 80 steps in the real simulator, encodes the real end frame, and restores the state exactly. This gives every candidate a **real cost** `‖z_end − g_m‖²` and its real progress (boxes placed and tower height), next to the world model's prediction. It has three modes.

- **`log`.** The planner acts as usual, and the oracle records the real outcomes at every 5th decision. This measures how well the world model ranks the candidates.
- **`act-real`.** Executes the candidate with the lowest real cost, which is the baseline's objective with perfect prediction.
- **`act-task`.** Executes the candidate with the most boxes placed, then the highest tower (within 5 mm), then the lowest real cost. This tests an objective that knows about the task.

The oracle reads the simulator's internal state, so we use it only for analysis.

### 2.4 Final agent

The final agent is `GoalPlanningAgent(noise=0.6)` with every other argument at its default. It is the baseline planner with a lower starting noise, at the same compute per decision. Like the baseline, it uses the course's subgoal images, which come from a scripted run with privileged state (Section 2.2). Beyond that it uses no privileged state, scripted controller or extra data: at test time it sees only the camera frames.

**Default config.** In the frozen code, `evaluate.py --kind goal` runs this agent when `--configs` is omitted, so the held-out command needs no extra flag. Passing `--configs '{}'` (or the baseline's settings) still gives the baseline planner, and an explicit `--configs` overrides the default.

## 3. Official results

300 val scenes × seeds 0, 2, 3 (900 episodes per config), RTX PRO 4500 Blackwell Server Edition, 16 workers.

| Config | Mean boxes | Δ vs. baseline [95% CI] | ≥ 1 | ≥ 2 | ≥ 3 | 4 | Compute |
|---|---|---|---|---|---|---|---|
| Policy alone (published) | 1.27 | — | 81.4% | 35.7% | 8.6% | 1.1% | — |
| Baseline planner (published) | 1.41 | — | 85.2% | 41.4% | 11.8% | 2.4% | — |
| Baseline planner (our run) | 1.40 | — | 85.7% | 41.8% | 10.8% | 1.3% | 1.00× (204 s) |
| **Final: `noise=0.6`** | **2.03** | **+0.63 [+0.54, +0.73]** | 88.3% | 67.2% | 36.6% | 10.9% | **0.99×** (202 s) |

Per seed (0, 2, 3): 2.08, 1.95, 2.06 for the final config, 1.37, 1.40, 1.42 for the baseline. On the 250 official scenes not used for tuning, the gain is +0.61 [+0.51, +0.72].

```bash
bash assignment/training/planning/run.sh runs/official 300 "0 2 3" \
  '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' '{"noise":0.6}'
```

## 4. Experiment A: ablating each change

The final agent changes one setting, so ablating it means removing the lower starting noise, which gives back the baseline. The other twelve changes are not part of the final agent, so we ablated them the other way around. We added each one to noise 0.6 and compared it with noise 0.6 alone on the dev set.

### 4.1 Lower starting noise

Removing the lower starting noise costs 0.63 boxes on the official set (2.03 vs. 1.40, Section 3) and 0.64 on the dev set (2.04 vs. 1.40).

**Noise level.** Any starting noise from 0.5 to 0.8 gives most of the gain, while 0.4 gives much less.

![Mean boxes vs. starting noise](report/figures/noise_curve.png)

| Starting noise | 0.4 | 0.5 | **0.6** | 0.7 | 0.8 | 1.0 (baseline) |
|---|---|---|---|---|---|---|
| Mean boxes | 1.67 | 1.95 | **2.04** | 1.95 | 1.95 | 1.40 |
| Δ vs. baseline | +0.27 [+0.08, +0.45] | +0.55 [+0.30, +0.80] | +0.64 [+0.38, +0.88] | +0.55 [+0.31, +0.79] | +0.54 [+0.32, +0.76] | — |

**Ranking vs. sampling.** To separate the two parts of the gain, we compare each noise level with and without world-model ranking on the same 150 dev episodes. Without ranking, the planner executes a single policy sample. At noise 1.0 that is the policy alone, for which we use the course's published per-episode run.

| | One sample, no ranking | World model ranks 16 |
|---|---|---|
| Noise 1.0 | 1.23 | 1.40 |
| Noise 0.6 | 1.74 | 2.04 |

Lowering the noise without ranking adds 0.51 [+0.31, +0.72]. Ranking adds about 0.17 at noise 1.0 and 0.30 [+0.02, +0.57] at noise 0.6, so most of the gain comes from the lower noise, and ranking helps more when the candidates come from it. The noise-1.0 single-sample number comes from a different machine, so it carries extra run-to-run noise (Section 6.4).

### 4.2 The other changes, added to noise 0.6

Each row adds one change to noise 0.6 and runs it on the dev set (150 episodes). Single episodes differ between machines (Section 6.4), so each row is paired with a noise-0.6 reference run on the same machine. A and B are Server Edition machines with references of 2.04 and 1.93, and C is an RTX PRO 4500 Blackwell (not Server Edition) with a reference of 2.11. Δ and compute are relative to that reference, so the compute of a machine-A row differs slightly from the same run in Section 5, which divides by the baseline's time (for example 1.27× here vs. 1.28× there).

| Change | Setting | Config JSON | Machine | Mean | Δ vs. noise 0.6 [95% CI] | Compute |
|---|---|---|---|---|---|---|
| More candidates (H3) | 32 candidates | `{"noise":0.6,"candidates":32}` | A | 1.83 | −0.21 [−0.45, +0.01] | 1.27× |
| | 64 candidates | `{"noise":0.6,"candidates":64}` | A | 2.01 | −0.03 [−0.26, +0.21] | 2.07× |
| Explore when stuck | K = 10 | `{"noise":0.6,"stuck":10}` | B | 1.96 | +0.03 [−0.13, +0.19] | 1.06× |
| | K = 20 | `{"noise":0.6,"stuck":20}` | B | 1.88 | −0.05 [−0.22, +0.12] | 1.05× |
| Trajectory cost (H1) | closest approach (`agg=min`) | `{"noise":0.6,"cost":"traj","agg":"min"}` | C | 2.04 | −0.07 [−0.26, +0.12] | 1.01× |
| Latent drift calibration (H7) | α = 0.1 | `{"noise":0.6,"calib":0.1}` | A | 2.05 | +0.01 [−0.18, +0.21] | 0.99× |
| Clip | on | `{"noise":0.6,"clip":true}` | C | 2.02 | −0.09 [−0.25, +0.08] | 1.01× |
| Regress penalty | l = 1.0 | `{"noise":0.6,"regress":1.0}` | C | 2.00 | −0.11 [−0.22, +0.01] | 1.02× |
| Consensus | k = 4 | `{"noise":0.6,"consensus":4}` | A | 1.86 | −0.18 [−0.43, +0.07] | 1.00× |
| | k = 4 with 32 candidates | `{"noise":0.6,"candidates":32,"consensus":4}` | A | 2.01 | −0.03 [−0.28, +0.21] | 1.27× |
| Window tracking (H2) | back 2, fwd 2, hold 2 | `{"noise":0.6,"track":"window","back":2,"fwd":2,"hold":2}` | C | 1.88 | **−0.23 [−0.39, −0.06]** | 1.01× |
| Dwell timeout | T = 24 | `{"noise":0.6,"dwell":24}` | C | 2.00 | −0.11 [−0.29, +0.08] | 1.00× |
| CEM (H4) | 2 iterations | `{"noise":0.6,"refine":"cem","iters":2,"elites":4,"sigma":0.5}` | A | 2.04 | −0.00 [−0.27, +0.27] | 2.02× |
| | 2 iterations with 32 candidates | `{"noise":0.6,"candidates":32,"refine":"cem","iters":2,"elites":4,"sigma":0.5}` | A | 2.05 | +0.01 [−0.25, +0.26] | 2.60× |
| Warm start (H5) | on | `{"noise":0.6,"warm":true}` | A | 1.61 | **−0.43 [−0.67, −0.20]** | 1.20× |

No change improves on noise 0.6. Only warm start and window tracking differ from it by more than run-to-run noise, and both make it worse. Clip almost never triggers at noise 0.6 (at most 0.03% of action values), so its row is in effect a rerun of the reference and shows how much a plain rerun can move (−0.09).

Two changes were not run at noise 0.6. Surprise recovery (H6) depends on window tracking, which already hurts at noise 0.6, and the weighted-sum form of the trajectory cost (H1) was dropped after it scored below the baseline at noise 1.0. Both were screened at noise 1.0 on seed 0 only, where neither was clearly better than the baseline (Appendix A).

## 5. Experiment B: score vs. compute

This experiment asks whether spending more of the 3× compute budget buys more boxes. Starting from the final agent at noise 0.6, we vary the number of candidates from 1 to 64 and add CEM (H4) with 2 iterations on 16 or 32 candidates. Each config runs on the dev set (150 episodes, `runs/next4`, `next5` and earlier `next*` folders, with configs such as `{"noise":0.6,"candidates":64}`), and compute is the mean planner time per episode divided by the baseline's (Section 2.1). The policy and the world model process all candidates of a decision in one GPU batch, so compute grows more slowly than the candidate count, and 64 candidates cost about twice as much as 16.

![Mean boxes vs. compute](report/figures/compute_curve.png)

| Config (noise 0.6, dev set) | Compute | Mean | Δ vs. baseline [95% CI] | Δ vs. final [95% CI] |
|---|---|---|---|---|
| 1 candidate (no ranking) | 0.30× | 1.74 | +0.34 [+0.12, +0.56] | −0.30 [−0.57, −0.03] |
| 4 candidates | 0.60× | 1.97 | +0.56 [+0.40, +0.72] | −0.07 [−0.32, +0.17] |
| 8 candidates | 0.72× | 1.89 | +0.49 [+0.25, +0.71] | −0.15 [−0.34, +0.05] |
| **16 candidates (final)** | 1.01× | **2.04** | +0.64 [+0.38, +0.88] | — |
| 32 candidates | 1.28× | 1.83 | +0.42 [+0.22, +0.62] | −0.21 [−0.44, +0.01] |
| CEM, 2 iterations, 16 candidates | 2.03× | 2.04 | +0.64 [+0.41, +0.86] | −0.00 [−0.27, +0.27] |
| 64 candidates | 2.09× | 2.01 | +0.60 [+0.36, +0.84] | −0.03 [−0.26, +0.21] |
| CEM, 2 iterations, 32 candidates | 2.62× | 2.05 | +0.64 [+0.43, +0.85] | +0.01 [−0.25, +0.26] |

The score is flat from 4 candidates at 0.60× compute up to CEM with 32 candidates at 2.62×. Every config with at least 4 candidates is within run-to-run noise of the final agent, and only the single unranked sample is clearly worse. Extra compute therefore buys nothing here, while 4 candidates would likely do as well as 16 at well under the baseline's compute. Section 6.2 explains why. The 16 candidates of a decision rarely differ in what they achieve, so more samples or a refined search seldom find a better one.

## 6. Analysis

### 6.1 Failure cases (final agent, 900 official episodes)

- **Most episodes now reach 2 or 3 boxes.** The peak was 0 boxes in 105 episodes, 1 in 190, 2 in 276, 3 in 231 and 4 in 98. The baseline had 129 episodes with 0 boxes and 395 with 1, so lower noise mainly moved episodes from 1 box to 2 or more.
- **Towers fall after their peak.** 37% of the episodes that peaked at 2 boxes, and 43% of those that peaked at 3, end with fewer boxes.
- **Time is rarely the limit.** 79% of the episodes that peaked at 2 boxes got there with at least 800 of the 1,795 steps left. Boxes 1 to 4 were placed at median steps 311, 690, 1,115 and 1,570.
- **The subgoal index lags.** Episodes that stacked all four boxes ended a median 72% of the way through their subgoals.

### 6.2 Is the world model's ranking the bottleneck?

We used the simulator oracle (Section 2.3) to check each part of the planner in turn.

**The world model ranks the 16 candidates well.** In `log` mode (3,245 decisions from 48 scenes, seed 0), its choice is the real best candidate 64% of the time, against 6% by chance, and in the real top 3 85% of the time. The rank correlation between imagined and real costs averages 0.82 (median 0.92). When it misses, the miss is small. The chosen candidate's real cost is on average 0.011 subgoal gaps above the best one's, while the 16 candidates span a median 0.21 gaps.

| Boxes already placed | Decisions | WM choice = real best | In real top 3 | Rank correlation | Spread of the 16 real costs (gaps, median) |
|---|---|---|---|---|---|
| 0 | 956 | 63% | 83% | 0.81 | 0.13 |
| 1 | 1,291 | 67% | 87% | 0.84 | 0.28 |
| 2 | 721 | 63% | 85% | 0.83 | 0.24 |
| 3 | 276 | 51% | 76% | 0.71 | 0.25 |

**Perfect prediction adds nothing.** (The `log` run used a Server Edition machine and the two `act` runs used machine C, so episode-level differences include the cross-machine noise of Section 6.4.) Executing the candidate with the lowest real cost (`act-real`) overrides the world model's choice in 37% of decisions, yet scores about the same.

| Same 48 episodes (dev scenes, seed 0) | Mean | ≥ 1 | ≥ 2 | ≥ 3 | 4 |
|---|---|---|---|---|---|
| Planner (world model chooses, `log` run) | 2.08 | 94% | 60% | 40% | 15% |
| `act-real` (simulator chooses, same objective) | 2.10 | 92% | 69% | 44% | 6% |
| `act-task` (simulator chooses by boxes placed, then tower height) | 2.23 | 92% | 73% | 46% | 12% |

`act-real` scores +0.02 [−0.29, +0.31] over the planner, with 29% of episodes better, 44% equal and 27% worse. Five separate planner runs on these 48 episodes scored 1.98 to 2.23, so the difference is smaller than the planner's own run-to-run spread. With 48 episodes the run only rules out gains above about 0.3 boxes, but the decision-level numbers show why no large gain was available.

**The objective is at most a small limit.** A candidate covers 8 s, while a box takes a median 35 s to place. All 16 candidates end with the same number of boxes in 91.6% of decisions, and one ends with more boxes than the world model's choice in only 2.7%. Choosing by boxes placed (`act-task`) therefore changed `act-real`'s choice in only 3.0% of decisions. It scored 2.23, which is +0.13 [−0.13, +0.40] over `act-real` and +0.15 [−0.19, +0.52] over the planner. That is within noise, so an objective that counts boxes may help a little, but only in the few decisions right before a box lands. The planner could not use such an objective directly anyway, because the world model predicts latents and not boxes.

**Conclusion.** Within one 8-second chunk, the 16 candidates end in similar places and rarely differ in boxes placed, and the world model already picks well among them. More candidates and CEM (Section 5) only add more samples of these similar plans, which is why they do not help. Higher noise makes the plans more varied but worse (noise 1.0 scores 1.40). The remaining lever is the candidates themselves, for example plans judged over a longer horizon than one chunk.

### 6.3 Why the other changes did not help

- **Window tracking and dwell.** Both move the index further through the subgoals without placing more boxes. Window tracking passed 55% of the subgoals against 42% for the reference, and dwell 24 passed 95%. The planner then likely aims at the next box's subgoals before the current box is placed.
- **Explore when stuck.** It fires where it should, on 45% of decisions in episodes that placed no box against 19% in episodes that placed four. The world model picks the extra noise-1.0 candidates in 78% of exploring decisions, against 50% by chance, yet the score does not change (2.06 on seed 0). As Section 6.2 suggests, a stuck episode needs a different kind of plan rather than more samples of the same kind.
- **Warm start.** It lowers the score by 0.43. The oracle shows that the world model ranks accurately, so overrating the old plan is an unlikely cause, and we did not find the real one.
- **Regress penalty.** It changed the chosen candidate in 5% of decisions without a gain.
- **Clip.** The raw action limits sit 3.6 to 11.5 standard deviations from the mean action, so at noise 0.6 clipping changed at most 0.03% of action values and had no effect.
- **Trajectory cost, calibration and consensus.** Their differences are within run-to-run noise.

### 6.4 Run-to-run noise

Single episodes are chaotic. Rerunning noise 0.6 on the same machine moved the mean by −0.09, and only 56% of episodes reached the same peak. Only 30% matched on a second machine of the same GPU type (1.93 vs. 2.04), and 35% on a different GPU type (2.11 vs. 2.04), while the means stayed within noise. We therefore pair every comparison by scene and seed, compare each config with a reference run on the same machine, and treat differences under about 0.15 to 0.2 boxes on 150 episodes as noise.


## 7. Code and reproduction

- **Code.** https://github.com/WuIlxy/World-Model-Gym-Final-Project, branch `main`. The frozen code is commit `d3e1137`. It differs from `33c4f89` only in the `--configs` default of `evaluate.py`, and each run's commit is in its `run.log`. Later commits add only this report and the run files.
- **Final agent.** `GoalPlanningAgent(noise=0.6)`: the default of `evaluate.py --kind goal`, or explicitly `--configs '{"noise":0.6}'`. Every other option is off by default.
- **Data.** Every JSON and run log is under `runs/` on `main`, and each `run.log` records the command, commit, GPU and worker count. The policy-only number in Section 4.1 comes from the course's published per-episode results (`eval/planning-val300/one-sample.sample{0,2,3}.json` in the Hugging Face repo `YongYong/cis6280-stack-world-models-v2`).

| Folder | Used in |
|---|---|
| `official` | Sections 3 and 6.1 |
| `next` … `next5` | Sections 4.1, 4.2 (machine A) and 5 |
| `josh-b1` | Section 4.2 (machine C) |
| `josh-b2`, `josh-b3-counter` | Sections 4.2 (machine B) and 6.3 |
| `oracle-log5`, `oracle-act`, `oracle-v2` | Section 6.2. The `act-task` file in `oracle-act` is a superseded first run with a tie-break bug. |
| `screen`, `screen2` | Appendix A |

Commands, run from the repository root:

```bash
# Setup: environment, frozen checkpoints and the 300-scene subgoals
bash scripts/setup.sh && source .venv/bin/activate
hf download YongYong/cis6280-stack-world-models-v2 jepa/smwm-c3/model.pt policy/df-smwm-c1-sigma04/policy.pt --local-dir checkpoints
hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset --local-dir dataset --include 'goals/scripted-val300-every80/*'

# Official results (Section 3): baseline and final agent on 300 val scenes x seeds 0, 2, 3
bash assignment/training/planning/run.sh runs/official 300 "0 2 3" \
  '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' '{"noise":0.6}'

# Dev runs (Sections 4 and 5): first 50 val scenes x seeds 0, 2, 3, one JSON argument per config
bash assignment/training/planning/run.sh runs/dev 50 "0 2 3" '{"noise":0.6}' '{"noise":0.6,"candidates":32}'

# Simulator oracle (Section 6.2): first 48 val scenes, seed 0
python -m assignment.training.planning.oracle checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt --goals dataset/goals/scripted-val300-every80/goals.npz \
  --config '{"noise":0.6}' --mode log --every 5 --scenes 48 --workers 12 --out-dir runs/oracle-log5
#   then --mode act-real and --mode act-task with --workers 24

# Figures (Sections 4.1 and 5)
python -I report/make_figures.py runs --out report/figures
```

## Appendix A. Screens at noise 1.0 (seed 0, 50 episodes each)

These ran before the noise change, against the baseline (mean of two runs, 1.17). Each row's config JSON is in the file name and in `runs/screen*/run.log`. Seed-0 screens are weak evidence: the same baseline config matched on only 37 of 50 episodes when rerun.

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
