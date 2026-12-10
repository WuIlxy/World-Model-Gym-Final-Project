# Planning Track Proposal

**Status:** the official 300 × 3 run is done. The final config, `noise=0.6`, scores 2.03 mean boxes vs. 1.40 for our baseline run, at 0.99× compute. Sections 1–6 are the original plan; [section 7](#7-what-we-tried-and-what-is-left) has the results and what is left.

## 1. Problem

A 22-joint hand must stack 4 boxes using only wrist-camera RGB. The world model (`smwm-c3`), the policy (`df-smwm-c1-sigma04`) and `goals.npz` are frozen. We change only `GoalPlanningAgent`: how candidates are sampled, scored, refined and executed, and how subgoals are tracked.

**Baseline.** Every 0.5 s (one decision):
1. Encode the frame to `z`.
2. Advance subgoal `m` once `‖z − g_m‖² < 0.25 · ‖g_m − g_{m−1}‖²`. The index never goes back.
3. Sample 16 policy chunks of 16 blocks each.
4. Roll each chunk out in the world model and keep the one whose **final** latent is closest to `g_m`.
5. Execute 1 block, then replan from scratch.

**Baselines to beat** (300 val scenes × seeds 0, 2, 3): policy only 1.27, baseline planner **1.41** mean boxes.

**What the numbers say.** Grasping works (99%), stacking does not: ≥1 box 85%, ≥2 boxes 41%. Planning adds only +0.14, about the same as the spread between seeds, so every comparison is paired (same scenes, same seeds).

## 2. Hypothesis

The baseline under-uses the world model in five ways. Fixing them adds stacked boxes within 3× the baseline's compute.

| # | Weakness | Fix |
|---|---|---|
| W1 | Scores only the last predicted latent (the most drifted one) and only one subgoal | H1 |
| W2 | Subgoal index is monotonic: after a slip or collapse it chases a stale subgoal | H2, H6 |
| W3 | 16 random samples, no refinement | H3, H4 |
| W4 | Fresh resample every 0.5 s, no memory, likely dithering near a placement | H5 |
| W5 | Ignores how wrong the model's predictions currently are | H6, H7 |

## 3. Method

Each change is one constructor argument of `GoalPlanningAgent`. Its default reproduces the baseline, so every change can be ablated through `--configs`. The planner uses no privileged state and no extra data. The subgoal images come from a scripted run that used privileged state; they are provided by the course and we report them as such.

Notation: `ẑ_1 … ẑ_H` are the predicted latents of one candidate, `d̃_j(x) = ‖x − g_j‖² / gap_j` is the distance to subgoal `j` normalized by its gap, `gap_j = ‖g_j − g_{j−1}‖²`.

**H1. Trajectory cost over upcoming subgoals** (`cost='traj'`, `lookahead=K`, `beta`, `gamma`)
Score every predicted step against the next K subgoals and reward getting further along:

`C = Σ_t γ^(H−t) · min_{j=m..m+K} [ d̃_j(ẑ_t) − β (j − m) ]`

A candidate that reaches `g_m` early and then heads to `g_{m+1}` beats one that only ends near `g_m`.

**H2. Recoverable subgoal tracking** (`track='window'`, `back=B`, `fwd=F`, `hold`)
Set the index to the best `j` in `[m − B, m + F]` by `d̃_j(z) − β j`. Switch only if the new index wins for `hold` consecutive decisions (hysteresis). This allows going back after a collapse and skipping ahead when the robot is faster than the script.

**H3. More candidates** (`candidates=N`)
Try N = 32 and 64. To stay within the compute cap, pair N with `execute=2`, which halves the number of replans.

**H4. Iterative refinement** (`refine='cem'|'mppi'`, `iters`, `elites`, `sigma`)
Refine in the policy's **noise space**, so every candidate stays a policy output.
- **CEM:** sample initial noise, denoise, score, keep the top-k noises, resample around them, and repeat.
- **MPPI:** weight the noises by `exp(−C / λ)` instead of using hard elites.
`policy.sample` cannot take an initial noise, so the agent re-implements its 10-step Euler loop with the frozen network. The weights are unchanged.
- **Gradient-guided (stretch, last priority):** a few gradient steps on the best chunk's actions through the differentiable world-model rollout, clipped to stay near the policy sample. We drop it if it does not beat CEM at equal compute.

**H5. Temporal plan consistency** (`warm=True`, `switch_penalty=λ`)
- Keep the unexecuted tail of the previous best chunk as one candidate. Pad it to H blocks by holding its last block.
- Add `λ · ‖a_overlap − a_prev_overlap‖²` to every candidate's cost, which discourages flipping between plans.

**H6. Online surprise detection** (`surprise=κ`, `boost`)
At each decision, compare the observed `z` with what the previous plan predicted for this step: `e = ‖z − ẑ_prev‖²`. If `e > κ ×` its running median, treat it as a slip or collapse:
- re-run H2 with a wider backward window;
- drop the warm start;
- use `boost` × candidates or iterations for the next few decisions. The extra compute is spent only when needed.

**H7. Online latent drift calibration** (`calib=α`)
Keep an EMA of the residual `b = z − ẑ_prev` and add it to every predicted latent before scoring. Optionally down-weight latent dimensions with a large running residual variance. This corrects a systematic bias of the model in the current scene without touching its weights.

## 4. Evaluation protocol

- **Priority:** H1, H2, H4 (CEM) first. H1 and H2 add almost no compute; H4 is where the 3× budget goes, and it also gives the Experiment B curve. H3 is covered by that curve. H5–H7 only if time allows.
- **Hardware:** RunPod RTX PRO 4500 Blackwell Server Edition with 16 workers for every reported number. Both baselines and all of our configs run on the same machine with the same `--workers`, because `agent_s` depends on contention.
- **Staged runs:**
  1. Timing probe: the baseline planner on 10 scenes × seed 0, to measure the time per episode.
  2. Screen: each hypothesis alone vs. the baseline on 50 scenes × seed 0. Drop clear losers.
  3. Dev: the survivors and their combination on 50 scenes × seeds 0, 2, 3, paired against the baseline planner with a bootstrap 95% CI. Tune only on this set.
- **Confirm:** the full 300 × 3 run only for the best configs.
- **Compute cap:** for every config, report `ratio = mean agent_s / baseline agent_s`; it must be ≤ 3. Configs above the cap do not count.
- **Held-out risk:** Performance is scored on 100 unseen scenes. Prefer few tuned knobs and settings that hold across all three seeds over the single best dev number.

Command template (one config per JSON string):

```bash
python -m assignment.training.planning.evaluate \
  checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt \
  --kind goal --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 50 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
  --configs '{"candidates":16,"execute":1,"tau":0.25}' '{"cost":"traj","lookahead":2}' \
  --out-dir runs/dev
```

## 5. Experiments → rubric

| Rubric item | What we run |
|---|---|
| Official results | Final config on 300 × {0, 2, 3}, next to 1.27 and 1.41, with the config and compute ratio |
| Experiment A | The final config combines the hypotheses that survived the dev runs. Ablate it leave-one-out (turn off each part in turn), and add-one-in from the baseline, paired on the dev set |
| Experiment B | Mean boxes vs. compute ratio: N ∈ {8, 16, 32, 64} × refine iterations ∈ {1, 2, 3}, with the 3× line drawn |
| Analysis | Failure classes from per-episode traces: never placed box 2, placed then toppled, stalled on one subgoal. What H6 caught and missed |
| Writing | Every number has its command and JSON in `runs/` |

The agent logs a per-decision trace (subgoal index, best cost, cost spread, surprise `e`, whether the plan switched) into the eval JSON for the analysis.

## 6. Workflow and timeline

- I write the code. **No local runs.** If a smoke test is needed, I will ask you to start a GPU kernel.
- You run the dev and official evaluations on RunPod with `run.sh`. The JSONs and run logs go to the `results` branch.

| Dates | Work |
|---|---|
| Dec 4–6 | Timing probe. Implement H1, H2, H4 (CEM). Screen each one alone |
| Dec 7–9 | Dev runs of the survivors and their combination. H5–H7 or MPPI only if time allows |
| Dec 10–11 | Combine the winners. 300 × 3 official run. Leave-one-out ablation and compute curve |
| Dec 12–13 | Report |
| **Dec 14** | **Code freeze:** submit the commit hash and the report |
| Dec 15–17 | Run the frozen code on the 100 held-out scenes × {0, 2, 3}. Submit the JSONs |

**Points:** 10 + 10 × Δ / 0.3, where Δ is our held-out mean minus the baseline planner's held-out score. A gain of +0.30 boxes earns the full 20.

## 7. What we tried and what is left

All runs except the official one use the first 50 val scenes (the dev set). Δ is the paired difference from our own baseline on the same scenes and seeds, with a bootstrap 95% CI over scenes. The seed-0 baseline was run twice (1.20 and 1.14) and is averaged here. Compute is mean `agent_s` divided by the baseline's.

### Official result: 300 val scenes × seeds 0, 2, 3 (900 episodes each)

| Config | Mean | Δ [95% CI] | ≥ 2 boxes | ≥ 3 boxes | Compute |
|---|---|---|---|---|---|
| Policy alone (published) | 1.27 | — | — | — | — |
| Baseline planner (published) | 1.41 | — | — | — | — |
| Baseline planner (our run) | 1.40 | — | 42% | 11% | 1.00× |
| **Final: noise 0.6** | **2.03** | **+0.63 [+0.54, +0.73]** | 67% | 37% | 0.99× |

Means for seeds 0, 2 and 3 are 2.08, 1.95 and 2.06 for the final config, and 1.37, 1.40 and 1.42 for the baseline. On the 250 scenes not used for tuning, the final config scores 2.01 vs. 1.40: +0.61 [+0.51, +0.72].

### Ideas added after the original plan

- **Reduced starting noise** (`noise=s`): start the policy sampler from `N(0, s² I)` instead of `N(0, I)`, so candidates stay closer to the policy's typical behavior.
- **Consensus** (`consensus=k`): among the k lowest-cost candidates, execute the one whose first block is closest to their mean.
- **Dwell timeout** (`dwell=T`): advance the subgoal if it has not changed for T blocks.

### Dev runs: seeds 0, 2, 3 (150 episodes each)

| Config | Mean | Δ [95% CI] | Compute |
|---|---|---|---|
| Baseline | 1.40 | — | 1.00× |
| noise 0.4 | 1.67 | +0.27 [+0.08, +0.45] | 1.01× |
| noise 0.5 | 1.95 | +0.55 [+0.30, +0.80] | 0.98× |
| **noise 0.6** | **2.04** | **+0.64 [+0.37, +0.90]** | 1.01× |
| noise 0.7 | 1.95 | +0.55 [+0.31, +0.79] | 1.01× |
| noise 0.8 | 1.95 | +0.54 [+0.32, +0.76] | 0.99× |
| consensus 4 | 1.73 | +0.33 [+0.11, +0.55] | 1.00× |
| noise 0.6 + calib 0.1 | 2.05 | +0.65 [+0.41, +0.87] | 0.99× |
| noise 0.6 + consensus 4 | 1.86 | +0.46 [+0.21, +0.70] | 1.00× |
| noise 0.6 + warm start | 1.61 | +0.21 [+0.03, +0.39] | 1.21× |
| noise 0.6, 32 candidates + consensus 4 | 2.01 | +0.60 [+0.41, +0.80] | 1.28× |
| noise 0.8 + consensus 4 | 1.91 | +0.50 [+0.32, +0.69] | 1.00× |
| noise 0.8 + consensus 4 + calib 0.1 | 1.80 | +0.40 [+0.18, +0.61] | 1.00× |
| noise 0.8 + consensus 4 + calib 0.1, 32 candidates | 2.03 | +0.63 [+0.41, +0.84] | 1.28× |

### Experiment B: score vs. compute at noise 0.6 (dev set, 150 episodes each)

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

### Screened on seed 0 only (50 episodes each, noise 1.0)

| Config | Mean | Δ [95% CI] | Compute |
|---|---|---|---|
| Baseline (two runs) | 1.17 | — | 1.00× |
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

### What we learned

- **Better candidates helped more than better scoring or tracking.** Lowering the starting noise is the largest gain and costs no extra compute. Noise 0.5–0.8 all score 1.95–2.04, so the exact value matters little.
- **World-model ranking still matters.** At noise 0.6, the policy alone scores 1.74 and ranking 16 candidates raises it to 2.04. Lower noise and ranking each give about half of the total gain over the baseline planner.
- **Extra compute does not help beyond a few candidates.** From 4 to 64 candidates, and with CEM at up to 2.62× compute, no config is clearly better than the final one. The dip at 32 candidates does not continue at 64, so it is probably run-to-run noise.
- **Nothing added to noise 0.6 clearly improves it.** Calib is a tie, consensus shows no gain, and warm start lowers the score (−0.43 [−0.67, −0.19]).
- **The trajectory cost showed no gain in any of its three variants.** In the first variant the subgoal index passed only 16% of the subgoals, against 30% for the baseline, so it probably favors staying put.
- **Seed-0 screens are weak evidence.** The same baseline config matched on only 37 of 50 episodes when rerun. H1, H2, surprise and dwell were never run with lower noise or on seeds 2 and 3, so they are unconfirmed, not disproved.
- **The gain held on scenes we did not tune on:** +0.61 [+0.51, +0.72] on the other 250 val scenes, close to the dev-set gain.
- **Failures remain.** The final config places no box in 105 of 900 episodes (baseline: 129) and only one in 190 (baseline: 395).

### What is left

1. **Before the Dec 14 freeze:** decide whether to make `noise=0.6` the default that `evaluate.py` runs. Until then it must be passed as `--configs '{"noise":0.6}'`, and the held-out command may not include it.
2. **Report (due Dec 14):** noise curve, add-one-in table, compute curve and failure analysis.
3. **Held-out run (Dec 15–17):** 100 scenes × seeds 0, 2, 3 with the frozen code, on the same GPU type with 16 workers.

### Considered, not run

| Idea | Why not |
|---|---|
| Closest-approach cost (`lookahead=0`, `agg=min`) | Available in the code; dropped because the other trajectory costs lost |
| Calib sweep (0.05, 0.2) | Calib 0.1 gave no gain on top of noise 0.6 |
| Surprise recovery with lower noise | Needs window tracking, which is unconfirmed |
| MPPI, gradient-guided refinement | Not implemented; CEM gave no gain at noise 0.6 with 2× compute |
| `switch_penalty` (H5), residual-variance weighting (H7) | Not implemented; the simpler versions did not help |
| Scripted pre-grasp reset when stalled | Largest and riskiest change; would also have to be reported as a scripted controller |
| Per-decision trace in the eval JSON | Not implemented; failure analysis currently has only the per-episode fields |

**Data:** [`results` branch](https://github.com/WuIlxy/World-Model-Gym-Final-Project/tree/results), folders `runs/screen`, `screen2`, `next`, `next2`, `next3`, `next4`, `next5` and `official`. Each `run.log` has the commands, commit and GPU.
