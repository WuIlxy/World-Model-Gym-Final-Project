# Planning Track Proposal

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
- **Hardware:** one Colab GPU type for every reported number (L4 if available, otherwise T4). Both baselines and all of our configs run on the same machine with the same `--workers`, because `agent_s` depends on contention.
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
- You run the dev and official evaluations on Colab L4 and commit the JSONs to `runs/`.

| Dates | Work |
|---|---|
| Dec 4–6 | Timing probe. Implement H1, H2, H4 (CEM). Screen each one alone |
| Dec 7–9 | Dev runs of the survivors and their combination. H5–H7 or MPPI only if time allows |
| Dec 10–11 | Combine the winners. 300 × 3 official run. Leave-one-out ablation and compute curve |
| Dec 12–13 | Report |
| **Dec 14** | **Code freeze:** submit the commit hash and the report |
| Dec 15–17 | Run the frozen code on the 100 held-out scenes × {0, 2, 3}. Submit the JSONs |

**Points:** 10 + 10 × Δ / 0.3, where Δ is our held-out mean minus the baseline planner's held-out score. A gain of +0.30 boxes earns the full 20.
