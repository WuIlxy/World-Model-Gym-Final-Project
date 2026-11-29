# Planning Track Proposal

## 1. The task

**Setting.** A 22-joint Sharpa hand on a 3-DoF wrist stage (fixed orientation) must stack 4 boxes in a goal zone:
- 2 boxes are 55 mm tall and 2 are 85 mm tall.
- Footprints are 50, 55 or 60 mm.
- Three materials vary mass and friction; purple is heavy and slippery.

**Interface.**
- **Input:** every 5 control steps (0.5 s), one `(128, 256, 3)` frame with the front and side wrist cameras side by side.
- **Output:** a `(5, 25)` action block.
- **Episode:** 1795 steps, about 359 decisions.

**Frozen components (we may not retrain them):**
- **World model `smwm-c3`.**
  - Encoder: a ViT that maps a frame to a 192-D latent `z`.
  - Predictor: a causal transformer with 3-frame context and AdaLN-zero action conditioning. It is the same family as LeWM in A2 and A3, trained with an inverse-dynamics loss instead of SIGReg.
  - It was finetuned on the policy's own chunks. It picks the simulator's best candidate **76% of the time**.
- **Policy `df-smwm-c1-sigma04`.**
  - A diffusion-forcing model that sees only the **current** latent (context = 1).
  - It outputs a chunk of 16 action blocks (8 s): Gaussian noise denoised in 10 Euler steps.
- **Subgoals.**
  - Frames from a **scripted, privileged-state run** of the same scene, one every 80 steps (8 s), until box 4 is placed (about 10–15 per scene). They are images, encoded to latents `g_1 … g_M`.
  - `goals.npz` also holds **stage keyframes**: the first frame where k boxes are placed.

**Baseline loop (`GoalPlanningAgent`).** Each decision:
1. Encode the frame.
2. Advance the subgoal index while `‖z − g_m‖² < 0.25 · ‖g_m − g_{m−1}‖²`. The index never goes back.
3. Sample 16 chunks from the policy.
4. Imagine each chunk 16 steps ahead in the world model.
5. Pick the chunk whose **final** latent is closest to `g_m`.
6. Execute **1 block**, then resample from scratch.

**Metric.** For each threshold (≥1, ≥2, ≥3, 4 boxes), the share of episodes whose **peak** verified stack reached it. "Mean boxes" averages the peaks. Benchmark: 300 val scenes × policy seeds {0, 2, 3}.

| | ≥1 | ≥2 | ≥3 | 4 | Mean boxes |
|---|---|---|---|---|---|
| Policy only | 81.4% | 35.7% | 8.6% | 1.1% | 1.27 |
| Baseline planner | 85.2% | 41.4% | 11.8% | 2.4% | **1.41** |

**Scope.** We change *how actions are chosen*:
- how the frozen policy is sampled,
- how candidates are scored and refined,
- how subgoals are tracked.

Retraining the policy or the world model belongs to the training track.

## 2. What the numbers say

- **Grasping is solved (99%). Stacking is not.** ≥1 is 85% but ≥2 is 41%. The bottleneck is placing a box on top of another and releasing it without toppling the tower.
- **Planning helps only a little.** It adds +0.14 boxes (95% CI 0.06–0.22). The spread between policy seeds (1.21–1.31) is almost as large, so **every comparison must be paired**: same scenes, same seeds.
- **The metric rewards the peak.** Collapsing after the peak costs nothing.

## 3. Baseline weaknesses, and where we met each one before

| # | Weakness | Seen in |
|---|---|---|
| W1 | Only the step-16 latent is scored, which is the point where rollouts have drifted most | A2 2.2: free rollouts compound error. A3 3: reward at every step |
| W2 | Plain random shooting with N = 16. No refinement | A2 3.2: CEM beats random shooting |
| W3 | 1 of 16 blocks executed, a fresh resample every 0.5 s, no carry-over. Likely dithering near placements | A2 3.3: `shift_plan` warm start. A3 4.2: overshooting near the goal |
| W4 | The subgoals follow the script's pace. The index never goes back, so after a box falls the agent chases a stale waypoint | New in this project |
| W5 | Raw L2 in latent space may be dominated by task-irrelevant dimensions | A2 4.3: latent cost vs real task error |
| W6 | Stronger search exploits world-model errors, given only 76% agreement | **A3 3.3: the actor exploited the weak model's errors** |

## 4. Plan

### Phase 0: Measurement (do first)
1. **Dev benchmark.** Fixed 50 val scenes × seeds {0, 2, 3}, paired comparisons, bootstrap confidence intervals. The full 300 × 3 run is for finalists only.
2. **Per-episode diagnostics:**
   - goal index over time;
   - spread of candidate costs;
   - how often the chosen candidate changes;
   - `stage_steps`.

   Sort failures into: never placed box 2, placed then toppled, or stalled on one subgoal.
3. **Offline ranking testbed: A2 4.3 at scale.** The released `onpolicy-smwm-c3` data has states where **all 16 candidates were run in the simulator**. For any scoring rule, compare:
   - **imagined cost:** the world model's predicted distance to the subgoal;
   - **real latent cost:** the encoded simulator outcome's distance to the subgoal;
   - **real progress:** contacts, lift and placement.

   This separates rollout drift from a mismatch between latent distance and real progress. It screens cost functions in seconds, with no closed-loop runs.

### Phase 1: Quick settings (low risk)
- `candidates`: 16 → 32 or 64. Check that more search doesn't make results worse (W6).
- `execute`: 1 → 2–4 blocks. This is A2 3.3's receding horizon.
- `generate`: 8–12 blocks to cut drift. Diffusion forcing supports any prefix length.
- `tau` and `n_steps`.

### Phase 2: Scoring (screen offline first) — W1, W5
- **Trajectory cost:** the discounted sum, or the minimum over t, of `‖ẑ_t − g‖²`. This is A3's per-step reward, without a critic.
- **Look ahead across subgoals:** weight the costs to `g_m`, `g_{m+1}` and `g_{m+2}`. This also eases the pacing mismatch.
- **Normalized metric:** whiten by latent statistics, or use cosine distance.
- **Stage-keyframe progress:** reward moving toward the next "k boxes placed" frame.

### Phase 3: Subgoal tracking — W4
- **Index by distance:** pick the nearest subgoal within a forward window, which allows skipping ahead and **going back after a collapse**.
- **Stall handling:** if there is no progress for about 2 × 80 steps, relax `tau` or skip ahead.
- **Collapse detection:** if `z` jumps away from recently reached subgoals, go back and raise N for the recovery.

### Phase 4: Policy-seeded search (largest expected gain) — W2, W3, W6
The template is **A3 4.1 `plan_from_policy`**: CEM seeded with the policy's plan, so the policy's plan is always a candidate.
- **Warm start:** add the unexecuted tail of the previous best chunk as a candidate (A2 `shift_plan`).
- **CEM in noise space:** pass the initial noise into `DFPolicy.sample`, keep the noise that led to the best chunks (the elites), perturb it, and denoise again. Every candidate stays on the policy's distribution.
- **Partial renoising (SDEdit-style):** noise the elite chunks back to t ≈ 0.3–0.5 and denoise again for nearby variants.
- **Gradient refinement (stretch goal, A2 3.1):** take a few gradient steps of the world-model cost on the best chunk, or guide the denoising with that gradient.

### Phase 5: Guarding against model exploitation — W6
- Penalize imagined latents far from the data, using A3 2.2 `distance_to_data` or z-scores under `z_mean`/`z_std`.
- Consistency check: does the smwm inverse-dynamics head reproduce the candidate's actions from its imagined transitions? If not, the chunk is likely off-distribution.
- Prefer candidates whose ranking holds up across several sampled alternatives.

## Phase 0 runbook (Colab)

Tools:
- `assignment/training/planning/compare.py`: summary, failure classes, and paired bootstrap of B − A.
- `assignment/training/planning/offline.py`: offline candidate-ranking table.
- `GoalPlanningAgent.trace`: per-decision diagnostics, saved into each episode of the eval JSON.

```bash
git clone https://github.com/WuIlxy/World-Model-Gym-Final-Project.git wmg && cd wmg
pip install -q "mujoco>=3.3,<4" "imageio[ffmpeg]>=2.30" "huggingface_hub>=0.34"
apt-get install -y -qq libegl1 libgl1 libgles2 ffmpeg   # Colab only
python scripts/fetch_assets.py
hf download YongYong/cis6280-stack-world-models-v2 jepa/smwm-c3/model.pt policy/df-smwm-c1-sigma04/policy.pt --local-dir checkpoints
hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset --local-dir dataset \
  --include "goals/scripted-val300-every80/*" "onpolicy-smwm-c3/val-*"
export MUJOCO_GL=egl
```

**1. Offline ranking table** (minutes; the `final`/`final` cell should be about 76%, matching the README):
```bash
python -m assignment.training.planning.offline --data dataset/onpolicy-smwm-c3 \
  --goals dataset/goals/scripted-val300-every80/goals.npz --world-model checkpoints/jepa/smwm-c3/model.pt
```

**2. Pipeline check:** run `phase0.ipynb` on Colab. It runs 10 scenes and prints `agent_s` per episode.

## Running on a VM (Phase 1 onward)

Use a GCP `n1-standard-8` with 1× T4 (fp16, the same as Colab) and the Deep Learning VM image. Every run uses the same setup and sweep scripts; there is no notebook per phase.

```bash
git clone https://github.com/WuIlxy/World-Model-Gym-Final-Project.git wmg && cd wmg
bash assignment/training/planning/setup.sh                          # once per VM
tmux new -s run                                                     # detach: Ctrl-b d
WORKERS=8 bash assignment/training/planning/sweep.sh phase1         # dev set: 50 scenes x seeds 0 2 3
```

- `sweep.sh` runs each phase's configs in priority order. The baseline planner runs first, as the reference and the `agent_s` yardstick.
- Each config's JSON is written to `runs/dev/` as soon as it finishes.
- At the end it prints one row per config: mean boxes, the paired difference vs the baseline with its 95% CI, and the compute ratio.
- Re-print the table at any time with `python -m assignment.training.planning.compare --sweep runs/dev/*.json`.
- Copy results back: `gcloud compute scp --recurse VM:~/wmg/runs .`, then commit the JSONs (the rubric requires them).
- Stop the VM when it is idle.
- For the official benchmark, run with `SCENES=300 OUT=runs/official`.

## 5. Grading constraints (rubric)
- **Due 2026-12-14:** PDF report and a code link.
- **Official result:** `evaluate.py` with `--scenes 300 --sample-seeds 0 2 3`, reported next to 1.27 and 1.41, with config and compute ratio. Ship the JSONs with the code.
- **Performance points** = 10 + 10 × (mean boxes − 1.41) / 0.3, clipped to 0–20. 1.71 earns full marks.
- **Experiment A:** ablate each planner change, so every change must be a separate config flag.
- **Experiment B:** a score vs. compute curve, for example over N candidates and/or CEM iterations.
- **Method:** report privileged state. The subgoals come from a scripted run with privileged state.

## 6. Order and milestones
1. **Phase 0:** harness, diagnostics and offline testbed. Reproduce 1.41 on the dev subset.
2. **Phase 1:** best quick settings, as a paired comparison against the baseline.
3. **Phase 2 + 3:** cost and subgoal changes, screened offline, then confirmed closed-loop.
4. **Phase 4 + 5:** policy-seeded search with exploitation guards.
5. Full 300 × 3 benchmark for the finalist, plus the baseline planner on the same GPU for the compute ratio. Then the ablations (Experiment A) and the compute curve (Experiment B).
