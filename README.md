# World Model Gym

This repository contains the MuJoCo dexterous manipulation simulator and the **CIS 6280 course assignment on four-box stacking with a latent world model**. A simulated 22-joint Sharpa Wave five-finger hand mounted on a 3-DoF wrist stage must grasp and stack four boxes (two 55 mm and two 85 mm tall) in a goal zone using only two wrist-camera RGB views.

<p align="center">
  <img src="docs/env_demo.gif" width="480" alt="Four-box stacking in VariedBoxEnv (front and side views)" />
</p>

## Team 15: Planning Track

**Full report:** [`report/REPORT.md`](report/REPORT.md). Every number below has its JSON and command under [`runs/`](runs/).

### Problem

The world model (`smwm-c3`), the diffusion policy (`df-smwm-c1-sigma04`) and the subgoal images (`goals.npz`) are frozen. We may change only the test-time planner, `GoalPlanningAgent`. The baseline planner replans every 0.5 s:

1. Encode the two camera images into a latent and track which subgoal image is next.
2. Sample 16 candidate action chunks (8 s each) from the policy.
3. Imagine each one with the world model.
4. Execute the first 0.5 s of the candidate whose imagined end is closest to the next subgoal.

The baseline places 1.41 boxes on average. It almost always grasps, but usually fails to stack.

### Method

**Final change: start the policy's sampler from less noise.** The policy turns Gaussian noise into an action chunk. We draw that noise from `N(0, 0.6² I)` instead of `N(0, I)`, so every candidate stays closer to the policy's typical behavior, and the world model then chooses among better plans. Compute per decision is unchanged, and nothing else in the planner changes.

We also tested 12 other planner changes, among them trajectory costs, recoverable subgoal tracking, more candidates, CEM, warm starts and online drift calibration. None improved on the lower noise (report, Sections 4 and 5). As in the baseline, the subgoal images come from the course's scripted controller, which uses privileged simulator state. The planner itself sees only the camera images.

### Results

300 val scenes × seeds 0, 2, 3 (900 episodes per planner), RTX PRO 4500 Blackwell Server Edition, 16 workers.

| Planner | Mean boxes | Δ vs. baseline [95% CI] | ≥ 2 boxes | ≥ 3 boxes | Compute |
|---|---|---|---|---|---|
| Policy alone (published) | 1.27 | — | 35.7% | 8.6% | — |
| Baseline planner (published) | 1.41 | — | 41.4% | 11.8% | — |
| Baseline planner (our run) | 1.40 | — | 41.8% | 10.8% | 1.00× |
| **Ours: `noise=0.6`** | **2.03** | **+0.63 [+0.54, +0.73]** | **67.2%** | **36.6%** | **0.99×** |

### Rollouts

Top: front and side wrist cameras, the planner's only input. Bottom: the subgoal image the planner is aiming for. Played at 8× speed. Scenes 100098 (success) and 100087 (failure), seed 0, from a separate rendering run; single episodes vary from run to run, so these are examples, not the official episodes. On the failure scene the baseline placed 2 boxes.

<table>
  <tr>
    <th>Ours: success (4 boxes)</th>
    <th>Ours: failure (0 boxes)</th>
    <th>Baseline: same scene as the success (1 box)</th>
  </tr>
  <tr>
    <td><img src="report/gifs/final-success.gif" width="256" alt="Our planner stacking all four boxes" /></td>
    <td><img src="report/gifs/final-failure.gif" width="256" alt="Our planner failing to stack" /></td>
    <td><img src="report/gifs/baseline-same-scene.gif" width="256" alt="The baseline planner on the same scene" /></td>
  </tr>
</table>

### Reproduce

The final planner is the default of `evaluate.py --kind goal`. The official run is:

```bash
bash assignment/training/planning/run.sh runs/official 300 "0 2 3" \
  '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' '{"noise":0.6}'
```

Setup, dev runs, the simulator oracle and the figures are in [report Section 7](report/REPORT.md#7-code-and-reproduction).

## Course Assignment

Start with **[`assignment/README.md`](assignment/README.md)** for an overview of the task. The assignment offers two tracks:

- **[Planning Track (`assignment/planning/`)](assignment/planning/README.md)** — Keep our pretrained latent world model and action-chunk policy frozen, and design a test-time planner that scores candidate action chunks against visual subgoals. You can run and edit the entire baseline in Google Colab through [`assignment/planning/colab.ipynb`](assignment/planning/colab.ipynb) without local setup.
- **[Training Track (`assignment/training/`)](assignment/training/README.md)** — Build the five-stage pipeline from scratch, covering demonstration collection, world-model pretraining, diffusion-forcing policy training, on-policy predictor finetuning, and parallel closed-loop evaluation. Every stage has a pretrained artifact on Hugging Face so that you can start at whichever stage you want to explore.

## Local Installation

If you are running the training track or evaluating planners locally on Linux or macOS, create the Python environment and download the Sharpa Wave hand meshes with the setup script:

```bash
bash scripts/setup.sh
```

For headless GPU rendering on Linux servers, set `export MUJOCO_GL=egl` before running data collection or evaluation. Interactive viewer scripts and the full simulator specification are documented in:

- **[Simulator Guide (`docs/SIMULATOR.md`)](docs/SIMULATOR.md)** — Local installation, interactive macOS and Linux playback, observation and action spaces, and offscreen rendering.
- **Task and Data Specification ([`docs/SHARPA_BOX_STACKING.md`](docs/SHARPA_BOX_STACKING.md), [`docs/SHARPA_VARIED_BOXES.md`](docs/SHARPA_VARIED_BOXES.md))** — Scene generation, 25-DoF action semantics, support-graph tower scoring, and per-step contact labels.
