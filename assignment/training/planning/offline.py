"""Offline candidate-ranking testbed (A2 4.3 at scale), no simulator needed.

Uses the released on-policy val states (onpolicy-smwm-c3/val-*.npz): at each state the policy
drew 16 candidate chunks and every one was executed in the simulator, so we have both the
world model's imagined latents and the real encoded latents after each block.

For every cost function in COSTS it reports, against several "truth" scores computed on the
real latents:
  agree   top-1 agreement: the imagined-cost pick is the real best candidate (chance = 1/16)
  regret  real cost of the pick minus the real best, in units of the per-state real-cost std
The diagonal (same function as cost and truth) is the world model's fidelity for that cost;
off-diagonal entries show whether a cost also picks candidates that are good by other measures.

  python -m assignment.training.planning.offline --data onpolicy-smwm-c3 \
      --goals goals/scripted-val300-every80/goals.npz --world-model jepa/smwm-c3/model.pt

To try a new cost, add a function to COSTS: f(traj (S,K,T,D), goals (S,3,D)) -> (S,K),
where goals holds subgoals m, m+1, m+2 (clamped at the last one). Lower is better.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from assignment.training.training.finetune_onpolicy import goal_latents, load_shards, rollout
from assignment.training.training.jepa import load_model


def dist(traj, g):
    return (traj - g[:, None, None]).square().sum(-1)  # (S,K,T)


COSTS = {
    'final': lambda x, g: dist(x, g[:, 0])[..., -1],                      # baseline
    'mean': lambda x, g: dist(x, g[:, 0]).mean(-1),
    'min': lambda x, g: dist(x, g[:, 0]).amin(-1),
    'last4': lambda x, g: dist(x, g[:, 0])[..., -4:].mean(-1),
    'final+next': lambda x, g: dist(x, g[:, 0])[..., -1] + .5 * dist(x, g[:, 1])[..., -1],
    'h8': lambda x, g: dist(x[..., :8, :], g[:, 0])[..., -1],              # shorter horizon
}
TRUTHS = ('final', 'min', 'final+next')


def score(cost, truth):
    pick = cost.argmin(1)
    best = truth.min(1).values
    regret = (truth.gather(1, pick[:, None])[:, 0] - best) / (truth.std(1) + 1e-8)
    return float((pick == truth.argmin(1)).float().mean()), float(regret.mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--goals', type=Path, required=True)
    p.add_argument('--world-model', type=Path, required=True)
    p.add_argument('--cache', type=Path, default=Path('offline-pred.npy'),
                   help='Imagined latents are computed once and reused from this file')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch', type=int, default=256, help='States per rollout batch')
    args = p.parse_args()

    val, _ = load_shards(args.data, 'val')
    if not val:
        raise SystemExit(f'no val-*.npz shards in {args.data}')
    s, k, t = val['chunks'].shape[:3]
    model, _ = load_model(args.world_model, args.device)
    if args.cache.exists():
        pred = np.load(args.cache)
    else:
        pred = np.zeros((s, k, t, model.cfg.dim), np.float16)
        for i in range(0, s, args.batch):
            sl = slice(i, min(i + args.batch, s))
            get = lambda key: torch.from_numpy(val[key][sl]).to(args.device).float()  # noqa: E731
            ctx, past, chunks = get('ctx'), get('past'), get('chunks')
            n = len(ctx)
            acts = torch.cat([past[:, None].expand(-1, k, -1, -1), chunks], 2).flatten(0, 1)
            out = rollout(model, ctx[:, None].expand(-1, k, -1, -1).flatten(0, 1), acts, t)
            pred[sl] = out.view(n, k, t, -1).cpu().numpy()
        np.save(args.cache, pred)

    latents = goal_latents(model, args.goals, val['seed'], args.device)
    goals = torch.stack([latents[int(sd)][[min(int(m) + j, len(latents[int(sd)]) - 1) for j in range(3)]]
                         for sd, m in zip(val['seed'], val['goal'])]).cpu()
    imagined, real = torch.from_numpy(pred).float(), torch.from_numpy(val['tgt']).float()

    def all_costs(traj):
        return {name: torch.cat([f(traj[i:i + 512], goals[i:i + 512]) for i in range(0, s, 512)])
                for name, f in COSTS.items()}

    ci, cr = all_costs(imagined), all_costs(real)
    table = {name: {truth: dict(zip(('agree', 'regret'), map(lambda v: round(v, 3), score(ci[name], cr[truth]))))
                    for truth in TRUTHS} for name in COSTS}
    rand = torch.randint(k, (s,), generator=torch.Generator().manual_seed(0))
    table['random'] = {truth: dict(agree=round(float((rand == cr[truth].argmin(1)).float().mean()), 3),
                                   regret=round(float(((cr[truth].gather(1, rand[:, None])[:, 0] - cr[truth].min(1).values)
                                                       / (cr[truth].std(1) + 1e-8)).mean()), 3))
                       for truth in TRUTHS}
    print(json.dumps(dict(states=s, candidates=k, horizon=t), indent=None))
    print(f"{'cost':<12}" + ''.join(f'{f"truth={tr}":>26}' for tr in TRUTHS))
    for name, row in table.items():
        print(f'{name:<12}' + ''.join(f"{row[tr]['agree']:>12.1%} {row[tr]['regret']:>12.3f} " for tr in TRUTHS))


if __name__ == '__main__':
    main()
