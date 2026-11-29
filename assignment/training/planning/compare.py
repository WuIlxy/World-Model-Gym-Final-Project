"""Summarize evaluate.py reports and compare two planners with a paired bootstrap.

  python -m assignment.training.planning.compare --a base/*.json [--b new/*.json]
  python -m assignment.training.planning.compare --sweep runs/dev/*.json --base '{"candidates":16,...}'

Each --a/--b is the set of report JSONs of one planner (one file per sample seed).
Episodes are paired by (scene_seed, sample_seed); only pairs present in both are compared.
The bootstrap resamples scenes (all seeds of a scene stay together) and reports the 95%
interval of B - A in mean peak boxes. An interval that excludes 0 is a real difference. compute_ratio is B's mean agent_s over A's;
the rubric caps it at 3 against the baseline planner on the same GPU.
"""
import argparse
import json

import numpy as np


def load(paths):
    eps = {}
    for p in paths:
        report = json.load(open(p))
        for e in report['episodes']:
            eps[(e['scene_seed'], report['sample_seed'])] = e
    return eps


def by_config(paths):
    """Group report files by (kind, agent config): one group per planner."""
    groups = {}
    for p in paths:
        r = json.load(open(p))
        groups.setdefault((r['kind'], json.dumps(r['config'], sort_keys=True)), []).append(p)
    return groups


def sweep(paths, base):
    """One row per config, each compared with the baseline config on the shared episodes."""
    groups = by_config(paths)
    key = ('goal', json.dumps(json.loads(base), sort_keys=True))
    if key not in groups:
        raise SystemExit(f'no reports with the baseline config {base}')
    a = load(groups[key])
    print(f"{'kind':<5} {'config':<58} {'eps':>4} {'boxes':>6} {'>=2':>6} {'>=3':>6} {'diff':>7} {'ci95':>16} {'compute':>8}")
    for (kind, cfg), files in sorted(groups.items()):
        b = load(files)
        s, cmp = summary(b), paired_bootstrap(a, b)
        ratio = np.mean([x['agent_s'] for x in b.values()]) / np.mean([x['agent_s'] for x in a.values()])
        print(f"{kind:<5} {cfg:<58} {s['episodes']:>4} {s['mean_boxes']:>6.3f} {s['>=2']:>6} {s['>=3']:>6} "
              f"{cmp['diff']:>+7.3f} {str(cmp['ci95']):>16} {ratio:>7.2f}x")


def summary(eps):
    e = list(eps.values())
    peak = np.array([x['max_placed'] for x in e])
    out = {f'>={k}': f'{(peak >= k).mean():.1%}' for k in range(1, 5)}
    out['mean_boxes'] = round(float(peak.mean()), 3)
    out['grasp'] = f"{np.mean([x['grasp_steps'] > 0 for x in e]):.1%}"
    # Failure classes: where did the episode stop making progress?
    out['peak_hist'] = {k: int((peak == k).sum()) for k in range(5)}
    out['toppled_after_peak'] = f"{np.mean([x['final_count'] < x['max_placed'] for x in e]):.1%}"
    if 'goal_index' in e[0]:
        out['subgoal_progress'] = round(float(np.mean([(x['goal_index'] + 1) / x['goals'] for x in e])), 3)
    out['agent_s'] = round(float(np.mean([x['agent_s'] for x in e])), 1)  # rubric: mean per episode, same GPU
    out['episodes'] = len(e)
    return out


def paired_bootstrap(a, b, n=10000, seed=0):
    keys = sorted(a.keys() & b.keys())
    scenes = sorted({s for s, _ in keys})
    diff = {s: [] for s in scenes}
    for s, k in keys:
        diff[s].append(b[(s, k)]['max_placed'] - a[(s, k)]['max_placed'])
    per_scene = np.array([np.mean(diff[s]) for s in scenes])
    rng = np.random.default_rng(seed)
    boot = per_scene[rng.integers(len(scenes), size=(n, len(scenes)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(pairs=len(keys), scenes=len(scenes), diff=round(float(per_scene.mean()), 3),
                ci95=[round(float(lo), 3), round(float(hi), 3)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--a', nargs='+')
    p.add_argument('--b', nargs='+')
    p.add_argument('--sweep', nargs='+', help='Reports of many configs: one table row per config')
    p.add_argument('--base', default='{"candidates":16,"execute":1,"generate":16,"tau":0.25}',
                   help='Baseline planner config for --sweep')
    args = p.parse_args()
    if args.sweep:
        return sweep(args.sweep, args.base)
    if not args.a:
        p.error('give --a or --sweep')
    a = load(args.a)
    print('A', json.dumps(summary(a)))
    if args.b:
        b = load(args.b)
        print('B', json.dumps(summary(b)))
        ratio = np.mean([x['agent_s'] for x in b.values()]) / np.mean([x['agent_s'] for x in a.values()])
        print('B - A', json.dumps(dict(**paired_bootstrap(a, b), compute_ratio=round(float(ratio), 2))))


if __name__ == '__main__':
    main()
