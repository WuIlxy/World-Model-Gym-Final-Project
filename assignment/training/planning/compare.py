"""Summarize evaluate.py reports and compare two planners with a paired bootstrap.

  python -m assignment.training.planning.compare --a base/*.json [--b new/*.json]

Each --a/--b is the set of report JSONs of one planner (one file per sample seed).
Episodes are paired by (scene_seed, sample_seed); only pairs present in both are compared.
The bootstrap resamples scenes (all seeds of a scene stay together) and reports the 95%
interval of B - A in mean peak boxes. An interval that excludes 0 is a real difference.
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
    p.add_argument('--a', nargs='+', required=True)
    p.add_argument('--b', nargs='+')
    args = p.parse_args()
    a = load(args.a)
    print('A', json.dumps(summary(a)))
    if args.b:
        b = load(args.b)
        print('B', json.dumps(summary(b)))
        print('B - A', json.dumps(paired_bootstrap(a, b)))


if __name__ == '__main__':
    main()
