"""Paired comparison of evaluate.py JSONs against a baseline config.

Usage: python -m assignment.training.planning.compare runs/screen/*.json [--baseline '{"candidates":16,...}']
Episodes are paired by (scene_seed, sample_seed); files of one config with different sample seeds are merged.
"""
import argparse
import json
import random
from collections import defaultdict
from statistics import mean

BASELINE = {"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25}


def load(paths):
    runs = defaultdict(dict)
    for p in paths:
        r = json.load(open(p))
        key = json.dumps(r['config'], sort_keys=True)
        for e in r['episodes']:
            runs[key][(e['scene_seed'], r['sample_seed'])] = e
    return runs


def paired_ci(diff, n_boot=10000, seed=0):
    rng = random.Random(seed)
    boots = sorted(mean(rng.choices(diff, k=len(diff))) for _ in range(n_boot))
    return boots[int(.025*n_boot)], boots[int(.975*n_boot)-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='+')
    p.add_argument('--baseline', default=json.dumps(BASELINE))
    args = p.parse_args()
    runs = load(args.files)
    base = runs[json.dumps(json.loads(args.baseline), sort_keys=True)]
    print(f"{'config':58s} {'n':>4s} {'mean':>5s} {'delta':>6s} {'95% CI':>15s} {'>=2':>5s} {'>=3':>5s} "
          f"{'agent_s':>7s} {'ratio':>5s}")
    for key, eps in runs.items():
        keys = sorted(set(eps) & set(base))
        a = [eps[k]['max_placed'] for k in keys]
        b = [base[k]['max_placed'] for k in keys]
        lo, hi = paired_ci([x-y for x, y in zip(a, b)])
        s = mean(eps[k]['agent_s'] for k in keys)
        print(f"{key:58s} {len(keys):4d} {mean(a):5.2f} {mean(a)-mean(b):+6.2f} [{lo:+.2f}, {hi:+.2f}] "
              f"{mean(x >= 2 for x in a):5.2f} {mean(x >= 3 for x in a):5.2f} {s:7.1f} "
              f"{s/mean(base[k]['agent_s'] for k in keys):5.2f}")


if __name__ == '__main__':
    main()
