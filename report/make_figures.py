"""Report figures from the dev-set eval JSONs on the results branch.

  python -I report/make_figures.py RUNS_DIR [--out report/figures]

RUNS_DIR is the results branch's runs/ folder (screen, screen2, next ... next5). Each config is the mean over
the first 50 val scenes x seeds 0, 2, 3. An episode that was run twice (the seed-0 baseline) is averaged.
CIs are 95% bootstrap intervals over scenes, all seeds of a scene resampled together.
"""
import argparse
import glob
import json
import os
import random

DEV_FOLDERS = ('screen', 'screen2', 'next', 'next2', 'next3', 'next4', 'next5')
PREFIX, SUFFIX = 'df-smwm-c1-sigma04.policy.goal.', '.val-t4.wm-smwm-c3-model.scripted-val300-every80.seed100000-n50'
BASELINE = 'candidates16_execute1_generate16_tau0.25'

NOISE = [(0.4, 'noise0.4'), (0.5, 'noise0.5'), (0.6, 'noise0.6'), (0.7, 'noise0.7'), (0.8, 'noise0.8'), (1.0, BASELINE)]
CANDIDATES = [(1, 'candidates1_noise0.6'), (4, 'candidates4_noise0.6'), (8, 'candidates8_noise0.6'),
              (16, 'noise0.6'), (32, 'candidates32_noise0.6'), (64, 'candidates64_noise0.6')]
CEM = [(16, 'elites4_iters2_noise0.6_refinecem_sigma0.5'),
       (32, 'candidates32_elites4_iters2_noise0.6_refinecem_sigma0.5')]

BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#8a8a8a'
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'


def load(runs, tag):
    """{(seed, scene): (max_placed, agent_s)} for one config tag, duplicates averaged."""
    eps = {}
    for folder in DEV_FOLDERS:
        for path in glob.glob(os.path.join(runs, folder, f'{PREFIX}{tag}{SUFFIX}*.json')):
            if os.path.basename(path)[len(PREFIX):].split(SUFFIX)[0] != tag:
                continue
            r = json.load(open(path))
            for e in r['episodes']:
                eps.setdefault((r['sample_seed'], e['scene_seed']), []).append((e['max_placed'], e['agent_s']))
    if len({s for s, _ in eps}) != 3 or len(eps) != 150:
        raise SystemExit(f'{tag}: expected 150 episodes over 3 seeds, found {len(eps)}')
    return {k: tuple(sum(x)/len(v) for x in zip(*v)) for k, v in eps.items()}


def summary(eps, base_s, rng):
    by_scene = {}
    for (_, scene), (boxes, _) in eps.items():
        by_scene.setdefault(scene, []).append(boxes)
    groups = list(by_scene.values())
    draws = []
    for _ in range(4000):
        g = [rng.choice(groups) for _ in groups]
        draws.append(sum(map(sum, g))/sum(map(len, g)))
    draws.sort()
    mean = sum(b for b, _ in eps.values())/len(eps)
    compute = sum(s for _, s in eps.values())/len(eps)/base_s
    return dict(mean=mean, lo=draws[100], hi=draws[3899], compute=compute)


def style(ax, plt):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis='y', color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs')
    p.add_argument('--out', default='report/figures')
    args = p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rng = random.Random(0)
    base = load(args.runs, BASELINE)
    base_s = sum(s for _, s in base.values())/len(base)
    stats = {}
    for _, tag in NOISE+CANDIDATES+CEM:
        if tag not in stats:
            stats[tag] = summary(load(args.runs, tag), base_s, rng)
    os.makedirs(args.out, exist_ok=True)
    print(f'{"config":58s} mean   95% CI          compute')
    for tag, s in stats.items():
        print(f'{tag:58s} {s["mean"]:.2f}  [{s["lo"]:.2f}, {s["hi"]:.2f}]  {s["compute"]:.2f}x')

    plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans'})
    # Figure 1: mean boxes vs. starting noise.
    fig, ax = plt.subplots(figsize=(4, 2.8), dpi=200)
    xs = [x for x, _ in NOISE]
    s = [stats[t] for _, t in NOISE]
    ax.errorbar(xs, [v['mean'] for v in s], yerr=[[v['mean']-v['lo'] for v in s], [v['hi']-v['mean'] for v in s]],
                color=BLUE, marker='o', markersize=4, linewidth=2, elinewidth=1, capsize=0)
    ax.annotate('baseline (1.0)', (1.0, stats[BASELINE]['mean']), textcoords='offset points', xytext=(-6, -12),
                ha='right', color=INK2)
    ax.annotate('final (0.6)', (0.6, stats['noise0.6']['mean']), textcoords='offset points', xytext=(0, 9),
                ha='center', color=INK)
    ax.set_xlabel('Starting noise of the policy sampler (std)', color=INK)
    ax.set_ylabel('Mean boxes placed', color=INK)
    ax.set_title('Mean boxes vs. starting noise\ndev set, 150 episodes per point, 95% CI', color=INK, fontsize=8)
    ax.set_xticks(xs)
    style(ax, plt)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'noise_curve.png'))
    plt.close(fig)

    # Figure 2: mean boxes vs. compute ratio at noise 0.6.
    fig, ax = plt.subplots(figsize=(4, 2.8), dpi=200)
    for series, color, marker, name in ((CANDIDATES, BLUE, 'o', 'candidates'), (CEM, ORANGE, 's', 'CEM, 2 iterations')):
        s = [stats[t] for _, t in series]
        ax.errorbar([v['compute'] for v in s], [v['mean'] for v in s],
                    yerr=[[v['mean']-v['lo'] for v in s], [v['hi']-v['mean'] for v in s]],
                    color=color, marker=marker, markersize=4, linewidth=2 if series is CANDIDATES else 0,
                    elinewidth=1, capsize=0, label=name)
        offset, ha = ((5, 3), 'left') if series is CANDIDATES else ((-6, 3), 'right')
        for (n, _), v in zip(series, s):
            ax.annotate(str(n), (v['compute'], v['mean']), textcoords='offset points', xytext=offset, ha=ha,
                        color=INK, fontsize=7)
    b = stats[BASELINE]
    ax.errorbar([1.0], [b['mean']], yerr=[[b['mean']-b['lo']], [b['hi']-b['mean']]], color=GRAY, marker='D',
                markersize=4, linewidth=0, elinewidth=1, label='baseline (noise 1.0, 16)')
    ax.axvline(3, color=INK2, linewidth=1, linestyle='--')
    ax.annotate('3x cap', (3, ax.get_ylim()[1]), textcoords='offset points', xytext=(-3, -10), ha='right', color=INK2)
    ax.set_xlim(0, 3.2)
    ax.set_xlabel('Compute (mean planner time / baseline)', color=INK)
    ax.set_ylabel('Mean boxes placed', color=INK)
    ax.set_title('Mean boxes vs. compute at noise 0.6\nlabels: number of candidates; 150 episodes per point, 95% CI',
                 color=INK, fontsize=8)
    ax.legend(frameon=False, fontsize=7, loc='lower right', bbox_to_anchor=(.88, .02), labelcolor=INK)
    style(ax, plt)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, 'compute_curve.png'))
    plt.close(fig)


if __name__ == '__main__':
    main()
