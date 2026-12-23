#!/usr/bin/env python3
"""Plot final-epoch GREATS benefit against source-to-test distribution gaps."""

import argparse
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


MODELS = {
    'cats': ('CATS', '#0072B2'),
    'dlinear': ('DLinear', '#D55E00'),
    'lsinet': ('LSINet', '#009E73'),
    'semixer': ('SEMixer', '#CC79A7'),
    'timexer': ('TimeXer', '#56B4E9'),
    'mlf': ('MLF', '#A67519'),
    'pdf': ('PDF', '#7851A9'),
}
PAPER = Path(__file__).resolve().parents[1]


def read_results(sweep_dir, role):
    distance_file = sweep_dir / 'matrix_distances_47c872ce18d49449.json'
    distances = json.loads(distance_file.read_text())['distances']
    gaps = {d['selector']: d['scores'] for d in distances if d['role'] == role}
    if len(gaps) != 8:
        raise ValueError(f'Expected eight sources for role {role}')

    points = []
    sources = [str(distance_file.relative_to(sweep_dir))]
    for model in MODELS:
        path = sweep_dir / 'comparisons' / 'mmd_val' / model / f'matrix__{model}__last__seeds0.json'
        matrix = json.loads(path.read_text())
        if (matrix['model'] != model or matrix['summary'] != 'last' or matrix['seeds'] != [0]
                or matrix['n_cells_read'] != 64 or matrix['holes']
                or len(set(matrix['trains'])) != 8 or len(set(matrix['vals'])) != 8
                or set(matrix['trains' if role == 'train' else 'vals']) != gaps.keys()):
            raise ValueError(f'Incomplete final-epoch seed-0 matrix: {path}')
        sources.append(str(path.relative_to(sweep_dir)))
        for i, train in enumerate(matrix['trains']):
            for j, guide in enumerate(matrix['vals']):
                random = matrix['loss']['random'][i][j]
                greats = matrix['loss']['greats'][i][j]
                if (not math.isfinite(random) or not math.isfinite(greats) or random <= 0
                        or any(matrix['n_seeds'][arm][i][j] != 1 for arm in ('random', 'greats'))):
                    raise ValueError(f'Missing finite seed-0 MSE: {model}, {train}, {guide}')
                benefit = random - greats
                source = train if role == 'train' else guide
                points.append({
                    'model': model,
                    'train': train,
                    'validation': guide,
                    'mmd': gaps[source]['mmd'],
                    'wasserstein': gaps[source]['wasserstein'],
                    'random_mse': random,
                    'greats_mse': greats,
                    'benefit_mse': benefit,
                    'benefit_pct': 100 * benefit / random,
                })
    return points, sources


def source_means(points, gap, benefit, source_key):
    means = []
    for source in sorted({p[source_key] for p in points}):
        group = [p for p in points if p[source_key] == source]
        means.append((group[0][gap], statistics.mean(p[benefit] for p in group)))
    return sorted(means)


def average_ranks(values):
    """Assign the average rank to tied observations."""
    ordered = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[ordered[end]] == values[ordered[start]]:
            end += 1
        for index in ordered[start:end]:
            ranks[index] = (start + end + 1) / 2
        start = end
    return ranks


def summarize(points, gap, benefit, source_key):
    x = [p[gap] for p in points]
    y = [p[benefit] for p in points]
    fit = statistics.linear_regression(x, y)
    pearson = statistics.correlation(x, y)
    mean_x, mean_y = zip(*source_means(points, gap, benefit, source_key))
    return {
        'n_settings': len(points),
        'n_distinct_sources': len(mean_x),
        'pearson_r': pearson,
        'spearman_rho': statistics.correlation(average_ranks(x), average_ranks(y)),
        'r_squared': pearson ** 2,
        'slope': fit.slope,
        'intercept': fit.intercept,
        'pearson_r_source_means': (statistics.correlation(mean_x, mean_y)
                                   if len(set(mean_y)) > 1 else None),
    }


def plot(points, output, gap, benefit, source_key, xlabel, ylabel):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#69737D',
        'axes.linewidth': 0.7,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    })
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.9), sharex=True)
    fig.subplots_adjust(left=.076, right=.983, top=.92, bottom=.18, wspace=.34, hspace=.43)
    model_groups = [(name, [p for p in points if p['model'] == name]) for name in MODELS]
    model_groups.append(('pooled', points))

    for ax, (model, group) in zip(axes.flat, model_groups):
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#E3E7EB', linewidth=.7)
        if benefit.startswith('benefit_'):
            ax.axhline(0, color='#8B929A', linewidth=.9, zorder=1)
        colors = [MODELS[p['model']][1] for p in group]
        pooled = model == 'pooled'
        ax.scatter([p[gap] for p in group], [p[benefit] for p in group],
                   c=colors, s=15 if pooled else 29, alpha=.38 if pooled else .68,
                   edgecolors='white', linewidths=.3, zorder=2)
        means_x, means_y = zip(*source_means(group, gap, benefit, source_key))
        ax.scatter(means_x, means_y, marker='D', s=48, facecolor='white',
                   edgecolor='#202830', linewidth=1.15, zorder=4)
        summary = summarize(group, gap, benefit, source_key)
        ax.plot([min(means_x), max(means_x)],
                [summary['intercept'] + summary['slope'] * x for x in (min(means_x), max(means_x))],
                color='#202830', linewidth=1.35, linestyle='--', zorder=3)
        label = 'All models' if pooled else MODELS[model][0]
        ax.set_title(label, fontsize=11, fontweight='bold', loc='left', pad=10)
        ax.set_title(f'$r$ = {summary["pearson_r"]:+.2f}   $R^2$ = {summary["r_squared"]:.2f}',
                     fontsize=9, color='#49545E', loc='right', pad=10)
        ax.margins(x=.055, y=.12)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis='both', labelsize=9, length=3, color='#69737D')

    fig.supylabel(ylabel, x=.022, fontsize=12)
    fig.supxlabel(xlabel, y=.103, fontsize=12)
    fig.legend(handles=[
        Line2D([], [], marker='o', linestyle='none', color='#687E90', markersize=6,
               label='Individual train–guide setting'),
        Line2D([], [], marker='D', linestyle='none', markerfacecolor='white',
               markeredgecolor='#202830', color='#202830', markersize=6,
               label='Training-source mean' if source_key == 'train' else 'Guide mean'),
        Line2D([], [], linestyle='--', color='#202830', label='Linear fit'),
    ], loc='lower center', bbox_to_anchor=(.5, .029), frameon=False, ncols=3, fontsize=10)
    fig.savefig(output.with_suffix('.pdf'), bbox_inches='tight', pad_inches=.12)
    fig.savefig(output.with_suffix('.png'), dpi=250, bbox_inches='tight', pad_inches=.12)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sweep-dir', required=True, type=Path)
    parser.add_argument('--output-dir', type=Path, default=PAPER / '_images')
    parser.add_argument('--source-role', choices=['train', 'val'], default='val')
    parser.add_argument('--exclude-clock', action='store_true',
                        help='Exclude the PSM timestamp channel from both train and validation axes')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_key = 'train' if args.source_role == 'train' else 'validation'
    source_label = 'training' if args.source_role == 'train' else 'validation'
    points, sources = read_results(args.sweep_dir, args.source_role)
    if args.exclude_clock:
        points = [p for p in points
                  if not p['train'].startswith('PSM-data:timestamp_(min):')
                  and not p['validation'].startswith('PSM-data:timestamp_(min):')]
        if any(sum(p['model'] == m for p in points) != 49 for m in MODELS):
            raise ValueError('Expected all 49 non-clock settings for each model')
        args.output_dir = args.output_dir / 'no_clock'
        args.output_dir.mkdir(parents=True, exist_ok=True)
    stats = {
        'sources_relative_to_sweep_dir': sources,
        'seed': 0,
        'evaluation': 'final epoch',
        'gap_role': source_label,
        'exclude_clock': args.exclude_clock,
        'benefit_mse': 'random test MSE minus GREATS test MSE',
        'benefit_pct': '100 * (random test MSE minus GREATS test MSE) / random test MSE',
        'interpretation': 'Positive benefit indicates lower GREATS test MSE. Fits are descriptive; source gaps repeat across settings and models.',
        'points': points,
        'statistics': {},
    }
    for gap in ('mmd', 'wasserstein'):
        stats['statistics'][gap] = {}
        for benefit in ('benefit_mse', 'benefit_pct', 'greats_mse', 'random_mse'):
            stats['statistics'][gap][benefit] = {
                model: summarize([p for p in points if p['model'] == model], gap, benefit, source_key)
                for model in MODELS
            }
            stats['statistics'][gap][benefit]['pooled'] = summarize(points, gap, benefit, source_key)

    for gap, xlabel in (
        ('mmd', f'{source_label.title()}-to-test MMD squared'),
        ('wasserstein', f'{source_label.title()}-to-test Wasserstein-2 distance'),
    ):
        outcomes = [
            ('benefit_mse', 'greats_benefit', 'GREATS benefit (random − GREATS test MSE)'),
            ('benefit_pct', 'greats_relative_benefit', 'GREATS relative benefit (%)'),
        ]
        if args.source_role == 'train':
            outcomes.append(('greats_mse', 'greats_test_mse', 'GREATS test MSE (lower is better)'))
            outcomes.append(('random_mse', 'random_test_mse', 'Random-selection test MSE (lower is better)'))
        for benefit, prefix, ylabel in outcomes:
            plot(points, args.output_dir / f'{prefix}_vs_{source_label}_{gap}',
                 gap, benefit, source_key, xlabel, ylabel)

    (args.output_dir / f'greats_benefit_vs_{source_label}_gap_statistics.json').write_text(
        json.dumps(stats, indent=2) + '\n')


if __name__ == '__main__':
    main()
