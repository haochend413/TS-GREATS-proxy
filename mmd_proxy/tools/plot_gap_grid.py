#!/usr/bin/env python3
"""Visualize train-to-validation gaps and sweep completeness separately.

Reads existing ``gap.json`` files only. A matrix figure shows which cells exist
and their gaps; a second figure shows the completed-cell distribution and
train/validation marginals without squeezing four plots onto one canvas. Test
is never loaded.
"""

import argparse
import copy
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mmdproxy.config import Config, load_doc
from mmdproxy.experiment import io, sweep
from mmdproxy.spec import parse_sel, parse_train, sel_name, slug


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--config', default='configs/grid_5x5.json')
    p.add_argument('--out_dir', default=None,
                   help='Results root used by the sweep.')
    p.add_argument('--metric', default=None,
                   help='Distance metric. Default: distance.metric from config.')
    p.add_argument('--output', default=None,
                   help='PNG path. Default: <results>/_sweep/figures/gap_grid.png')
    p.add_argument('--dpi', type=int, default=160)
    p.add_argument('--annotate', action='store_true',
                   help='Write values in heatmap cells (automatic for <= 10x10).')
    return p.parse_args()


def _axis(doc, key):
    values = (doc.get('sweep') or {}).get(key)
    if values:
        return list(values)
    value = (doc.get('study') or {}).get(key)
    return [value] if value else []


def _short(label, limit=34):
    return label if len(label) <= limit else label[:limit - 1] + '…'


def representative_config(doc):
    cell = copy.deepcopy(doc)
    cell.pop('sweep', None)
    cell.setdefault('study', {})
    trains, vals = _axis(doc, 'train'), _axis(doc, 'val')
    if trains:
        cell['study']['train'] = trains[0]
    if vals:
        cell['study']['val'] = vals[0]
    return Config(cell)


def read_grid(doc, metric):
    train_specs, val_specs = _axis(doc, 'train'), _axis(doc, 'val')
    train_names = ['+'.join(sel_name(x) for x in parse_train(s))
                   for s in train_specs]
    val_names = [sel_name(parse_sel(s, 'val')) for s in val_specs]
    values = np.full((len(train_names), len(val_names)), np.nan)
    spreads = np.full_like(values, np.nan)
    missing = []
    for cell_index, name, cell in sweep.cells(doc):
        i, j = divmod(cell_index, len(val_specs))
        cfg = Config(cell)
        gap = io.read(cfg.shared_dir, 'gap.json')
        got = (((gap or {}).get('distances') or {}).get('corpus_to_val') or {}) \
            .get(metric)
        if not got or got.get('mean') is None:
            missing.append({'cell': cell_index, 'name': name,
                            'path': io.path(cfg.shared_dir, 'gap.json')})
            continue
        values[i, j] = float(got['mean'])
        spreads[i, j] = float(got.get('std', np.nan))
    return train_names, val_names, values, spreads, missing


def plot(train_names, val_names, values, output, metric, dpi, annotate=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    finite = values[np.isfinite(values)]
    if not len(finite):
        raise SystemExit('no completed gap values to plot')
    nt, nv = values.shape
    total, complete = int(values.size), int(len(finite))
    pct = complete / total * 100.0
    cmap = copy.copy(plt.get_cmap('viridis'))
    cmap.set_bad('#D9D9D9')

    # Figure 1: the matrix alone. Missing cells are deliberately visible and
    # cannot be mistaken for zero distance or unused whitespace.
    width = max(10.0, min(18.0, 0.36 * nv + 5.0))
    height = max(8.0, min(18.0, 0.34 * nt + 4.5))
    fig, ax = plt.subplots(figsize=(width, height), layout='constrained')
    image = ax.imshow(np.ma.masked_invalid(values), aspect='auto',
                      interpolation='nearest', cmap=cmap,
                      vmin=float(finite.min()), vmax=float(finite.max()))
    ax.set_xticks(np.arange(nv))
    ax.set_yticks(np.arange(nt))
    ax.set_xticklabels([_short(v) for v in val_names], rotation=90,
                       fontsize=6.5)
    ax.set_yticklabels([_short(t) for t in train_names], fontsize=6.5)
    ax.set_xlabel('Validation dataset / channel')
    ax.set_ylabel('Training dataset / channel')
    state = ('COMPLETE' if complete == total else
             f'PARTIAL: {complete}/{total} cells ({pct:.1f}%)')
    ax.set_title(f'Pairwise train → validation distribution gaps ({metric}); '
                 'not test-relative\n'
                 f'{state}; gray cells have no gap.json yet')
    cb = fig.colorbar(image, ax=ax, shrink=.82, pad=.02)
    cb.set_label(f'{metric} (linear scale; full observed range)')
    if annotate or (nt <= 10 and nv <= 10):
        threshold = (float(finite.min()) + float(finite.max())) / 2.0
        for i in range(nt):
            for j in range(nv):
                if np.isfinite(values[i, j]):
                    color = 'white' if values[i, j] < threshold else 'black'
                    ax.text(j, i, f'{values[i, j]:.2g}', ha='center', va='center',
                            fontsize=6.5, color=color)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    # Figure 2: readable diagnostics. Sorting is appropriate here because this
    # figure asks about coverage, while the heatmap preserves grid identity.
    def nanmedian(a, axis):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.nanmedian(a, axis=axis)

    row_median = nanmedian(values, 1)
    col_median = nanmedian(values, 0)
    row_n = np.isfinite(values).sum(axis=1)
    col_n = np.isfinite(values).sum(axis=0)
    q10, q25, q50, q75, q90 = np.quantile(finite, [.1, .25, .5, .75, .9])
    distribution_output = os.path.splitext(output)[0] + '__distribution.png'
    fig, axes = plt.subplots(2, 2, figsize=(16, 13), layout='constrained')

    ordered = np.sort(finite)
    percentile = (np.arange(len(ordered)) + .5) / len(ordered) * 100.0
    axes[0, 0].plot(percentile, ordered, color='#4C72B0', lw=2)
    for q, label in ((q10, '10%'), (q50, 'median'), (q90, '90%')):
        axes[0, 0].axhline(q, color='#666666', ls='--', lw=.8)
        axes[0, 0].text(99, q, f' {label}: {q:.4g}', va='bottom', ha='right',
                        fontsize=8)
    axes[0, 0].set(xlabel='Percentile of completed train–validation pairs',
                   ylabel=metric,
                   title='Every available pairwise train ↔ validation gap, sorted')
    axes[0, 0].grid(alpha=.2)

    bins = min(35, max(8, int(np.sqrt(len(finite)))))
    axes[0, 1].hist(finite, bins=bins, color='#4C72B0', alpha=.85)
    axes[0, 1].axvline(q50, color='#222222', lw=1.2, label=f'median {q50:.4g}')
    axes[0, 1].axvspan(q10, q90, color='#DD8452', alpha=.16,
                       label=f'10–90%: {q10:.4g}–{q90:.4g}')
    axes[0, 1].set(xlabel=metric, ylabel='Train–validation pair count',
                   title='Distribution of pairwise train ↔ validation gaps')
    axes[0, 1].legend(frameon=False)
    axes[0, 1].grid(axis='y', alpha=.2)

    def marginal(ax, medians, counts, names, denominator, title, color):
        keep = np.flatnonzero(np.isfinite(medians))
        order = keep[np.argsort(medians[keep])]
        y = np.arange(len(order))
        ax.hlines(y, 0, medians[order], color=color, alpha=.45, lw=1)
        ax.scatter(medians[order], y, color=color, s=25)
        ax.set_yticks(y)
        ax.set_yticklabels([f'{_short(names[i], 29)}  [{counts[i]}/{denominator}]'
                            for i in order], fontsize=6.5)
        ax.set_xlabel(f'Median pairwise {metric}')
        ax.set_title(title)
        ax.grid(axis='x', alpha=.2)
        missing_axes = int(np.sum(counts == 0))
        if missing_axes:
            ax.text(.99, .01, f'{missing_axes} datasets have 0 completed cells',
                    transform=ax.transAxes, ha='right', va='bottom', fontsize=8,
                    color='#A33A3A')

    marginal(axes[1, 0], row_median, row_n, train_names, nv,
             'Each train dataset: median gap to all available validation datasets\n'
             '[count = validation counterparts]',
             '#4C72B0')
    marginal(axes[1, 1], col_median, col_n, val_names, nt,
             'Each validation dataset: median gap from all available train datasets\n'
             '[count = training counterparts]',
             '#DD8452')
    fig.suptitle(
        f'Pairwise train ↔ validation MMD² — NOT distance to one common test '
        f'target\n{complete}/{total} pairs available ({pct:.1f}%); each cell '
        'compares its row train split with its column validation split', fontsize=12)
    fig.savefig(distribution_output, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return {
        'n_train': nt, 'n_val': nv, 'n_complete': int(len(finite)),
        'n_total': total, 'completion_pct': pct,
        'min': float(finite.min()), 'max': float(finite.max()),
        'mean': float(finite.mean()), 'std': float(finite.std()),
        'quantiles': {str(q): float(np.quantile(finite, q))
                      for q in (.0, .1, .25, .5, .75, .9, 1.0)},
        'row_medians': row_median.tolist(), 'column_medians': col_median.tolist(),
        'row_counts': row_n.tolist(), 'column_counts': col_n.tolist(),
        'distribution_figure': distribution_output,
    }


def main():
    args = parse_args()
    doc = load_doc(args.config)
    if args.out_dir:
        doc['out_dir'] = args.out_dir
    cfg = representative_config(doc)
    metric = args.metric or cfg.distance.get('metric', 'mmd2')
    trains, vals, values, spreads, missing = read_grid(doc, metric)
    root = os.path.join(os.path.dirname(cfg.shared_dir), '_sweep')
    output = os.path.abspath(args.output or os.path.join(
        root, 'figures', f'gap_grid__{slug(metric)}.png'))
    summary = plot(trains, vals, values, output, metric, args.dpi, args.annotate)

    csv_path = os.path.splitext(output)[0] + '.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['train', 'validation', metric, f'{metric}_std'])
        for i, train in enumerate(trains):
            for j, val in enumerate(vals):
                writer.writerow([train, val, values[i, j], spreads[i, j]])
    json_path = os.path.splitext(output)[0] + '.json'
    with open(json_path, 'w') as f:
        json.dump(dict(summary, metric=metric, missing=missing,
                       train_names=trains, val_names=vals), f, indent=2)

    print(f'{len(trains)} train × {len(vals)} val; '
          f'{summary["n_complete"]}/{summary["n_total"]} completed gaps '
          f'({summary["completion_pct"]:.1f}%)', flush=True)
    print(f'{metric}: min={summary["min"]:.6g}  '
          f'median={summary["quantiles"]["0.5"]:.6g}  '
          f'max={summary["max"]:.6g}', flush=True)
    if missing:
        print(f'warning: {len(missing)} cells have no gap result', flush=True)
    print(f'heatmap -> {output}\ndistribution -> '
          f'{summary["distribution_figure"]}\ndata -> {csv_path}\n'
          f'summary -> {json_path}',
          flush=True)


if __name__ == '__main__':
    main()
