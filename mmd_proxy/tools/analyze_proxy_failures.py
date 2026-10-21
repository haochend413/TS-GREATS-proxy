#!/usr/bin/env python3
"""Find proxy successes/failures and plot their complete source timelines.

This is a post-hoc diagnostic: it reads already-written test metrics to rank
cells, then opens the raw train/validation/test series only for the selected
examples. It never trains, selects a checkpoint, or changes experiment files.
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
from mmdproxy.data.series import load_series
from mmdproxy.experiment import io, sweep
from mmdproxy.spec import resolve_span


ROLE_COLORS = {'train': '#4C72B0', 'validation': '#DD8452', 'test': '#C44E52'}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--config', default='configs/grid_5x5.json')
    p.add_argument('--out_dir', default=None,
                   help='Results root used by the completed sweep.')
    p.add_argument('--output_dir', default=None,
                   help='Default: <results>/_sweep/failure_analysis')
    p.add_argument('--summary', choices=('selected', 'last'), default='selected')
    p.add_argument('--metric', default=None,
                   help='Default: report.metric from the config.')
    p.add_argument('--baseline', default='random')
    p.add_argument('--proxy', default='mmd_val')
    p.add_argument('--target', default='greats')
    p.add_argument('--n_good', type=int, default=3)
    p.add_argument('--n_bad', type=int, default=3)
    p.add_argument('--dpi', type=int, default=160)
    return p.parse_args()


def _with_grid_holdout(cell, held_out):
    cell = copy.deepcopy(cell)
    cell.setdefault('data', {})['held_out'] = held_out
    return cell


def _values_by_seed(runs, arm, key):
    out = {}
    for run in runs:
        if run.get('arm') != arm:
            continue
        value = (run.get('summary') or {}).get(key)
        if value is not None and np.isfinite(value):
            out[int(run.get('seed', 0))] = float(value)
    return out


def _paired_cell(runs, baseline, proxy, target, key):
    values = {arm: _values_by_seed(runs, arm, key)
              for arm in (baseline, proxy, target)}
    seeds = sorted(set(values[baseline]) & set(values[proxy]) & set(values[target]))
    if not seeds:
        return None
    b = np.asarray([values[baseline][s] for s in seeds], dtype=float)
    p = np.asarray([values[proxy][s] for s in seeds], dtype=float)
    t = np.asarray([values[target][s] for s in seeds], dtype=float)
    ok = np.isfinite(b) & np.isfinite(p) & np.isfinite(t) & (b != 0)
    if not ok.any():
        return None
    b, p, t = b[ok], p[ok], t[ok]
    proxy_gains = (b - p) / b * 100.0
    target_gains = (b - t) / b * 100.0
    pg, tg = float(proxy_gains.mean()), float(target_gains.mean())
    pd, td = float((p - b).mean()), float((t - b).mean())
    return {
        'seeds': [s for s, keep in zip(seeds, ok) if keep],
        'n_seeds': int(ok.sum()),
        f'{baseline}_test': float(b.mean()),
        f'{proxy}_test': float(p.mean()),
        f'{target}_test': float(t.mean()),
        'proxy_gain_pct': pg,
        'target_gain_pct': tg,
        'proxy_delta': pd,
        'target_delta': td,
        'absolute_delta_error': abs(pd - td),
        'sign_agree': bool(np.sign(pd) == np.sign(td)),
    }


def read_cells(doc, summary, metric, baseline, proxy, target):
    artifact = 'results.json' if summary == 'selected' else 'results_last.json'
    key = f'{summary}_test_{metric}'
    held_out = sweep.grid_held_out(doc)
    rows, missing = [], []
    for index, name, raw_cell in sweep.cells(doc):
        cell = _with_grid_holdout(raw_cell, held_out)
        cfg = Config(cell)
        result = io.read(cfg.out_dir, artifact)
        paired = _paired_cell((result or {}).get('runs', []), baseline, proxy,
                              target, key)
        if paired is None:
            missing.append({'cell': index, 'name': name,
                            'why': f'no common-seed {baseline}/{proxy}/{target} '
                                   f'{key} in {io.path(cfg.out_dir, artifact)}'})
            continue
        gap = io.read(cfg.shared_dir, 'gap.json') or {}
        gap_value = (((gap.get('distances') or {}).get('corpus_to_val') or {})
                     .get((cfg.distance or {}).get('metric', 'mmd2')) or {}).get('mean')
        train, _, val = name.partition(' | val ')
        rows.append(dict(paired, cell=index, name=name, train=train, val=val,
                         result_dir=cfg.out_dir,
                         corpus_to_val_gap=(float(gap_value)
                                            if gap_value is not None else None),
                         _cell=cell))
    if not rows:
        raise SystemExit(f'no completed cells with common-seed {baseline}, {proxy}, '
                         f'and {target} {key}; check --out_dir and --summary')
    return rows, missing


def choose_cases(rows, n_good, n_bad):
    agree = sorted((r for r in rows if r['sign_agree']),
                   key=lambda r: (r['absolute_delta_error'], r['cell']))
    remaining = sorted(rows, key=lambda r: (r['absolute_delta_error'], r['cell']))
    good = (agree + [r for r in remaining if r not in agree])[:max(0, n_good)]
    used = {r['cell'] for r in good}
    bad_pool = sorted((r for r in rows if r['cell'] not in used),
                      key=lambda r: (r['sign_agree'],
                                     -r['absolute_delta_error'], r['cell']))
    return good, bad_pool[:max(0, n_bad)]


def _rank(a):
    order = np.argsort(a, kind='mergesort')
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(len(a), dtype=float)
    # Give ties their mean rank.
    for value in np.unique(a):
        mask = a == value
        ranks[mask] = ranks[mask].mean()
    return ranks


def _correlation(a, b):
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def plot_scatter(rows, good, bad, path, proxy, target, dpi):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    x = np.asarray([r['target_delta'] for r in rows])
    y = np.asarray([r['proxy_delta'] for r in rows])
    lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
    pad = max((hi - lo) * .06, .25)
    fig, ax = plt.subplots(figsize=(8.2, 7.1), layout='constrained')
    ax.scatter(x, y, s=30, color='#8C8C8C', alpha=.65, label='other cells')
    for cases, color, marker, label in ((good, '#55A868', 'o', 'best predicted'),
                                         (bad, '#C44E52', 'X', 'worst predicted')):
        ax.scatter([r['target_delta'] for r in cases],
                   [r['proxy_delta'] for r in cases], s=90, color=color,
                   marker=marker, edgecolor='white', linewidth=.7, label=label,
                   zorder=4)
        for r in cases:
            ax.annotate(str(r['cell']), (r['target_delta'], r['proxy_delta']),
                        xytext=(5, 4), textcoords='offset points', fontsize=8)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], '--', color='#333333',
            lw=1.1, label='perfect proxy')
    ax.axhline(0, color='#BBBBBB', lw=.8)
    ax.axvline(0, color='#BBBBBB', lw=.8)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect('equal', adjustable='box')
    pearson = _correlation(x, y)
    spearman = _correlation(_rank(x), _rank(y))
    corr = (f'Pearson={pearson:.3f}, Spearman={spearman:.3f}'
            if pearson is not None and spearman is not None else 'correlation undefined')
    ax.set_title(f'Where {proxy} predicts {target} well—and where it fails\n'
                 f'{len(rows)} cells, {corr}')
    ax.set_xlabel(f'{target} − random test MSE  (negative = improved)')
    ax.set_ylabel(f'{proxy} − random test MSE  (negative = improved)')
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return {'pearson': pearson, 'spearman': spearman}


def _block_roles(cfg):
    """Map (dataset, channel) to the complete series and its role spans."""
    lanes = {}
    evaluated = {str(k): set(v) for k, v in (cfg.data.get('held_out') or {}).items()}
    for sel, role in ((cfg.val_sel, 'validation'), (cfg.test_sel, 'test')):
        a, b = resolve_span(sel, cfg.data['n_blocks'], role)
        evaluated.setdefault(sel.data, set()).update(range(a, b))
    for sel in cfg.train_sels:
        a, b = resolve_span(sel, cfg.data['n_blocks'], 'train')
        blocks = list(range(a, b))
        if cfg.data['overlap'] != 'allow':
            blocks = [i for i in blocks if i not in evaluated.get(sel.data, set())]
        lane = lanes.setdefault((sel.data, str(sel.channel)), [])
        lane.append(('train', blocks))
    for sel, role in ((cfg.val_sel, 'validation'), (cfg.test_sel, 'test')):
        a, b = resolve_span(sel, cfg.data['n_blocks'], role)
        lane = lanes.setdefault((sel.data, str(sel.channel)), [])
        lane.append((role, list(range(a, b))))
    return lanes


def _contiguous(blocks):
    if not blocks:
        return []
    spans, start, last = [], blocks[0], blocks[0]
    for block in blocks[1:]:
        if block != last + 1:
            spans.append((start, last + 1))
            start = block
        last = block
    spans.append((start, last + 1))
    return spans


def plot_timeline(row, kind, ordinal, output_dir, proxy, target, dpi):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    cfg = Config(row['_cell'])
    lanes = _block_roles(cfg)
    fig, axes = plt.subplots(len(lanes), 1, squeeze=False,
                             figsize=(15, max(3.7, 2.7 * len(lanes))),
                             layout='constrained')
    for ax, ((data, channel), roles) in zip(axes[:, 0], lanes.items()):
        ser = load_series(data, channel, cfg.data['path'], cfg.data['cache_dir'],
                          n_blocks=cfg.data['n_blocks'], scale=False)
        y = ser['raw'][:, 0]
        dates = ser['dates']
        x = dates if dates is not None and len(dates) == len(y) else np.arange(len(y))
        ax.plot(x, y, color='#333333', lw=.55, alpha=.9, rasterized=True)
        for role, blocks in roles:
            for a, b in _contiguous(sorted(set(blocks))):
                left, right = ser['blocks'][a][0], ser['blocks'][b - 1][1] - 1
                ax.axvspan(x[left], x[right], color=ROLE_COLORS[role], alpha=.19,
                           lw=0)
        for start, _ in ser['blocks'][1:]:
            ax.axvline(x[start], color='#999999', lw=.35, alpha=.32)
        labels = ', '.join(sorted({r for r, _ in roles}))
        ax.set_title(f'{data}:{ser["col"]}  ({labels}; all {len(y):,} samples)',
                     loc='left', fontsize=9)
        ax.set_ylabel('raw value')
        ax.grid(axis='y', alpha=.15)
        if dates is not None:
            locator = mdates.AutoDateLocator(minticks=4, maxticks=10)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        else:
            ax.set_xlabel('sample index')
    handles = [Patch(facecolor=c, alpha=.28, label=r)
               for r, c in ROLE_COLORS.items()]
    fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(.99, .99),
               frameon=False, ncol=3)
    fig.suptitle(f'{kind.upper()} proxy case #{ordinal}: cell {row["cell"]}\n'
                 f'{row["name"]}\n'
                 f'{target}−random={row["target_delta"]:+.4g}, '
                 f'{proxy}−random={row["proxy_delta"]:+.4g}, '
                 f'error={row["absolute_delta_error"]:.4g}, '
                 f'sign agreement={row["sign_agree"]}', fontsize=11)
    path = os.path.join(output_dir,
                        f'{kind}_{ordinal:02d}__cell_{row["cell"]:03d}.png')
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return path


def _public(row):
    return {k: v for k, v in row.items() if not k.startswith('_')}


def main():
    args = parse_args()
    doc = load_doc(args.config)
    if args.out_dir:
        doc['out_dir'] = args.out_dir
    # Resolve the default destination from any ordinary cell.
    held_out = sweep.grid_held_out(doc)
    first = _with_grid_holdout(sweep.cells(doc)[0][2], held_out)
    first_cfg = Config(first)
    metric = args.metric or first_cfg.report.get('metric', 'mse')
    root = os.path.join(os.path.dirname(first_cfg.shared_dir), '_sweep')
    output_dir = os.path.abspath(args.output_dir or
                                 os.path.join(root, 'failure_analysis'))
    os.makedirs(output_dir, exist_ok=True)

    rows, missing = read_cells(doc, args.summary, metric, args.baseline,
                               args.proxy, args.target)
    good, bad = choose_cases(rows, args.n_good, args.n_bad)
    scatter_path = os.path.join(output_dir, 'proxy_failure_scatter.png')
    correlations = plot_scatter(rows, good, bad, scatter_path, args.proxy,
                                args.target, args.dpi)
    timeline_paths = {}
    for kind, cases in (('good', good), ('bad', bad)):
        for ordinal, row in enumerate(cases, 1):
            path = plot_timeline(row, kind, ordinal, output_dir, args.proxy,
                                 args.target, args.dpi)
            timeline_paths[str(row['cell'])] = path

    csv_path = os.path.join(output_dir, 'proxy_failure_ranking.csv')
    fields = [k for k in _public(rows[0]) if k not in ('seeds',)]
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: r['absolute_delta_error']):
            got = _public(row)
            got.pop('seeds', None)
            writer.writerow(got)
    json_path = os.path.join(output_dir, 'proxy_failure_analysis.json')
    with open(json_path, 'w') as f:
        json.dump({
            'definition': ('Per cell and common seed: arm minus baseline test '
                           f'MSE, matching the selected Spearman plot. Failure '
                           f'error is the absolute difference between the '
                           f'{args.proxy} and {args.target} deltas.'),
            'posthoc_warning': ('This diagnostic reads stored holdout metrics and '
                                'opens raw test series only to draw selected '
                                'timelines. Do not use its case ranking to tune '
                                'the primary experiment.'),
            'config': os.path.abspath(args.config), 'summary': args.summary,
            'metric': metric, 'baseline': args.baseline, 'proxy': args.proxy,
            'target': args.target, 'correlations': correlations,
            'good_cells': [r['cell'] for r in good],
            'bad_cells': [r['cell'] for r in bad],
            'timeline_paths': timeline_paths, 'missing': missing,
            'rows': [_public(r) for r in rows],
        }, f, indent=2)

    print(f'{len(rows)} completed comparable cells; {len(missing)} missing', flush=True)
    print('good: ' + ', '.join(f'{r["cell"]} ({r["absolute_delta_error"]:.4g})'
                               for r in good), flush=True)
    print('bad:  ' + ', '.join(f'{r["cell"]} ({r["absolute_delta_error"]:.4g})'
                               for r in bad), flush=True)
    print(f'scatter -> {scatter_path}\ntimelines -> {output_dir}\n'
          f'ranking -> {csv_path}\nsummary -> {json_path}', flush=True)


if __name__ == '__main__':
    main()
