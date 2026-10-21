#!/usr/bin/env python3
"""Draw only the selected-checkpoint overall Spearman scatter.

This reads existing per-cell ``results.json`` files. It trains nothing, opens no
test dataset, and does not generate the other matrix figures or side panels.

Example:

    python tools/plot_selected_spearman.py \
        --config configs/grid_5x5.json --out_dir results_5x5_diverse
"""

import argparse
import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mmdproxy.config import Config, load_doc
from mmdproxy.experiment import matrix
from mmdproxy.spec import sel_name, slug


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--config', default='configs/grid_5x5.json')
    p.add_argument('--out_dir', default=None,
                   help='Results root used by training. Default: config value/results.')
    p.add_argument('--output', default=None,
                   help='PNG path. Default: <results>/_sweep/figures/'
                        'spearman_selected__<model>.png')
    p.add_argument('--baseline', default='random')
    p.add_argument('--delta_arms', nargs=2, default=None, metavar='ARM',
                   help='Two guided arms. Default: greats mmd_val.')
    p.add_argument('--arms', nargs='+', default=None,
                   help='Arms to read before forming deltas.')
    p.add_argument('--trains', nargs='+', default=None)
    p.add_argument('--vals', nargs='+', default=None)
    p.add_argument('--max_trains', type=int, default=None)
    p.add_argument('--max_vals', type=int, default=None)
    p.add_argument('--dpi', type=int, default=150)
    return p.parse_args()


def representative_config(doc):
    """Resolve output geometry without loading data or constructing a Bundle."""
    cell = copy.deepcopy(doc)
    cell.pop('sweep', None)
    cell.setdefault('study', {})
    sweep = doc.get('sweep') or {}
    if sweep.get('train'):
        cell['study']['train'] = sweep['train'][0]
    if sweep.get('val'):
        cell['study']['val'] = sweep['val'][0]
    return Config(cell)


def main():
    args = parse_args()
    doc = load_doc(args.config)
    if args.out_dir:
        doc['out_dir'] = args.out_dir
    cfg = representative_config(doc)
    summary = 'selected'
    key = matrix.summary_key(summary, cfg.report['metric'])
    pair = list(args.delta_arms or ('greats', 'mmd_val'))
    requested_arms = None
    if args.arms:
        requested_arms = list(dict.fromkeys(
            list(args.arms) + [args.baseline] + pair))
    trains, vals, rows, missing = matrix.read_grid(
        doc, args.trains, args.vals, args.max_trains, args.max_vals, summary)
    table = matrix.tabulate(trains, vals, rows, key, requested_arms)

    baseline = args.baseline
    if baseline not in table:
        raise SystemExit(f'baseline {baseline!r} is not present; have {list(table)}')
    delta = matrix.delta_table(table, baseline)
    absent = [arm for arm in pair if arm not in delta]
    if absent:
        raise SystemExit(f'cannot plot {absent}; delta arms present are '
                         f'{list(delta)}')
    agreement = matrix.delta_agreement(
        delta, pair, trains, vals, table, baseline)
    if not agreement.get('overall'):
        raise SystemExit('not enough completed cells with varying paired gains '
                         'to calculate an overall Spearman correlation')

    root = os.path.join(os.path.dirname(cfg.shared_dir), '_sweep')
    model = str(cfg.model.get('name', 'cats'))
    output = args.output or os.path.join(
        root, 'figures', f'spearman_selected__{slug(model)}.png')
    plot_doc = {
        'model': model,
        'metric': cfg.report['metric'],
        'summary': summary,
        'baseline': baseline,
        'test': sel_name(cfg.test_sel),
        'delta_spearman': agreement,
        '_delta': delta,
    }
    path = matrix.plot_delta_spearman_overall(
        plot_doc, output, pair, dpi=args.dpi)
    overall = agreement['overall']
    split = agreement.get('overall_split_baseline')
    print(f'selected checkpoint: {pair[0]} vs {pair[1]} gains over {baseline}',
          flush=True)
    print(f'  spearman {overall["spearman"]:+.4f}  '
          f'pearson {overall["pearson"]:+.4f}  n={overall["n"]}', flush=True)
    if split:
        print(f'  disjoint-baseline spearman {split["spearman"]:+.4f}  '
              f'n={split["n"]}', flush=True)
    if missing:
        print(f'  note: {len(missing)} grid cell(s) had no selected results',
              flush=True)
    print(f'figure -> {path}', flush=True)


if __name__ == '__main__':
    main()
