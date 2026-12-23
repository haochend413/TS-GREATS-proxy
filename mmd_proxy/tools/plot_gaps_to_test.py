#!/usr/bin/env python3
"""Measure every configured train/val split against one common test anchor.

For a grid with N training selectors and M validation selectors, this computes
exactly N + M gap measurements—not N x M. The test selector is materialized as
the common reference, so this is explicitly test-informed post-hoc analysis.
No model is built or trained.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from mmdproxy.config import DEFAULTS, _merge, load_doc
from mmdproxy.distance import bootstrap
from mmdproxy.distance.ranking import exact_mmd2
from mmdproxy.spec import parse_sel, parse_train, sel_name
from select_even_grid import (DEFAULT_DATA_PATH, fit_gamma, held_out_blocks,
                              iter_representations)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--config',
                        help='Experiment config; calculate gaps, save data, plot.')
    source.add_argument('--from_json',
                        help='Saved gaps-to-test JSON; plot only, no calculation.')
    p.add_argument('--even_subset', type=int, default=None,
                   help='With --from_json, keep this many evenly spaced original '
                        'grid positions on each axis and save the subset JSON.')
    p.add_argument('--drop_subset_position', type=int, action='append', default=[],
                   help='Remove this 1-based position from the original even '
                        'subset on both axes; repeat to remove multiple positions.')
    p.add_argument('--data_path', default=DEFAULT_DATA_PATH,
                   help='Absolute CSV directory. Default: repository demos/local_data.')
    p.add_argument('--test', default=None,
                   help='Common anchor, e.g. ETTh1:OT:9:10. Default: study.test.')
    p.add_argument('--output', default=None,
                   help='PNG path. Default: <config>__gaps_to_test.png')
    p.add_argument('--pool', type=int, default=None,
                   help='Windows represented per split; default: distance.pool.')
    p.add_argument('--n_samples', type=int, default=None,
                   help='Windows per bootstrap repeat; default: distance.n_samples.')
    p.add_argument('--repeats', type=int, default=None,
                   help='Independent MMD subsamples; default: distance.repeats.')
    p.add_argument('--exact', action='store_true',
                   help='Use every window within the configured data quotas: '
                        'no extra distance pool or bootstrap. Blockwise MMD.')
    p.add_argument('--device', default='auto',
                   help='Device for --exact: auto, cpu, cuda, cuda:0, etc.')
    p.add_argument('--block_size', type=int, default=512,
                   help='Kernel tile size for --exact. This changes memory/speed, '
                        'not the windows or the result.')
    p.add_argument('--seed', type=int, default=None,
                   help='Default: distance.seed.')
    p.add_argument('--dpi', type=int, default=160)
    p.add_argument('--compact', action='store_true',
                   help='Show just two labeled panels: train-to-test and val-to-test.')
    return p.parse_args()


def axes(doc):
    sweep = doc.get('sweep') or {}
    train_raw = sweep.get('train')
    val_raw = sweep.get('val')
    study = doc.get('study') or {}
    if train_raw is None:
        train_raw = [study.get('train')]
    if val_raw is None:
        val_raw = [study.get('val')]
    trains = []
    for raw in train_raw or []:
        got = parse_train(raw)
        if len(got) != 1:
            raise SystemExit('each plotted training candidate must be one selector; '
                             'mixed training corpora need a separate definition')
        trains.append(got[0])
    vals = [parse_sel(raw, 'val') for raw in (val_raw or [])]
    if not trains or not vals:
        raise SystemExit('config needs sweep.train and sweep.val (or study.train/val)')
    return trains, vals


def check_files(path, selectors):
    missing = sorted({s.data for s in selectors
                      if not os.path.isfile(os.path.join(path, f'{s.data}.csv'))})
    if missing:
        raise SystemExit(f'{len(missing)} required CSV file(s) missing from '
                         f'{path}: {missing[:12]}'
                         + (' ...' if len(missing) > 12 else ''))



def measure(doc, selectors, role, test_rep, held_out, pool, gamma,
            n_samples, repeats, seed, exact=False, device='cpu', block_size=512):
    rows = []
    for index, rep in iter_representations(selectors, role, doc, held_out, pool):
        if exact:
            value = exact_mmd2(rep, test_rep, gamma, device, block_size)
            std = None
        else:
            got = bootstrap(rep, test_rep, gamma, n_samples=n_samples,
                            repeats=repeats, c2st=False, seed=seed,
                            tag=f'{role}-{index}', extra=False)
            if not got or 'mmd2' not in got:
                raise SystemExit(
                    f'could not measure {role} {sel_name(selectors[index])}')
            value = float(got['mmd2']['mean'])
            std = float(got['mmd2']['std'])
        row = {
            'role': role,
            'index': index,
            'candidate': sel_name(selectors[index]),
            'mmd2': value,
            'mmd2_std': std,
            'n_windows': len(rep),
        }
        rows.append(row)
        uncertainty = '' if std is None else f' ± {std:.3g}'
        print(f'  {role:>5} {index + 1:>3}/{len(selectors)}  '
              f'{row["mmd2"]:+.7f}{uncertainty}  n={len(rep):,}  '
              f'{row["candidate"]}', flush=True)
    return rows


def summary(rows):
    values = np.asarray([r['mmd2'] for r in rows], dtype=float)
    return {
        'n': len(rows), 'min': float(values.min()),
        'q10': float(np.quantile(values, .1)),
        'median': float(np.median(values)), 'mean': float(values.mean()),
        'q90': float(np.quantile(values, .9)), 'max': float(values.max()),
    }


def even_subset_rows(rows, size, role):
    """Sample original grid positions, independent of measured test gaps."""
    by_index = {row['index']: row for row in rows}
    if len(by_index) != len(rows) or sorted(by_index) != list(range(len(rows))):
        raise SystemExit(f'{role} rows need unique, contiguous original indices')
    if not 2 <= size <= len(rows):
        raise SystemExit(f'--even_subset must be between 2 and {len(rows)} '
                         f'for {role}')
    positions = np.rint(np.linspace(0, len(rows) - 1, size)).astype(int)
    return [by_index[int(index)] for index in positions]


def _short(text, n=36):
    return text if len(text) <= n else text[:n - 1] + '…'


def plot(train_rows, val_rows, test_name, output, dpi, exact=False,
         compact=False, test_n_windows=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if compact:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharex=True,
                                 layout='constrained')
        for ax, rows, title, color in zip(axes, (train_rows, val_rows),
                                          ('Training', 'Validation'),
                                          ('#4C72B0', '#DD8452')):
            rows = sorted(rows, key=lambda r: r['mmd2'])
            y = np.arange(len(rows))
            values = [r['mmd2'] for r in rows]
            ax.barh(y, values, color=color, height=.6)
            ax.set_yticks(y, [r['candidate'] for r in rows], fontsize=9)
            ax.invert_yaxis()
            counts = sorted({r['n_windows'] for r in rows})
            count_label = (f'{counts[0]:,} windows each' if len(counts) == 1
                           else f'window counts: {counts}')
            ax.set_title(f'{title}: {len(rows)} sources, {count_label}')
            ax.set_xlabel('MMD² to fixed test (smaller = closer)')
            ax.grid(axis='x', alpha=.2)
            for i, value in enumerate(values):
                ax.annotate(f'{value:.4f}', (value, i), xytext=(4, 0),
                            textcoords='offset points', va='center', fontsize=8)
            ax.margins(x=.15)
        count = '' if test_n_windows is None else f' — {test_n_windows} fixed windows'
        fig.suptitle(f'Distribution gaps to {test_name}{count}', fontsize=13)
        os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
        fig.savefig(output, dpi=dpi)
        plt.close(fig)
        return

    all_rows = train_rows + val_rows
    ordered = sorted(all_rows, key=lambda r: r['mmd2'])
    all_values = np.asarray([r['mmd2'] for r in ordered])
    colors = {'train': '#4C72B0', 'val': '#DD8452'}
    markers = {'train': 'o', 'val': 's'}
    q10, med, q90 = np.quantile(all_values, [.1, .5, .9])

    height = max(10.0, min(18.0, .17 * max(len(train_rows), len(val_rows)) + 8))
    fig, axes = plt.subplots(2, 2, figsize=(16, height), layout='constrained')

    ax = axes[0, 0]
    x = np.arange(len(ordered))
    ax.plot(x, all_values, color='#999999', lw=1.0, zorder=1)
    for role in ('train', 'val'):
        keep = [i for i, row in enumerate(ordered) if row['role'] == role]
        ax.scatter(keep, all_values[keep], color=colors[role],
                   marker=markers[role], s=25, label=role, zorder=2)
    ax.set(xlabel=f'Rank among all {len(ordered)} candidates', ylabel='MMD² to test',
           title=f'All train + validation gaps to one common test ({len(ordered)})')
    ax.legend(frameon=False)
    ax.grid(alpha=.2)

    ax = axes[0, 1]
    bins = min(30, max(8, int(np.sqrt(len(ordered)) * 2)))
    lo, hi = float(all_values.min()), float(all_values.max())
    if lo == hi:
        lo, hi = lo - 1e-12, hi + 1e-12
    edges = np.linspace(lo, hi, bins + 1)
    for role, rows in (('train', train_rows), ('val', val_rows)):
        ax.hist([r['mmd2'] for r in rows], bins=edges, alpha=.5,
                color=colors[role], label=f'{role} (n={len(rows)})')
    ax.axvline(med, color='#222222', lw=1.2, label=f'overall median {med:.4g}')
    ax.axvspan(q10, q90, color='#999999', alpha=.12,
               label=f'overall 10–90% {q10:.4g}–{q90:.4g}')
    ax.set(xlabel='MMD² to test', ylabel='Candidate count',
           title='Train and validation distributions on the same scale')
    ax.legend(frameon=False)
    ax.grid(axis='y', alpha=.2)

    def ranking_panel(ax, rows, role):
        got = sorted(rows, key=lambda r: r['mmd2'])
        y = np.arange(len(got))
        values = np.asarray([r['mmd2'] for r in got])
        errors = np.asarray([r['mmd2_std'] or 0.0 for r in got])
        ax.hlines(y, 0, values, color=colors[role], alpha=.35, lw=1)
        ax.errorbar(values, y, xerr=errors, fmt=markers[role], ms=4,
                    color=colors[role], ecolor=colors[role], elinewidth=.7,
                    capsize=1.5)
        ax.set_yticks(y)
        ax.set_yticklabels([_short(r['candidate']) for r in got], fontsize=6.5)
        ax.set_xlabel('Exact MMD² to common test anchor' if exact else
                      'MMD² to common test anchor (mean ± bootstrap std)')
        ax.set_title(f'{role.capitalize()} candidates ranked against test '
                     f'(n={len(got)})')
        ax.grid(axis='x', alpha=.2)

    ranking_panel(axes[1, 0], train_rows, 'train')
    ranking_panel(axes[1, 1], val_rows, 'val')
    fig.suptitle(f'Test-informed diagnostic: every configured train and '
                 f'validation split measured against\n'
                 f'{test_name} — exactly {len(train_rows)} + {len(val_rows)} = '
                 f'{len(ordered)} gaps', fontsize=12)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def main():
    args = parse_args()
    if args.drop_subset_position and args.even_subset is None:
        raise SystemExit('--drop_subset_position requires --even_subset')
    if args.from_json:
        source = os.path.abspath(os.path.expanduser(args.from_json))
        with open(source) as f:
            saved = json.load(f)
        train_rows, val_rows = saved.get('train'), saved.get('val')
        if not isinstance(train_rows, list) or not isinstance(val_rows, list):
            raise SystemExit(
                f'{source} is not a gaps-to-test result: expected train and val lists')
        if not train_rows or not val_rows:
            raise SystemExit(f'{source} has an empty train or val gap list')
        if args.even_subset is not None:
            train_rows = even_subset_rows(train_rows, args.even_subset, 'train')
            val_rows = even_subset_rows(val_rows, args.even_subset, 'val')
            positions = args.drop_subset_position
            if (len(set(positions)) != len(positions) or
                    any(not 1 <= p <= args.even_subset for p in positions) or
                    args.even_subset - len(positions) < 2):
                raise SystemExit('--drop_subset_position values must be unique, '
                                 'within the original even subset, and leave '
                                 'at least two rows')
            for position in sorted(positions, reverse=True):
                del train_rows[position - 1]
                del val_rows[position - 1]
        test_name = saved.get('test', 'common test')
        exact = saved.get('mode') == 'exact'
        default_stem = os.path.splitext(source)[0]
        if args.even_subset is not None:
            size = len(train_rows)
            default_stem += f'__subset_{size}x{size}'
            if args.drop_subset_position:
                default_stem += '_drop' + '-'.join(
                    str(p) for p in sorted(args.drop_subset_position))
        output = os.path.abspath(
            args.output or default_stem + '.png')
        subset_path = os.path.splitext(output)[0] + '.json'
        if args.even_subset is not None and subset_path == source:
            raise SystemExit('subset output would overwrite the source JSON')
        plot(train_rows, val_rows, test_name, output, args.dpi, exact,
             args.compact, saved.get('test_n_windows'))
        if args.even_subset is not None:
            subset = dict(saved)
            subset.update({
                'source_gaps_json': source,
                'subset_rule': ('evenly spaced original grid indices, not '
                                'test-gap rank'),
                'even_subset_size': args.even_subset,
                'drop_subset_positions': sorted(args.drop_subset_position),
                'source_indices': {
                    'train': [row['index'] for row in train_rows],
                    'val': [row['index'] for row in val_rows],
                },
                'counts': {'train': len(train_rows), 'val': len(val_rows),
                           'total': len(train_rows) + len(val_rows)},
                'summary': {'train': summary(train_rows),
                            'val': summary(val_rows),
                            'combined': summary(train_rows + val_rows)},
                'train': train_rows,
                'val': val_rows,
            })
            with open(subset_path, 'w') as f:
                json.dump(subset, f, indent=2)
            print(f'subset data -> {subset_path}', flush=True)
        print(f'loaded {len(train_rows)} train + {len(val_rows)} val gaps '
              f'from {source}\nfigure -> {output}', flush=True)
        return

    if args.even_subset is not None:
        raise SystemExit('--even_subset requires --from_json')

    doc = load_doc(args.config)
    prepared = (doc.get('data') or {}).get('prepared_root')
    if prepared:
        prepared = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(args.config)), prepared))
        doc['data']['prepared_root'] = prepared
    data_path = prepared or os.path.realpath(os.path.abspath(os.path.expanduser(args.data_path)))
    if not prepared and not os.path.isdir(data_path):
        raise SystemExit(f'--data_path is not a directory: {data_path}')
    if not prepared:
        doc.setdefault('data', {})['path'] = data_path
    trains, vals = axes(doc)
    raw_test = args.test or (doc.get('study') or {}).get('test')
    if not raw_test:
        raise SystemExit('config has no study.test; pass --test DATA:CHANNEL:A:B')
    test = parse_sel(raw_test, 'test')
    if not prepared:
        check_files(data_path, trains + vals + [test])

    distance = _merge(DEFAULTS['distance'], doc.get('distance') or {})
    pool = None if args.exact else int(args.pool or distance['pool'])
    n_samples = None if args.exact else int(args.n_samples or
                                             distance['n_samples'])
    repeats = None if args.exact else int(args.repeats or distance['repeats'])
    seed = int(distance['seed'] if args.seed is None else args.seed)
    device = 'cpu'
    if args.exact:
        import torch
        device = ('cuda:0' if args.device == 'auto' and torch.cuda.is_available()
                  else 'cpu' if args.device == 'auto' else args.device)
        parsed_device = torch.device(device)
        if parsed_device.type == 'cuda' and not torch.cuda.is_available():
            raise SystemExit(f'--device {args.device}: CUDA is not available')
        device = str(parsed_device)
    held_out = held_out_blocks(doc, vals)
    gamma, gamma_source = fit_gamma(doc, trains, vals, held_out, seed,
                                    anchor=test)
    _, test_rep = next(iter_representations([test], 'test', doc, held_out, pool))
    mode = (f'exact corpus MMD; train_budget={doc.get("data", {}).get("budget")}; '
            f'val_budget={doc.get("data", {}).get("val_budget")}; '
            f'test_budget={doc.get("data", {}).get("test_budget")}; device={device}; '
            f'kernel block_size={args.block_size}' if args.exact else
            f'pool={pool}, n_samples={n_samples}, repeats={repeats}')
    print(f'data path: {data_path}\ncommon test: {sel_name(test)}\n'
          f'{len(trains)} train + {len(vals)} val = {len(trains) + len(vals)} gaps\n'
          f'gamma={gamma:.8g} ({gamma_source}); {mode}', flush=True)
    train_rows = measure(doc, trains, 'train', test_rep, held_out, pool, gamma,
                         n_samples, repeats, seed, args.exact, device,
                         args.block_size)
    val_rows = measure(doc, vals, 'val', test_rep, held_out, pool, gamma,
                       n_samples, repeats, seed, args.exact, device,
                       args.block_size)

    output = os.path.abspath(args.output or
                             os.path.splitext(args.config)[0] + '__gaps_to_test.png')
    plot(train_rows, val_rows, sel_name(test), output, args.dpi, args.exact,
         args.compact, len(test_rep))
    csv_path = os.path.splitext(output)[0] + '.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'role', 'index', 'candidate', 'test', 'n_windows', 'mmd2',
            'mmd2_std'])
        writer.writeheader()
        for row in train_rows + val_rows:
            writer.writerow(dict(row, test=sel_name(test)))
    json_path = os.path.splitext(output)[0] + '.json'
    with open(json_path, 'w') as f:
        json.dump({
            'warning': ('TEST-INFORMED DIAGNOSTIC: study.test is directly used '
                        'as the common distribution reference.'),
            'config': os.path.abspath(args.config), 'data_path': data_path,
            'test': sel_name(test), 'gamma': gamma,
            'test_n_windows': len(test_rep),
            'data': doc.get('data', {}),
            'gamma_source': gamma_source, 'mode': ('exact' if args.exact else
                                                   'bootstrap'),
            'device': device if args.exact else None,
            'block_size': args.block_size if args.exact else None, 'pool': pool,
            'n_samples': n_samples, 'repeats': repeats, 'seed': seed,
            'counts': {'train': len(train_rows), 'val': len(val_rows),
                       'total': len(train_rows) + len(val_rows)},
            'summary': {'train': summary(train_rows), 'val': summary(val_rows),
                        'combined': summary(train_rows + val_rows)},
            'train': sorted(train_rows, key=lambda r: r['mmd2']),
            'val': sorted(val_rows, key=lambda r: r['mmd2']),
        }, f, indent=2)
    print(f'\nfigure -> {output}\ndata -> {csv_path}\nsummary -> {json_path}',
          flush=True)


if __name__ == '__main__':
    main()
