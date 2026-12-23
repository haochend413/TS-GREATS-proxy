#!/usr/bin/env python3
"""Plot the configured used samples: training left, validation right, test below.

Each point is one scalar from one saved window (last input value by default),
so the horizontal length equals the actual dataset quota, not raw series length.
No heatmaps, resampling, extra caps, or raw CSV reads.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mmdproxy.config import Config, _merge, load_doc
from mmdproxy.data.prepared import PreparedWindows, data_identity, find_entry, load_manifest
from mmdproxy.experiment.sweep import cells, grid_held_out
from mmdproxy.spec import parse_sel, parse_train, sel_name, train_name
from mmdproxy.distance.ranking import wasserstein2, distances_to_test

POINTS = {
    'last-input': 'last observed input value',
    'first-input': 'first input value',
    'first-target': 'first forecast-target value',
    'last-target': 'last forecast-target value',
}


def load_design(config, data=None):
    config = Path(config).resolve()
    supplied = load_doc(str(config))
    if data is None:
        prepared = (supplied.get('data') or {}).get('prepared_root')
        if not prepared:
            raise ValueError('provide --data, or use a config containing data.prepared_root')
        data = config.parent / prepared
    root = Path(data).resolve()
    manifest = load_manifest(root)
    saved = json.loads((root / manifest['config_file']).read_text())
    doc = _merge(saved, supplied)
    doc['data']['prepared_root'] = str(root)
    doc['data']['held_out'] = grid_held_out(doc)
    grid = cells(doc)
    cfg = Config(grid[0][2])
    if data_identity(cfg) != manifest['data_identity']:
        raise ValueError('config data settings differ from the saved dataset')
    trains, vals, seen_t, seen_v = [], [], set(), set()
    for _, _, cell in grid:
        study = cell['study']
        # Use the same canonical selectors and config order as the experiment.
        t = train_name(parse_train(study['train']))
        v = sel_name(parse_sel(study['val'], 'val'))
        if t not in seen_t:
            trains.append(find_entry(manifest, 'train', t))
            seen_t.add(t)
        if v not in seen_v:
            vals.append(find_entry(manifest, 'val', v))
            seen_v.add(v)
    test = find_entry(manifest, 'test', sel_name(cfg.test_sel))
    return root, manifest, cfg, trains, vals, test


def trace(root, entry, label_len, point):
    dataset = PreparedWindows(root, entry, label_len)
    column = {'last-input': dataset.seq_len-1, 'first-input': 0,
              'first-target': dataset.seq_len, 'last-target': dataset.seq_len+dataset.pred_len-1}[point]
    if dataset.enc_in != 1:
        raise ValueError('this overview expects single-channel datasets')
    return dataset.values[:, column, 0].copy(), column



def draw(root, manifest, cfg, trains, vals, test, output, point='last-input', dpi=160,
         scores=None, rank_by=None):
    count = max(len(trains), len(vals))
    fig = plt.figure(figsize=(17, 2.05*count+2.8), layout='constrained')
    gs = fig.add_gridspec(count+1, 2, height_ratios=[1]*count+[1.15])
    ranking = '' if rank_by is None else f" — sorted by {'MMD²' if rank_by == 'mmd' else 'Wasserstein W₂'} to fixed test, smallest first"
    fig.suptitle('Used training and validation data' + ranking + '\n'
                 f'One point per saved window: {POINTS[point]}', fontsize=15)
    records, samples = [], []

    def panel(ax, entry, role, color, rank=None):
        values, column = trace(root, entry, cfg.data['label_len'], point)
        n = len(values)
        ax.plot(np.arange(1, n+1), values, color=color, linewidth=.65)
        ax.set_xlim(1, max(n, 2))
        ticks = sorted(set([1, *[int(n*f) for f in (.25, .5, .75) if int(n*f) >= 1], n]))
        ax.set_xticks(ticks)
        ax.set_ylabel('Value', fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=.18, linewidth=.5)
        distance = None if scores is None or role == 'test' else scores[(role, entry['selector'])][rank_by]
        note = '' if distance is None else f"  |  {'MMD²' if rank_by == 'mmd' else 'W₂'}={distance:.5g}"
        ax.set_title(f"{entry['selector']}  |  {n:,} used windows" + note, loc='left', fontsize=9)
        records.append({'role': role, 'selector': entry['selector'], 'n_windows': n,
                        'window_step': column, 'point': point, 'source_file': entry['file'],
                        'rank_in_column': rank, 'distance_to_test': distance})
        samples.extend({'role': role, 'selector': entry['selector'], 'used_window': i+1,
                        'value': float(value)} for i, value in enumerate(values))

    for i in range(count):
        for col, entries, role, color in [(0, trains, 'train', '#4477AA'),
                                           (1, vals, 'val', '#EE7733')]:
            ax = fig.add_subplot(gs[i, col])
            if i < len(entries):
                panel(ax, entries[i], role, color, i+1 if rank_by else None)
                if i == count-1:
                    ax.set_xlabel('Used training window' if col == 0 else 'Used validation window', fontsize=9)
            else:
                ax.set_axis_off()
    test_ax = fig.add_subplot(gs[count, :])
    panel(test_ax, test, 'test', '#228833')
    test_ax.set_title(f"Fixed test — {test['selector']}  |  {test['n_windows']:,} used windows", loc='left', fontsize=10)
    test_ax.set_xlabel('Used test window', fontsize=9)
    fig.supxlabel('Left: training   ·   Right: validation   ·   Bottom: fixed test\n'
                  'Values use the experiment’s scaling. Window order is the saved dataset order; no unused windows are shown.', fontsize=10)
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi)
    plt.close(fig)
    with output.with_suffix('.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['role', 'selector', 'used_window', 'value'])
        writer.writeheader()
        writer.writerows(samples)
    output.with_suffix('.json').write_text(json.dumps({
        'dataset_id': manifest['dataset_id'], 'data_root': str(root),
        'point_definition': POINTS[point], 'scaling': cfg.data['scale'],
        'rank_by': rank_by, 'representation': cfg.distance['repr'], 'on': cfg.distance['on'],
        'gamma': cfg.distance.get('gamma') or manifest['gamma'],
        'distance_definition': ('unbiased RBF MMD squared over all used windows' if rank_by == 'mmd' else
                                'exact uniform empirical W2 with squared Euclidean ground cost' if rank_by == 'wasserstein' else None),
        'layout': {'train_column': 0, 'validation_column': 1, 'test_bottom': True},
        'panels': records}, indent=2)+'\n')
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--data', type=Path, help='Override the prepared data directory')
    parser.add_argument('--output', type=Path, help='Default: <prepared data>/used_data.png')
    parser.add_argument('--point', choices=POINTS, default='last-input',
                        help='One value per saved sample; default is the last observed input value')
    parser.add_argument('--dpi', type=int, default=160)
    parser.add_argument('--sort-by', nargs='+', choices=['mmd', 'wasserstein', 'config'],
                        default=['mmd', 'wasserstein'], help='Default: create both distance-ranked figures')
    parser.add_argument('--max-cost-mb', type=float, default=512, help='Cost-array memory guard for exact Wasserstein')
    parser.add_argument('--device', default='cpu', help='Torch device for blockwise exact MMD')
    parser.add_argument('--block-size', type=int, default=512)
    args = parser.parse_args(argv)
    root, manifest, cfg, trains, vals, test = load_design(args.config, args.data)
    if not np.isfinite(args.max_cost_mb) or args.max_cost_mb <= 0 or args.block_size < 1:
        parser.error('max-cost-mb and block-size must be positive')
    metrics = list(dict.fromkeys(args.sort_by))
    if 'config' in metrics and len(metrics) != 1:
        parser.error('--sort-by config must be used alone')
    output = (args.output or root/'used_data.png').resolve()
    scores = {} if metrics == ['config'] else distances_to_test(
        root, manifest, cfg, trains, vals, test, metrics, args.max_cost_mb, args.device, args.block_size)
    for metric in metrics:
        ordered_t, ordered_v = trains, vals
        destination = output
        if metric != 'config':
            key = lambda role: lambda e: (scores[(role, e['selector'])][metric], e['selector'])
            ordered_t, ordered_v = sorted(trains, key=key('train')), sorted(vals, key=key('val'))
            destination = output.with_name(output.stem+'_'+metric+output.suffix)
        draw(root, manifest, cfg, ordered_t, ordered_v, test, destination, args.point, args.dpi,
             scores if metric != 'config' else None, metric if metric != 'config' else None)
        print(f'Figure: {destination}', flush=True)
    if scores:
        distance_path = output.with_name(output.stem+'_distances.csv')
        distance_path.parent.mkdir(parents=True, exist_ok=True)
        with distance_path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['role', 'selector', 'n_windows', 'rank_mmd', 'rank_wasserstein', *metrics])
            writer.writeheader()
            for role, entries in [('train', trains), ('val', vals)]:
                ranks = {metric: {e['selector']: i+1 for i,e in enumerate(sorted(entries, key=lambda e: (scores[(role,e['selector'])][metric], e['selector'])))} for metric in metrics}
                for e in entries:
                    writer.writerow({'role': role, 'selector': e['selector'], 'n_windows': e['n_windows'],
                                     'rank_mmd': ranks.get('mmd', {}).get(e['selector']),
                                     'rank_wasserstein': ranks.get('wasserstein', {}).get(e['selector']),
                                     **scores[(role, e['selector'])]})
        print(f'Distance rankings: {distance_path}')


if __name__ == '__main__':
    main()
