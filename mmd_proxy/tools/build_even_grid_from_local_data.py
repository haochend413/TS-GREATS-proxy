#!/usr/bin/env python3
"""Build a 30x30 test-ranked grid from every usable local-data channel.

The pipeline is deliberately literal:
  1. screen every channel in every CSV under ``local_data``;
  2. cut each survivor into a train span and a validation span;
  3. measure both spans against one common test anchor;
  4. choose train and validation candidates nearest evenly spaced MMD targets;
  5. write a self-contained sweep JSON plus complete rankings and a figure.

Because the test anchor determines membership, the resulting grid is explicitly
test-informed. It is descriptive for that target, not an untouched-test study.
"""

import argparse
import copy
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from mmdproxy.config import DEFAULTS, _merge, load_doc
from mmdproxy.distance import mmd2
from mmdproxy.spec import parse_sel, sel_name
from make_study import screen
from select_even_grid import (DEFAULT_DATA_PATH, fit_gamma, held_out_blocks,
                              iter_representations, plot_anchor_rankings,
                              select_even_values, selector_json,
                              spacing_summary)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--config', default='configs/wide_gap.json',
                   help='Template for data geometry, model, and training settings.')
    p.add_argument('--data_path', default=DEFAULT_DATA_PATH,
                   help='Directory containing all candidate CSV files.')
    p.add_argument('--output', default='configs/grid_30x30_all_channels.json')
    p.add_argument('--test', default=None,
                   help='Common anchor. Default: template study.test.')
    p.add_argument('--train_span', default='0:8')
    p.add_argument('--val_span', default='8:9')
    p.add_argument('--n_train', type=int, default=30)
    p.add_argument('--n_val', type=int, default=30)
    p.add_argument('--windows', type=int, default=500,
                   help='Evenly spaced windows per candidate and test distribution.')
    p.add_argument('--device', default='auto',
                   help='auto, cpu, cuda, cuda:0, etc. CUDA accelerates MMD kernels.')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--exclude', nargs='*', default=['_test', '_label'],
                   help='Dataset-name substrings to exclude.')
    p.add_argument('--max_nan', type=float, default=0.0)
    p.add_argument('--min_std', type=float, default=1e-6)
    return p.parse_args()


def enumerate_channels(doc, data_path, train_span, val_span, exclude,
                       max_nan, min_std):
    geom = _merge(DEFAULTS['data'], doc.get('data') or {})
    names = sorted(name[:-4] for name in os.listdir(data_path)
                   if name.endswith('.csv'))
    names = [name for name in names
             if not any(token in name for token in (exclude or []))]
    trains, vals, rejected = [], [], {}
    for number, name in enumerate(names, 1):
        path = os.path.join(data_path, f'{name}.csv')
        channels, why = screen(
            path, name, geom['n_blocks'], geom['seq_len'], geom['pred_len'],
            geom['budget'], max_nan, min_std)
        if why:
            rejected[name] = why
            print(f'  scan {number:>3}/{len(names)}  {name}: rejected — {why}',
                  flush=True)
            continue
        for channel in channels:
            trains.append(parse_sel([name, str(channel), train_span], 'train'))
            vals.append(parse_sel([name, str(channel), val_span], 'val'))
        print(f'  scan {number:>3}/{len(names)}  {name}: '
              f'{len(channels)} usable channels', flush=True)
    if not trains:
        raise SystemExit(f'no usable channels found in {data_path}')
    return trains, vals, rejected


def resolve_device(text):
    import torch
    if text == 'auto':
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    device = torch.device(text)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise SystemExit(f'--device {text}: CUDA is not available to PyTorch')
    return device


def torch_mmd_setup(anchor, gamma, device):
    import torch
    dtype = torch.float32
    target = torch.as_tensor(anchor, dtype=dtype, device=device)

    def pd2(a, b):
        return torch.clamp((a * a).sum(1)[:, None] +
                           (b * b).sum(1)[None, :] - 2.0 * a @ b.T, min=0.0)

    Ktt = torch.exp(-float(gamma) * pd2(target, target))
    n = len(target)
    target_term = (Ktt.sum() - torch.diagonal(Ktt).sum()) / (n * (n - 1))

    def calculate(rep):
        source = torch.as_tensor(rep, dtype=dtype, device=device)
        m = len(source)
        Kss = torch.exp(-float(gamma) * pd2(source, source))
        Kst = torch.exp(-float(gamma) * pd2(source, target))
        source_term = (Kss.sum() - torch.diagonal(Kss).sum()) / (m * (m - 1))
        return float((source_term + target_term - 2.0 * Kst.mean()).item())

    return calculate


def rank_candidates(doc, selectors, role, anchor_rep, held_out, windows,
                    gamma, device):
    calculate = None
    if device.type == 'cuda':
        calculate = torch_mmd_setup(anchor_rep, gamma, device)
    rows = []
    for index, rep in iter_representations(
            selectors, role, doc, held_out, windows):
        value = calculate(rep) if calculate else float(mmd2(rep, anchor_rep, gamma))
        row = {'index': index, 'name': sel_name(selectors[index]),
               'mmd2': value}
        rows.append(row)
        print(f'  {role:>5} rank {index + 1:>5}/{len(selectors)}  '
              f'{value:+.7f}  {row["name"]}', flush=True)
    return sorted(rows, key=lambda row: (row['mmd2'], row['name']))


def check_required_files(data_path, selectors):
    missing = sorted({s.data for s in selectors
                      if not os.path.isfile(os.path.join(data_path,
                                                         f'{s.data}.csv'))})
    if missing:
        raise SystemExit(f'missing from {data_path}: {missing}')


def main():
    args = parse_args()
    doc = load_doc(args.config)
    data_path = os.path.realpath(os.path.abspath(os.path.expanduser(args.data_path)))
    if not os.path.isdir(data_path):
        raise SystemExit(f'--data_path is not a directory: {data_path}')
    doc.setdefault('data', {})['path'] = data_path
    raw_test = args.test or (doc.get('study') or {}).get('test')
    if not raw_test:
        raise SystemExit('pass --test DATA:CHANNEL:START:END or set study.test')
    test = parse_sel(raw_test, 'test')
    check_required_files(data_path, [test])

    print(f'data path: {data_path}\nscanning every channel ...', flush=True)
    trains, vals, rejected = enumerate_channels(
        doc, data_path, args.train_span, args.val_span, args.exclude,
        args.max_nan, args.min_std)
    if args.n_train > len(trains) or args.n_val > len(vals):
        raise SystemExit(f'asked for {args.n_train}×{args.n_val}, but only '
                         f'{len(trains)} usable channels survived screening')
    print(f'\n{len(trains)} usable channels -> {len(trains)} train + '
          f'{len(vals)} validation candidates\ncommon test: {sel_name(test)}',
          flush=True)

    held_out = held_out_blocks(doc, vals)
    gamma, gamma_source = fit_gamma(doc, trains, vals, held_out, args.seed,
                                    anchor=test)
    _, test_rep = next(iter_representations(
        [test], 'test', doc, held_out, args.windows))
    device = resolve_device(args.device)
    print(f'gamma={gamma:.8g} ({gamma_source}); device={device}; '
          f'{args.windows} windows per distribution', flush=True)
    train_rank = rank_candidates(doc, trains, 'train', test_rep, held_out,
                                 args.windows, gamma, device)
    val_rank = rank_candidates(doc, vals, 'val', test_rep, held_out,
                               args.windows, gamma, device)
    train_chosen = select_even_values(train_rank, args.n_train)
    val_chosen = select_even_values(val_rank, args.n_val)
    chosen_train = [trains[row['index']] for row in train_chosen]
    chosen_val = [vals[row['index']] for row in val_chosen]

    warning = (
        f'TEST-INFORMED DESIGN: all local-data train and validation candidates '
        f'were ranked against {sel_name(test)}, which remains study.test. '
        'Results are descriptive for this target, not untouched-test inference.')
    selection = {
        'strategy': 'all_local_channels_ranked_to_test_even_value_spacing',
        'warning': warning, 'source_template': os.path.abspath(args.config),
        'data_path': data_path, 'test': sel_name(test),
        'spans': {'train': args.train_span, 'val': args.val_span},
        'candidate_counts': {'channels': len(trains), 'train': len(trains),
                             'val': len(vals)},
        'selected_counts': {'train': len(chosen_train), 'val': len(chosen_val)},
        'windows_per_distribution': args.windows, 'device': str(device),
        'gamma': gamma, 'gamma_source': gamma_source,
        'coverage': {
            'train': spacing_summary(train_rank, train_chosen),
            'val': spacing_summary(val_rank, val_chosen),
        },
    }
    output = copy.deepcopy(doc)
    output['name'] = f'all-channel-test-even-{args.n_train}x{args.n_val}'
    output['_comment'] = warning
    output['_rejected'] = rejected
    output['_grid_selection'] = selection
    output['sweep'] = {
        'train': [selector_json(sel) for sel in chosen_train],
        'val': [selector_json(sel) for sel in chosen_val],
    }
    # Remove the template's old restricted pool. Keeping it would make later
    # tools silently search the 185 capped candidates instead of this all-channel
    # scan—the mismatch this script exists to eliminate.
    output.pop('val_candidates', None)
    output.setdefault('study', {})['test'] = selector_json(test)
    output.setdefault('distance', {})['gamma'] = gamma
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)

    stem = os.path.splitext(args.output)[0]
    figure = plot_anchor_rankings(train_rank, val_rank, train_chosen, val_chosen,
                                  sel_name(test), stem + '__selection.png')
    report_path = stem + '__selection.json'
    report = copy.deepcopy(selection)
    report.update({
        'output_config': os.path.abspath(args.output), 'figure': figure,
        'selected_train': train_chosen, 'selected_val': val_chosen,
        'all_train_ranked': train_rank, 'all_val_ranked': val_rank,
    })
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f'\n{warning}\nconfig -> {os.path.abspath(args.output)}\n'
          f'report -> {os.path.abspath(report_path)}\nfigure -> {figure}',
          flush=True)


if __name__ == '__main__':
    main()
