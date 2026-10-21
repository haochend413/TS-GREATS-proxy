#!/usr/bin/env python3
"""Write a study file over every (dataset, channel) the local data offers.

    train = 0:8 of a channel      val = 8:9 of a channel      test = one block

The sweep `run_source.py` runs is the **cross product** of the train set and the
val set, so a study naming T corpora and V vals costs T*V cells and T*V*methods*
seeds training runs. Asking for every channel of every dataset means T = V =
15,730 and 247 million cells, which is a few thousand CPU-years — and `gap` is
O(T*V) on its own, about a month, before a single model is trained.

Why the cross product is the wrong lever
----------------------------------------
The thing the analysis is short of is not cells, it is *distinct values of the
predictors*. `fit_lift.py` cross-validates by holding out a whole corpus or a
whole val block, because `g_tt` is a property of the corpus and `g_vt` of the
val: a grid of T corpora x V vals carries T independent values of one and V of
the other, however many cells it multiplies out to. So

    8 corpora x 4 vals   =  32 cells,   8 points on the corpus axis
    60 corpora x 6 vals  = 360 cells,  60 points on the corpus axis

The second is 11x the cells and 7.5x the statistical power on the axis that
actually showed signal — and the first is what you have now. Widening T is worth
far more than filling in every pair, which is why this script samples rather than
enumerating, and why `--n_train` should be spent before `--n_val`.

Sampling
--------
Channels are taken round-robin across datasets, and evenly spaced within each
dataset, so a sample is not swallowed by the big ones: of the 15,730 usable
channels 9,919 are m4-daily and 862 are traffic, so uniform sampling would return
an m4 study with a few strangers in it. Round-robin gives every dataset the same
number of channels until it runs out.

Datasets whose blocks are shorter than seq_len + pred_len are skipped with a
reason — m4-hourly (41-step blocks), m4-weekly (35), national_illness (96) cannot
produce a single window under the self-contained-block rule.

Usage
-----
    # the recommended size: 60 corpora x 6 vals, stratified
    python make_study.py --n_train 60 --n_val 6 --out grid_study.json

    # everything, for the record — prints what it would cost and refuses
    # to write without --force
    python make_study.py --all --out everything.json

    # one dataset family only
    python make_study.py --datasets ETTh1 ETTh2 ETTm1 ETTm2 --all --out ett.json
"""

import os
import sys
import json
import argparse

import pandas as pd

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODEL_DIR)


def enumerate_channels(data_dir, seq_len, pred_len, n_blocks, datasets=None):
    """[(dataset, n_channels, n_rows, block_len)] for every usable series file.

    `_test` and label files are skipped: they are splits of a series that is
    already listed, so including both would put two near-copies of one dataset on
    an axis meant to span different ones.
    """
    ok, skipped = [], []
    for f in sorted(os.listdir(data_dir)):
        if not f.endswith('.csv'):
            continue
        name = f[:-4]
        if '_test' in name or 'label' in name:
            continue
        if datasets and name not in datasets:
            continue
        path = os.path.join(data_dir, f)
        head = pd.read_csv(path, nrows=1)
        date = 'date' if 'date' in head.columns else head.columns[0]
        nch = len([c for c in head.columns if c != date])
        with open(path) as fh:
            n = sum(1 for _ in fh) - 1
        blk = n // n_blocks
        if blk < seq_len + pred_len:
            skipped.append((name, nch, blk))
        else:
            ok.append((name, nch, n, blk))
    return ok, skipped


def pick(series, total, seed=0):
    """`total` (dataset, channel) pairs, round-robin across datasets.

    Within a dataset the channels are evenly spaced over its index range rather
    than taken from the front, so a 5-channel sample of electricity describes the
    whole of it and not its first five meters.
    """
    if total is None:
        return [(name, c) for name, nch, *_ in series for c in range(nch)]
    per = {name: [] for name, *_ in series}
    out = []
    round_ = 0
    while len(out) < total:
        added = False
        for name, nch, *_ in series:
            if len(out) >= total:
                break
            if round_ >= nch:
                continue
            per[name].append(round_)
            added = True
        round_ += 1
        if not added:
            break
        out = [(n, c) for n, cs in per.items() for c in cs]
    # Re-space each dataset's picks over its full channel range.
    final = []
    for name, nch, *_ in series:
        k = len(per[name])
        if not k:
            continue
        idx = [int(round(i * (nch - 1) / max(1, k - 1))) if k > 1 else nch // 2
               for i in range(k)]
        final += [(name, c) for c in sorted(set(idx))]
    return final[:total]


def build_args():
    p = argparse.ArgumentParser(
        description='Generate a study file over (dataset, channel) pairs')
    p.add_argument('--out', type=str, required=True)
    p.add_argument('--dataset_path', type=str, default='../local_data')
    p.add_argument('--datasets', type=str, nargs='+', default=None,
                   help='Restrict to these dataset names. Default: every usable '
                        'file in --dataset_path.')
    p.add_argument('--n_train', type=int, default=60,
                   help='How many corpora. This is the axis worth spending on — '
                        'it is the one fit_lift.py holds out.')
    p.add_argument('--n_val', type=int, default=6,
                   help='How many validation blocks.')
    p.add_argument('--all', action='store_true',
                   help='Every channel on both axes — the full cross product. '
                        'Prints the cost and refuses to write without --force.')
    p.add_argument('--force', action='store_true')
    p.add_argument('--train_blocks', type=str, default='0:8')
    p.add_argument('--val_blocks', type=str, default='8:9')
    p.add_argument('--test', type=str, default='ETTh1:2:9:10',
                   help='DATASET:CHANNEL:START:END')
    p.add_argument('--n_blocks', type=int, default=10)
    p.add_argument('--seq_len', type=int, default=96)
    p.add_argument('--pred_len', type=int, default=96)
    p.add_argument('--methods', type=int, default=2,
                   help='Guided methods, for the cost estimate only.')
    p.add_argument('--seeds', type=int, default=3,
                   help='Seeds, for the cost estimate only.')
    return p.parse_args()


def main():
    a = build_args()
    series, skipped = enumerate_channels(a.dataset_path, a.seq_len, a.pred_len,
                                         a.n_blocks, a.datasets)
    if not series:
        raise SystemExit(f'no usable series in {a.dataset_path}')

    total = sum(n for _, n, *_ in series)
    print(f'{"dataset":<18}{"channels":>9}{"rows":>9}{"block":>8}')
    for name, nch, n, blk in series:
        print(f'{name:<18}{nch:>9}{n:>9}{blk:>8}')
    for name, nch, blk in skipped:
        print(f'{name:<18}{nch:>9}{"":>9}{blk:>8}  SKIPPED — a block is {blk} '
              f'steps, a window needs {a.seq_len + a.pred_len}')
    print(f'\n{total:,} usable channels across {len(series)} datasets')

    nt = total if a.all else min(a.n_train, total)
    nv = total if a.all else min(a.n_val, total)
    cells = nt * nv
    runs = cells * a.methods * a.seeds
    # ~63 s and ~32 s per 15-epoch run were measured on this machine at
    # budget 5,678; 48 s is their mean and is the right order for an estimate.
    hours = runs * 48 / 3600
    print(f'\n{nt:,} corpora x {nv:,} vals = {cells:,} cells')
    print(f'  {runs:,} guided training runs '
          f'({a.methods} methods x {a.seeds} seeds)')
    print(f'  ~{hours:,.0f} CPU-hours at this machine\'s measured speed'
          + (f'  = {hours/24/365:,.1f} years' if hours > 24 * 365 else ''))
    print(f'  `gap` is O(cells) as well: {cells:,} bootstrap pairs')

    if a.all and not a.force:
        raise SystemExit(
            '\nRefusing to write the full cross product without --force.\n'
            'The cross product is also the wrong lever: fit_lift.py holds out a '
            'whole corpus at a time, so the power comes from the NUMBER OF '
            f'CORPORA ({nt:,} here) and not from the {cells:,} cells they '
            'multiply into. `--n_train 60 --n_val 6` gives 60 points on that '
            'axis for 360 cells — 7.5x the power of what you have now, and it '
            'finishes overnight.')

    train = pick(series, None if a.all else nt)
    vals = pick(series, None if a.all else nv)
    doc = {
        '_comment': f'Generated by make_study.py. train = {a.train_blocks} of '
                    f'each channel, val = {a.val_blocks} of each channel, one '
                    f'fixed test block. {len(train)} corpora x {len(vals)} vals '
                    f'= {len(train) * len(vals)} cells.',
        '_sampling': ('every usable channel' if a.all else
                      f'round-robin across {len(series)} datasets, evenly spaced '
                      'within each, so no single large dataset dominates the '
                      'axis'),
        'train': [[d, c, a.train_blocks] for d, c in train],
        'val': [[d, c, a.val_blocks] for d, c in vals],
        'test': [a.test.split(':')[0], int(a.test.split(':')[1]),
                 ':'.join(a.test.split(':')[2:])],
    }
    with open(a.out, 'w') as f:
        json.dump(doc, f, indent=2)
    print(f'\nwrote {a.out}: {len(train)} train x {len(vals)} val')
    by = {}
    for d, _ in train:
        by[d] = by.get(d, 0) + 1
    print('  train corpora by dataset: '
          + ', '.join(f'{k}x{v}' for k, v in sorted(by.items())))
    by = {}
    for d, _ in vals:
        by[d] = by.get(d, 0) + 1
    print('  val blocks by dataset   : '
          + ', '.join(f'{k}x{v}' for k, v in sorted(by.items())))


if __name__ == '__main__':
    main()
