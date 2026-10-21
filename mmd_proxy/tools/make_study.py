#!/usr/bin/env python3
"""Enumerate usable (dataset, channel) corpora and write a sweep config.

There are tens of thousands of (dataset, channel) pairs in a directory like
`demos/local_data`, and most of them are not corpora anyone should train on.
Picking them by hand is how a study ends up with ten corpora that all look
alike; picking them at random is how it ends up with a NaN-padded label column
and an mmd2 of nan. This screens them and samples what survives.

What gets rejected, and why it matters
--------------------------------------
    transposed      The m4 files are series-per-row, timestep-per-column, so
                    reading one as wide format treats each *timestep* as a
                    channel and each *series* as a time index. The result is
                    not wrong-looking — it loads, it plots, it produces a
                    number — it is simply not a time series. Detected by a
                    non-numeric first column that does not parse as dates, and
                    `V1, V2, ...` column names.
    duplicate split `*_test` files are another split of a file already present;
                    including both puts the same data in the study twice under
                    two names.
    too short       a series needs `n_blocks * (seq_len + pred_len)` steps to be
                    cut into blocks at all.
    under budget    a channel that cannot supply `--budget` windows would be
                    compared against others at a smaller size, which silently
                    breaks the one control the budget exists to enforce.
    non-finite      any channel with NaNs above `--max_nan`. One NaN row
                    poisons every kernel it appears in.
    near-constant   a binary label or a flatlined sensor. MMD on it is
                    degenerate and a large fraction of its windows are
                    genuinely identical.

Channels that survive are sampled *spread across the channel index* rather than
taken from the front, because adjacent channels of one dataset are usually the
most correlated thing in it — the first `k` of electricity are 321 neighbouring
meters, and a study built from them has one corpus repeated `k` times.

Usage
-----
    python tools/make_study.py --survey
    python tools/make_study.py --per_dataset 8 --out configs/wide_gap.json
    python tools/make_study.py --per_dataset 4 --include monash_ ETT \\
        --test ETTh1:OT:9:10 --val ETTh1:OT:8:9
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmdproxy.data.series import _date_column, block_geometry  # noqa: E402

DEFAULT_DATA = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), '..', 'demos', 'local_data')


def looks_transposed(df):
    """True when rows are series and columns are timesteps (the m4 layout)."""
    cols = list(df.columns)
    if not cols:
        return True
    first = cols[0]
    vlike = sum(1 for c in cols[:20] if str(c).startswith('V')) >= 15
    return vlike and not pd.api.types.is_numeric_dtype(df[first])


def screen(path, name, n_blocks, seq_len, pred_len, budget, max_nan, min_std):
    """(usable channel names, a reason when the whole file is rejected)."""
    try:
        head = pd.read_csv(path, nrows=200)
    except Exception as e:
        return [], f'unreadable ({e.__class__.__name__})'
    if looks_transposed(head):
        return [], 'transposed (series per row) — not a wide time series'

    df = pd.read_csv(path)
    date_col, _ = _date_column(df)
    cols = [c for c in df.columns if c != date_col]
    n = len(df)
    need = n_blocks * (seq_len + pred_len)
    if n < need:
        return [], f'{n:,} steps < {need:,} needed for {n_blocks} blocks'

    blocks = block_geometry(n, n_blocks)
    # Windows in blocks 0..n_blocks-3, which is what a "0:8"-style corpus uses.
    avail = sum(max(0, (b - a) - seq_len - pred_len + 1)
                for a, b in blocks[:n_blocks - 2])
    if budget and avail < budget:
        return [], f'{avail:,} windows in 0:{n_blocks - 2} < budget {budget:,}'

    keep = []
    for c in cols:
        v = pd.to_numeric(df[c], errors='coerce').to_numpy(dtype=np.float64)
        if np.isnan(v).mean() > max_nan:
            continue
        with np.errstate(all='ignore'):
            sd = np.nanstd(v)
        if not np.isfinite(sd) or sd < min_std:
            continue
        keep.append(c)
    return keep, None if keep else 'no channel survived the NaN / variance screen'


def spread(items, k):
    """`k` items spread over the list, not the first `k` of it."""
    if k is None or k >= len(items):
        return list(items)
    return [items[int(i * len(items) / k)] for i in range(k)]


def build_args():
    p = argparse.ArgumentParser(
        description=__doc__.split('\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('--data_path', type=str, default=DEFAULT_DATA)
    p.add_argument('--survey', action='store_true',
                   help='Print what passes and what is rejected, write nothing.')
    p.add_argument('--out', type=str, default=None, help='Config JSON to write.')
    p.add_argument('--per_dataset', type=int, default=6,
                   help='Channels sampled per dataset, spread across the index.')
    p.add_argument('--include', type=str, nargs='+', default=None,
                   help='Only datasets whose name contains one of these.')
    p.add_argument('--exclude', type=str, nargs='+',
                   default=['_test', '_label'],
                   help='Skip datasets whose name contains one of these.')
    p.add_argument('--val', type=str, default='ETTh1:OT:8:9',
                   help='The single val every training cell is run against.')
    p.add_argument('--wide_vals', action='store_true',
                   help='Also emit every screened corpus as a *candidate* '
                        'validation block (at --val_span) under "val_candidates", '
                        'selected without consulting test. Kept out of sweep.val on '
                        'purpose: that is the training grid\'s second axis, and '
                        'multiplying it by 185 would turn 185 cells into 34,225.')
    p.add_argument('--val_span', type=str, default='8:9',
                   help='Block range a candidate val occupies.')
    p.add_argument('--test', type=str, default='ETTh1:OT:9:10')
    p.add_argument('--train_span', type=str, default='0:8')
    p.add_argument('--n_blocks', type=int, default=10)
    p.add_argument('--seq_len', type=int, default=96)
    p.add_argument('--pred_len', type=int, default=96)
    p.add_argument('--budget', type=int, default=4536,
                   help='Windows per corpus. A channel that cannot supply it is '
                        'rejected rather than quietly compared at a smaller size.')
    p.add_argument('--max_nan', type=float, default=0.0,
                   help='Maximum fraction of non-finite values in a channel.')
    p.add_argument('--min_std', type=float, default=1e-6,
                   help='Reject near-constant channels (binary labels, flatlines).')
    p.add_argument('--name', type=str, default='wide-gap')
    return p.parse_args()


def _sel(text):
    parts = str(text).split(':')
    if len(parts) == 4:
        return [parts[0], parts[1], f'{parts[2]}:{parts[3]}']
    if len(parts) == 3:
        return [parts[0], parts[1], parts[2]]
    raise SystemExit(f'--val/--test {text!r}: expected DATASET:CHANNEL:START:END')


def main():
    args = build_args()
    root = os.path.abspath(args.data_path)
    names = sorted(f[:-4] for f in os.listdir(root) if f.endswith('.csv'))
    if args.include:
        names = [n for n in names if any(s in n for s in args.include)]
    skipped = [n for n in names if any(s in n for s in (args.exclude or []))]
    names = [n for n in names if n not in skipped]

    print(f'{root}\n{len(names)} candidate file(s)'
          + (f', {len(skipped)} skipped by --exclude' if skipped else '') + '\n',
          flush=True)

    rows, rejected = [], []
    for n in names:
        keep, why = screen(os.path.join(root, f'{n}.csv'), n, args.n_blocks,
                           args.seq_len, args.pred_len, args.budget,
                           args.max_nan, args.min_std)
        if why:
            rejected.append((n, why))
            print(f'  {n:<34} REJECTED — {why}', flush=True)
            continue
        picked = spread(keep, args.per_dataset)
        rows.append((n, keep, picked))
        print(f'  {n:<34} {len(keep):>5} usable ch  -> taking {len(picked)}: '
              f'{", ".join(str(c) for c in picked[:6])}'
              + (' …' if len(picked) > 6 else ''), flush=True)

    corpora = [[n, str(c), args.train_span] for n, _, picked in rows for c in picked]
    print(f'\n{len(corpora)} corpora from {len(rows)} datasets'
          f'   ({len(rejected)} files rejected)', flush=True)
    if args.wide_vals:
        print(f'{len(corpora)} candidate val blocks at {args.val_span} '
              '(screened without test)', flush=True)
    if args.survey or not args.out:
        if not args.survey:
            print('\n(nothing written — pass --out to save a config)', flush=True)
        return

    doc = {
        '_comment': f'Generated by tools/make_study.py: {len(corpora)} corpora '
                    f'({args.per_dataset} channels per dataset, spread across the '
                    f'channel index) from {len(rows)} datasets in {args.data_path}. '
                    'Every corpus supplies the full budget, has no non-finite '
                    'values and is not near-constant, so the cells are a '
                    'controlled comparison.',
        '_rejected': {n: why for n, why in rejected},
        'name': args.name,
        'sweep': {'train': corpora, 'val': [_sel(args.val)]},
        # Candidates selected without test, deliberately NOT sweep.val: that is
        # the training grid's second axis and multiplying it by 185 would turn
        # 185 cells into 34,225.
        'val_candidates': ([[n, str(c), args.val_span]
                            for n, _, picked in rows for c in picked]
                           if args.wide_vals else []),
        'study': {'test': _sel(args.test)},
        'data': {'path': args.data_path, 'n_blocks': args.n_blocks,
                 'seq_len': args.seq_len, 'label_len': args.seq_len // 2,
                 'pred_len': args.pred_len, 'budget': args.budget,
                 'budget_mode': 'even', 'budget_seed': 0,
                 'overlap': 'truncate', 'scale': 'self'},
        'model': {'name': 'cats', 'd_model': 256, 'd_ff': 256, 'n_heads': 16,
                  'd_layers': 3, 'patch_len': 24, 'stride': 24, 'dropout': 0.2},
        'training': {'epochs': 15, 'batch_size': 32, 'lr': 1e-4,
                     'seeds': [0, 1, 2], 'gpu': 0},
        'selection': {'ratio': 0.5,
                      'arms': ['full', 'random', 'greats', 'mmd_batch',
                               'mmd_val'],
                      'options': {'greats': {'guiding_size': 32,
                                             'start_step': 100,
                                             'guide_mode': 'random'},
                                  'mmd_batch': {'against': 'val',
                                                'start_step': 100}},
                      'record': True},
        'distance': {'repr': 'revin', 'on': 'xy', 'metric': 'mmd2',
                     'extra_metrics': False, 'pool': 2000, 'n_samples': 500,
                     'repeats': 8, 'c2st': False},
        'report': {'metric': 'mse', 'summary': 'selected'},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(doc, f, indent=2)
    print(f'\n-> {args.out}', flush=True)
    print(f'   run.py sweep --config {args.out} --stages gap subset', flush=True)


if __name__ == '__main__':
    main()
