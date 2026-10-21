#!/usr/bin/env python3
"""Report the relative univariate training-set sizes of all available datasets.

Covers both long-format thuml datasets and wide-format M4 series.
For each dataset prints: channels, window count, univariate sample count
(windows × channels), and its fraction of the combined total.

Usage:
    python inspect_datasets.py
    python inspect_datasets.py --seq_len 512 --pred_len 96
    python inspect_datasets.py --datasets ETTh1 ETTm1 electricity m4-monthly
"""

import sys
import os
import argparse

UTILS_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(UTILS_DIR)
sys.path.insert(0, DEMOS_DIR)

from data_provider.dataset import (
    TSFMDataset,
    WideFormatTSFMDataset,
    UnivariateTSFMDataset,
    _make_base_dataset,
    CACHE_DIR,
)

LOCAL_DATA_DIR = os.path.join(DEMOS_DIR, 'local_data')

# Long-format datasets from thuml/Time-Series-Library
THUML_DATASETS = [
    'ETTh1',
    'ETTh2',
    'ETTm1',
    'ETTm2',
    'electricity',
    'weather',
    'traffic',
    'exchange_rate',
    'national_illness',
    'solar_AL',
    'PEMS03',
    'PEMS04',
    'PEMS07',
    'PEMS08',
]

# Wide-format M4 datasets (loaded from local_data/)
M4_DATASETS = [
    'm4-yearly',
    'm4-quarterly',
    'm4-monthly',
    'm4-weekly',
    'm4-daily',
    'm4-hourly',
]

ALL_DATASETS = THUML_DATASETS + M4_DATASETS


def _resolve_path(name: str, dataset_path: str | None) -> str | None:
    """Return dataset_path to use: explicit override > local_data/ if CSV exists > None (thuml)."""
    if dataset_path is not None:
        return dataset_path
    local_csv = os.path.join(LOCAL_DATA_DIR, f'{name}.csv')
    if os.path.exists(local_csv):
        return LOCAL_DATA_DIR
    return None


def _inspect_one(name, seq_len, label_len, pred_len, cache_dir, dataset_path):
    dp = _resolve_path(name, dataset_path)
    base = _make_base_dataset(
        name,
        flag='train',
        seq_len=seq_len,
        label_len=label_len,
        pred_len=pred_len,
        features='M',
        cache_dir=cache_dir,
        dataset_path=dp,
    )
    is_wide = isinstance(base, WideFormatTSFMDataset)
    channels = base.enc_in

    if is_wide:
        # Each window is already a univariate series; no wrapping needed
        windows     = len(base)
        uni_samples = windows          # channels == 1
        train_t     = None             # no single "timestep" count for pooled series
    else:
        train_t     = len(base.data_x)
        windows     = len(base)        # = train_t - seq_len - pred_len + 1
        uni         = base if channels == 1 else UnivariateTSFMDataset(base)
        uni_samples = len(uni)         # = windows × channels

    return {
        'name':        name,
        'type':        'wide' if is_wide else 'long',
        'channels':    channels,
        'train_t':     train_t,
        'windows':     windows,
        'uni_samples': uni_samples,
    }


def _bar(fraction: float, width: int = 28) -> str:
    filled = round(fraction * width)
    return '█' * filled + '░' * (width - filled)


def main():
    p = argparse.ArgumentParser(description='Inspect relative univariate dataset sizes')
    p.add_argument('--seq_len',      type=int, default=96)
    p.add_argument('--label_len',    type=int, default=0)
    p.add_argument('--pred_len',     type=int, default=96)
    p.add_argument('--cache_dir',    type=str, default=CACHE_DIR)
    p.add_argument('--dataset_path', type=str, default=None,
                   help='Override CSV directory for all datasets')
    p.add_argument('--datasets',     type=str, nargs='+', default=None,
                   help='Subset of datasets to inspect (default: all)')
    p.add_argument('--sort', choices=['size', 'name'], default='size')
    args = p.parse_args()

    names = args.datasets if args.datasets else ALL_DATASETS

    print(f'seq_len={args.seq_len}  label_len={args.label_len}  pred_len={args.pred_len}')
    print(f'Probing {len(names)} datasets ...\n')

    results, failed = [], []
    for name in names:
        try:
            r = _inspect_one(name, args.seq_len, args.label_len, args.pred_len,
                             args.cache_dir, args.dataset_path)
            results.append(r)
            ch_str = f'{r["channels"]}ch' if r["channels"] > 1 else '1ch (wide)'
            print(f'  [OK]  {name:<20} {ch_str:<14} {r["uni_samples"]:>10,} uni-samples')
        except Exception as e:
            print(f'  [!!]  {name:<20} FAILED — {e}')
            failed.append(name)

    if not results:
        print('\nNo datasets loaded successfully.')
        return

    total_uni = sum(r['uni_samples'] for r in results)

    if args.sort == 'name':
        results.sort(key=lambda r: r['name'])
    else:
        results.sort(key=lambda r: r['uni_samples'], reverse=True)

    nw = max(len(r['name']) for r in results) + 1
    header = (
        f"  {'Dataset':<{nw}}  {'Type':<5}  {'C':>4}  {'Train-T':>9}"
        f"  {'Windows':>10}  {'Uni-Samples':>13}  {'Frac':>6}  Bar"
    )
    sep = '─' * (len(header) + 28)

    print()
    print(sep)
    print(header)
    print(sep)

    for r in results:
        frac = r['uni_samples'] / total_uni
        t_str = f"{r['train_t']:>9,}" if r['train_t'] is not None else f"{'—':>9}"
        print(
            f"  {r['name']:<{nw}}  {r['type']:<5}  {r['channels']:>4}"
            f"  {t_str}  {r['windows']:>10,}  {r['uni_samples']:>13,}"
            f"  {frac*100:>5.1f}%  {_bar(frac)}"
        )

    print(sep)
    total_w = sum(r['windows'] for r in results)
    print(
        f"  {'TOTAL':<{nw}}  {'':5}  {'':4}  {'':9}"
        f"  {total_w:>10,}  {total_uni:>13,}  {'100%':>6}"
    )
    print(sep)

    if failed:
        print(f'\nFailed ({len(failed)}): {", ".join(failed)}')
    print(f'\n{len(results)} datasets  |  {total_uni:,} total univariate training samples')


if __name__ == '__main__':
    main()
