#!/usr/bin/env python3
"""Visualize samples from the val split of a dataset.

Shows what the GREATS guiding data actually looks like — plots N samples
from the val split as time series (input window + target window).

Usage:
    python visualize_val.py --data ETTh1 --dataset_path ../local_data --n 8
    python visualize_val.py --data ETTh1 --dataset_path ../local_data --n 8 --from_end
    python visualize_val.py --data ETTh1 --dataset_path ../local_data --n 16 --out val_samples.png
"""

import sys
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from data_provider import univariate_data_provider


def build_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data',         type=str, nargs='+', required=True)
    p.add_argument('--dataset_path', type=str, default=None)
    p.add_argument('--cache_dir',    type=str, default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--features',     type=str, default='M')
    p.add_argument('--target',       type=str, default='OT')
    p.add_argument('--seq_len',      type=int, default=96)
    p.add_argument('--label_len',    type=int, default=48)
    p.add_argument('--pred_len',     type=int, default=96)
    p.add_argument('--univariate',   action='store_true', default=True)
    p.add_argument('--batch_size',   type=int, default=32)
    p.add_argument('--num_workers',  type=int, default=0)
    p.add_argument('--n',            type=int, default=8,
                   help='Number of samples to plot')
    p.add_argument('--from_end',     action='store_true',
                   help='Take the last n samples instead of the first n '
                        '(mirrors --guiding_from_end in train_greats.py)')
    p.add_argument('--out',          type=str, default=None,
                   help='Output PNG path (default: show interactively)')
    return p.parse_args()


def main():
    args = build_args()

    print('Loading val split ...', flush=True)
    ds, _ = univariate_data_provider(args, 'val')
    N = len(ds)
    print(f'  {N:,} val samples', flush=True)

    n = min(args.n, N)
    if args.from_end:
        indices = list(range(max(0, N - n), N))
    else:
        indices = list(range(n))

    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 7, nrows * 3),
                             squeeze=False)

    t_x = np.arange(args.seq_len)
    t_y = np.arange(args.seq_len - args.label_len,
                    args.seq_len - args.label_len + args.label_len + args.pred_len)

    for plot_i, sample_idx in enumerate(indices):
        row, col = divmod(plot_i, ncols)
        ax = axes[row][col]

        seq_x, seq_y, _, _ = ds[sample_idx]
        x = seq_x[:, 0].numpy()
        y = seq_y[:, 0].numpy()

        ax.plot(t_x, x, color='steelblue', lw=1.5, label='Input')
        ax.plot(t_y, y, color='forestgreen', lw=1.5, ls='--', label='Target')
        ax.axvline(args.seq_len - args.label_len, color='gray', lw=0.8, ls=':')
        ax.set_title(f'Sample #{sample_idx}', fontsize=9)
        ax.set_xlabel('Timestep', fontsize=8)
        ax.grid(True, alpha=0.3)
        if plot_i == 0:
            ax.legend(fontsize=8)

    # Hide unused subplots
    for i in range(n, nrows * ncols):
        axes[i // ncols][i % ncols].set_visible(False)

    location = 'last' if args.from_end else 'first'
    fig.suptitle(
        f'Val split — {location} {n} samples  |  '
        f'data={args.data}  seq={args.seq_len}  pred={args.pred_len}',
        fontsize=11, fontweight='bold',
    )
    plt.tight_layout()

    if args.out:
        plt.savefig(args.out, dpi=150, bbox_inches='tight')
        print(f'Saved → {args.out}')
    else:
        plt.show()


if __name__ == '__main__':
    main()
