#!/usr/bin/env python3
"""Measure similarity between train/val and test splits via Pearson and Spearman correlation.

For each pair (train↔test, val↔test):
  - Randomly sample `batch_size` windows from each split
  - Flatten each window to a 1-D vector
  - Compute the full [B_a × B_b] pairwise correlation matrix
  - Report: mean, std, and histogram of those pairwise scores

With --univariate, each channel becomes an independent sample (enc_in=1), so the
batch effectively draws from all channels uniformly.
Without --univariate, each sample is a multivariate window [seq_len × C].

Usage
-----
  python dataset_correlation.py --data ETTh1 --dataset_path ../local_data \
      --seq_len 96 --pred_len 96 --batch_size 64 --univariate

  python dataset_correlation.py --data weather --dataset_path ../local_data \
      --seq_len 96 --pred_len 96 --batch_size 128
"""

import sys
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

import torch
from data_provider import multi_data_provider, univariate_data_provider


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data',         type=str, required=True,
                   help='Dataset name, e.g. ETTh1')
    p.add_argument('--features',     type=str, default='M')
    p.add_argument('--target',       type=str, default='OT')
    p.add_argument('--seq_len',      type=int, default=96)
    p.add_argument('--label_len',    type=int, default=48)
    p.add_argument('--pred_len',     type=int, default=96)
    p.add_argument('--dataset_path', type=str, default=None)
    p.add_argument('--cache_dir',    type=str,
                   default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--batch_size',   type=int, default=64,
                   help='Number of random windows sampled from each split')
    p.add_argument('--univariate',   action='store_true',
                   help='Break multivariate windows into single-channel samples')
    p.add_argument('--seed',         type=int, default=42)
    p.add_argument('--out',          type=str, default=None,
                   help='Output PNG path (default: <data>_correlation.png in cwd)')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_split(args, flag):
    if args.univariate:
        ds, _ = univariate_data_provider(args, flag)
    else:
        ds, _ = multi_data_provider(args, flag)
    return ds


def _random_sample(ds, n, rng):
    """Draw n random windows, return flattened float32 numpy array [n, D]."""
    N = len(ds)
    indices = rng.choice(N, size=min(n, N), replace=(n > N))
    rows = []
    for i in indices:
        bx, *_ = ds[int(i)]           # bx: [seq_len, C] or [seq_len, 1]
        rows.append(bx.numpy().ravel())
    return np.stack(rows, axis=0).astype(np.float32)   # [n, D]


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------

def _pearson_matrix(A, B):
    """Pairwise Pearson correlation: [m, D] × [n, D] → [m, n]."""
    # z-score each row
    def _znorm(X):
        mu = X.mean(axis=1, keepdims=True)
        sd = X.std(axis=1, keepdims=True) + 1e-8
        return (X - mu) / sd
    return _znorm(A) @ _znorm(B).T / A.shape[1]   # [m, n]


def _spearman_matrix(A, B):
    """Pairwise Spearman correlation via rank-then-Pearson."""
    def _rank(X):
        # rank each row independently
        m, d = X.shape
        R = np.empty_like(X)
        for i in range(m):
            R[i] = np.argsort(np.argsort(X[i])).astype(np.float32)
        return R
    return _pearson_matrix(_rank(A), _rank(B))


def _summarise(label, mat):
    vals = mat.ravel()
    print(f'  {label}:  mean={vals.mean():.4f}  std={vals.std():.4f}'
          f'  min={vals.min():.4f}  max={vals.max():.4f}')
    return vals


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = build_args()
    rng  = np.random.default_rng(args.seed)
    mode = 'univariate' if args.univariate else 'multivariate'

    print(f'Dataset: {args.data}  seq_len={args.seq_len}  pred_len={args.pred_len}'
          f'  batch_size={args.batch_size}  mode={mode}', flush=True)

    print('Loading splits ...', flush=True)
    train_ds = _load_split(args, 'train')
    val_ds   = _load_split(args, 'val')
    test_ds  = _load_split(args, 'test')
    print(f'  train={len(train_ds):,}  val={len(val_ds):,}  test={len(test_ds):,}')

    print('Sampling ...', flush=True)
    X_train = _random_sample(train_ds, args.batch_size, rng)
    X_val   = _random_sample(val_ds,   args.batch_size, rng)
    X_test  = _random_sample(test_ds,  args.batch_size, rng)
    print(f'  sampled shapes: train={X_train.shape}  val={X_val.shape}  test={X_test.shape}')

    print('\nPearson correlation (pairwise, then mean over matrix):')
    p_tr_te = _pearson_matrix(X_train, X_test)
    p_va_te = _pearson_matrix(X_val,   X_test)
    v_p_tr  = _summarise('train ↔ test', p_tr_te)
    v_p_va  = _summarise('val   ↔ test', p_va_te)

    print('\nSpearman correlation (pairwise, then mean over matrix):')
    s_tr_te = _spearman_matrix(X_train, X_test)
    s_va_te = _spearman_matrix(X_val,   X_test)
    v_s_tr  = _summarise('train ↔ test', s_tr_te)
    v_s_va  = _summarise('val   ↔ test', s_va_te)

    # -----------------------------------------------------------------------
    # Plot
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        f'{args.data}  seq={args.seq_len}  pred={args.pred_len}'
        f'  n={args.batch_size}  [{mode}]',
        fontsize=12, fontweight='bold',
    )

    bins = 40
    pairs = [
        (axes[0, 0], v_p_tr, 'Pearson — train ↔ test',   'steelblue'),
        (axes[0, 1], v_p_va, 'Pearson — val ↔ test',     'darkorange'),
        (axes[1, 0], v_s_tr, 'Spearman — train ↔ test',  'steelblue'),
        (axes[1, 1], v_s_va, 'Spearman — val ↔ test',    'darkorange'),
    ]

    for ax, vals, title, color in pairs:
        ax.hist(vals, bins=bins, color=color, edgecolor='white', alpha=0.85)
        ax.axvline(vals.mean(), color='crimson', lw=1.5, ls='--',
                   label=f'mean={vals.mean():.4f}')
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('Correlation', fontsize=9)
        ax.set_ylabel('Count', fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    # Add a small summary table below
    summary_text = (
        f"Pearson  train↔test: {v_p_tr.mean():.4f} ± {v_p_tr.std():.4f}    "
        f"val↔test: {v_p_va.mean():.4f} ± {v_p_va.std():.4f}\n"
        f"Spearman train↔test: {v_s_tr.mean():.4f} ± {v_s_tr.std():.4f}    "
        f"val↔test: {v_s_va.mean():.4f} ± {v_s_va.std():.4f}"
    )
    fig.text(0.5, 0.01, summary_text, ha='center', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout(rect=[0, 0.06, 1, 1])

    out = args.out or f'{args.data}_correlation.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'\nPlot saved → {out}')


if __name__ == '__main__':
    main()
