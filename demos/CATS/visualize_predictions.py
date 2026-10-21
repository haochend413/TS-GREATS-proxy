#!/usr/bin/env python3
"""Visualize model predictions on the test split.

For each sampled test window: plots the input series (blue), ground truth
future (green dashed), and model prediction (red). Saves one PNG per sample,
or a single grid PNG if --grid is set.

Usage:
    python visualize_predictions.py \
        --checkpoints ./checkpoints_etth1_baseline --ckpt best_e1 \
        --data ETTh1 --dataset_path ../local_data \
        --univariate --features M \
        --seq_len 96 --label_len 48 --pred_len 96 \
        --n 16 --out_dir ./pred_plots

    # single grid image
    python visualize_predictions.py ... --grid --out pred_grid.png
"""

import sys
import os
import argparse
import json
import numpy as np
import torch
import matplotlib.pyplot as plt

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
_build_train_args = _cats_train.build_args
build_model = _cats_train.build_model
from data_provider import univariate_data_provider, multi_data_provider


def _adopt_config(args, argv):
    """Fill unspecified args from the run's own config.json.

    The model has to be rebuilt with the same geometry it was trained with —
    enc_in in particular, which follows from --univariate / --channels / --features.
    Guessing wrong does not degrade gracefully: load_state_dict fails outright on
    a shape mismatch. Reading the run's config removes that whole class of error,
    and anything given explicitly on the command line still wins.
    """
    path = os.path.join(args.checkpoints, 'config.json')
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        cfg = json.load(fh)
    given = {a.lstrip('-') for a in argv if a.startswith('--')}
    adopted = {}
    for k, v in cfg.items():
        # these describe *this* invocation, not the training run
        if k in ('checkpoints', 'ckpt', 'gpu', 'train_epochs', 'no_shuffle'):
            continue
        if k in given or not hasattr(args, k):
            continue
        if getattr(args, k) != v:
            adopted[k] = v
            setattr(args, k, v)
    return adopted


def main():
    # Parse viz args first, then let train build_args handle the rest
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--split',    type=str, default='test',
                   choices=['train', 'val', 'test'],
                   help='Which split to visualize (default: test). Use val to see '
                        'what the model is actually being selected on.')
    p.add_argument('--n',        type=int, default=16,
                   help='Number of samples to visualize (default: 16)')
    p.add_argument('--from_end', action='store_true',
                   help='Take samples from the end of the test split instead of the start')
    p.add_argument('--stride',   type=int, default=None,
                   help='Step between sampled indices (default: evenly spaced across test set)')
    p.add_argument('--grid',     action='store_true',
                   help='Save all samples into one grid PNG instead of individual files')
    p.add_argument('--out',      type=str, default=None,
                   help='Output path for grid PNG (used with --grid)')
    p.add_argument('--out_dir',  type=str, default='./pred_plots',
                   help='Output directory for individual PNGs (default: ./pred_plots)')
    p.add_argument('--plot_channel', type=int, default=0,
                   help='Which channel to draw when the model is multivariate '
                        '(default 0). Ignored when enc_in == 1.')
    p.add_argument('--no_config', action='store_true',
                   help='Do not read <checkpoints>/config.json; use only the flags '
                        'given here. The rebuilt model must then match the '
                        'checkpoint geometry exactly or loading will fail.')
    viz_args, remaining = p.parse_known_args()

    sys.argv = [sys.argv[0]] + remaining
    args = _build_train_args()

    # Take the run's own data/model settings unless overridden, so the rebuilt
    # model matches the checkpoint. Without this a multivariate run loaded with
    # --univariate builds enc_in=1 against a 7-channel checkpoint and dies on a
    # shape mismatch.
    if not viz_args.no_config:
        adopted = _adopt_config(args, remaining)
        if adopted is None:
            print(f'  (no config.json in {args.checkpoints}; using CLI args as given)',
                  flush=True)
        elif adopted:
            print('  adopted from config.json: '
                  + ', '.join(f'{k}={v}' for k, v in sorted(adopted.items())), flush=True)
    args._plot_channel = viz_args.plot_channel

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    # ── Load test data ─────────────────────────────────────────────────────────
    print(f'Loading {viz_args.split} split ...', flush=True)
    provider = (univariate_data_provider if getattr(args, 'univariate', False)
                else multi_data_provider)
    ds, _ = provider(args, viz_args.split)
    N = len(ds)
    print(f'  {N:,} {viz_args.split} samples', flush=True)
    if N == 0:
        raise SystemExit(f'{viz_args.split} split is empty for these settings.')

    n = min(viz_args.n, N)
    if viz_args.stride is not None:
        indices = list(range(0, N, viz_args.stride))[:n]
    elif viz_args.from_end:
        indices = list(range(max(0, N - n), N))
    else:
        # Evenly spaced across the full test set
        indices = [int(i * (N - 1) / max(n - 1, 1)) for i in range(n)]

    # ── Load model ─────────────────────────────────────────────────────────────
    print(f'Loading model (enc_in={ds.enc_in}) ...', flush=True)
    model = build_model(args, ds.enc_in).to(device)
    ckpt_path = os.path.join(args.checkpoints, f'{args.ckpt}.pth')
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    print(f'  Loaded {ckpt_path}', flush=True)

    # ── Time axes ──────────────────────────────────────────────────────────────
    t_x   = np.arange(args.seq_len)
    t_fut = np.arange(args.seq_len, args.seq_len + args.pred_len)

    # ── Plot ───────────────────────────────────────────────────────────────────
    if viz_args.grid:
        ncols = 4
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(ncols * 6, nrows * 3),
                                 squeeze=False)

        for plot_i, sample_idx in enumerate(indices):
            row, col = divmod(plot_i, ncols)
            ax = axes[row][col]
            _plot_sample(ax, ds, model, device, args, sample_idx, t_x, t_fut, legend=(plot_i == 0))

        for i in range(n, nrows * ncols):
            axes[i // ncols][i % ncols].set_visible(False)

        fig.suptitle(
            f'{viz_args.split.upper()} predictions  |  {args.checkpoints}  ckpt={args.ckpt}',
            fontsize=11, fontweight='bold',
        )
        plt.tight_layout()
        out = viz_args.out or os.path.join(args.checkpoints,
                                          f'pred_grid_{viz_args.split}.png')
        plt.savefig(out, dpi=150, bbox_inches='tight')
        print(f'Saved → {out}')

    else:
        os.makedirs(viz_args.out_dir, exist_ok=True)
        for sample_idx in indices:
            fig, ax = plt.subplots(figsize=(10, 3.5))
            _plot_sample(ax, ds, model, device, args, sample_idx, t_x, t_fut, legend=True)
            fig.suptitle(
                f'{viz_args.split.upper()} sample #{sample_idx}  |  {args.checkpoints}  '
                f'ckpt={args.ckpt}',
                fontsize=10,
            )
            plt.tight_layout()
            out = os.path.join(viz_args.out_dir,
                               f'pred_{viz_args.split}_{sample_idx:06d}.png')
            plt.savefig(out, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f'  Saved → {out}')


def _plot_sample(ax, ds, model, device, args, sample_idx, t_x, t_fut, legend=False):
    seq_x, seq_y, _, _ = ds[sample_idx]
    x_in = seq_x.unsqueeze(0).float().to(device)

    c = min(getattr(args, '_plot_channel', 0), seq_x.shape[1] - 1)
    with torch.no_grad():
        pred = model(x_in)[0, :args.pred_len, c].cpu().numpy()

    x_np  = seq_x[:, c].numpy()
    gt_np = seq_y[-args.pred_len:, c].numpy()

    mse = float(np.mean((pred - gt_np) ** 2))
    mae = float(np.mean(np.abs(pred - gt_np)))

    ax.plot(t_x,   x_np,  color='steelblue',   lw=1.5, label='Input')
    ax.plot(t_fut, gt_np, color='forestgreen', lw=1.5, ls='--', label='Ground truth')
    ax.plot(t_fut, pred,  color='crimson',     lw=1.5, ls='-',  label='Prediction')
    ax.axvline(args.seq_len, color='black', lw=0.8, ls=':')
    ax.set_title(f'#{sample_idx}  MSE={mse:.4f}  MAE={mae:.4f}', fontsize=9)
    ax.grid(True, alpha=0.3)
    if legend:
        ax.legend(fontsize=8)


if __name__ == '__main__':
    main()
