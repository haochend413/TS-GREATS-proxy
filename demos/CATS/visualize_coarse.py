#!/usr/bin/env python3
"""Visualize a train_coarse.py model in both the coarse and the raw view.

Two panels per sample:

  left   what the model sees — the pooled input, the pooled true future, and its
         prediction. This is the task it was actually trained on.

  right  the same window at raw resolution — the original series, the smoothed
         series the run actually pooled from, the raw true future, and the
         prediction expanded back to raw steps and laid over it. This is what the
         forecast is worth in the original units.

Smoothing
---------
If the run was trained with `--smooth_window`, the same pre-smoothing is applied
here before pooling, so the model is fed exactly the input it was trained on.
Pooling an unsmoothed series would leave the aliased high-frequency content that
the smoothing was there to remove, and the model would be judged on inputs it has
never seen. The raw panel therefore draws three input layers — the original
(faint), the smoothed (dark), and the pooled (blue) — and the gap between the
first two is precisely what the smoothing discarded.

Why both, and what the third number means
-----------------------------------------
Coarsening throws away within-block detail, and no model trained on the coarse
view can recover it. So raw-space error decomposes into two parts that must not
be confused:

    floor  = the error of the *true* coarse target expanded back to raw steps.
             This is what perfect coarse prediction would still cost. It is a
             property of the smoothing, F and the pooling, not of the model.
    raw    = the error of the model's prediction expanded back.

`raw - floor` is the model's actual contribution to raw error; `floor` alone is
the price of the coarsening. A run with a large F can look terrible in raw units
while being an excellent coarse forecaster, and the split tells you which.

Upsampling
----------
    step    (default) hold each coarse value across its F raw steps. Under mean
            pooling this is exactly what the prediction claims — a block average —
            so it invents nothing.
    linear  place each coarse value at its block centre and interpolate. Reads
            better, but the smooth ramps between points are drawn by the
            interpolator, not predicted by the model.

Settings are taken from the run's own config.json (F, pooling method, lengths,
ranges, channels) so the coarsening shown matches the one trained on; explicit
flags override.

Usage
-----
    python visualize_coarse.py --split val --n 6 --grid \
        --checkpoints ./runs/coarse4/ETTh1 --ckpt best_e10 \
        --data ETTh1 --dataset_path ../local_data
"""

import sys
import os
import json
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from data_provider import multi_data_provider, univariate_data_provider
from train_coarse import pool, _smooth_leaves, build_args as _coarse_args

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model = _cats_train.build_model


def upsample(coarse: np.ndarray, factor: int, method: str) -> np.ndarray:
    """[T, C] -> [T*factor, C]."""
    if factor <= 1:
        return coarse
    if method == 'linear':
        T, C = coarse.shape
        t_c = np.arange(T) * factor + (factor - 1) / 2.0
        t_r = np.arange(T * factor)
        return np.stack([np.interp(t_r, t_c, coarse[:, c]) for c in range(C)], axis=1)
    return np.repeat(coarse, factor, axis=0)


def adopt_config(args, argv):
    """Fill unspecified args from the run's config.json so the view matches training."""
    path = os.path.join(args.checkpoints, 'config.json')
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        cfg = json.load(fh)
    given = {a.lstrip('-') for a in argv if a.startswith('--')}
    adopted = {}
    for k, v in cfg.items():
        if k in ('checkpoints', 'ckpt', 'gpu', 'train_epochs'):
            continue
        if k in given or not hasattr(args, k):
            continue
        if getattr(args, k) != v:
            adopted[k] = v
            setattr(args, k, v)
    return adopted


def sample_panels(ax_c, ax_r, base_raw, base_sm, model, device, args, idx,
                  upsample_method, channel, legend=False):
    """Draw one sample in coarse space (left) and raw space (right).

    Two datasets over the same windows: `base_raw` is the untouched series, and
    `base_sm` has the run's --smooth_window applied. Pooling — and therefore the
    model input — comes from the smoothed one, so what is fed here is exactly what
    the model was trained on; the raw one is kept only so the plot can show what
    the smoothing discarded.
    """
    F = args.downsample_factor
    L, H = args.seq_len, args.pred_len
    x_raw, y_raw_full, _, _ = base_raw[idx]
    y_raw = y_raw_full[-H * F:]                       # the true future, raw steps
    x_sm, y_sm_full, _, _ = base_sm[idx]
    y_sm = y_sm_full[-H * F:]

    x_c = pool(x_sm, F, args.downsample_method)
    y_c = pool(y_sm, F, args.downsample_method)

    with torch.no_grad():
        pred = model(x_c.unsqueeze(0).float().to(device))[0, -H:].cpu().numpy()

    c = min(channel, x_raw.shape[1] - 1)
    xc, yc = x_c.numpy(), y_c.numpy()
    xr, yr = x_raw.numpy(), y_raw.numpy()
    xs, ys = x_sm.numpy(), y_sm.numpy()
    smoothed = (getattr(args, 'smooth_window', 0) or 0) > 1

    pred_up = upsample(pred, F, upsample_method)
    truth_up = upsample(yc, F, upsample_method)       # perfect coarse forecast

    mse_c = float(np.mean((pred[:, c] - yc[:, c]) ** 2))
    mse_r = float(np.mean((pred_up[:, c] - yr[:, c]) ** 2))
    mse_f = float(np.mean((truth_up[:, c] - yr[:, c]) ** 2))

    # --- coarse view ---
    t_in, t_fu = np.arange(L), np.arange(L, L + H)
    ax_c.plot(t_in, xc[:, c], color='steelblue', lw=1.5, label='pooled input')
    ax_c.plot(t_fu, yc[:, c], color='forestgreen', lw=1.5, ls='--', label='pooled truth')
    ax_c.plot(t_fu, pred[:, c], color='crimson', lw=1.5, label='prediction')
    ax_c.axvline(L, color='k', lw=0.8, ls=':')
    ax_c.set_title(f'#{idx}  coarse (F={F})   MSE={mse_c:.4f}', fontsize=9)
    ax_c.grid(alpha=0.3)

    # --- raw view: original -> smoothed -> pooled -> predicted ---
    t_in, t_fu = np.arange(L * F), np.arange(L * F, (L + H) * F)
    ax_r.plot(t_in, xr[:, c], color='0.75', lw=0.6, label='raw input')
    if smoothed:
        ax_r.plot(t_in, xs[:, c], color='0.35', lw=0.9, label='smoothed')
    ax_r.plot(t_in, upsample(xc, F, upsample_method)[:, c], color='steelblue',
              lw=1.2, label='pooled input')
    ax_r.plot(t_fu, yr[:, c], color='0.75', lw=0.6, label='raw truth')
    if smoothed:
        ax_r.plot(t_fu, ys[:, c], color='0.35', lw=0.9)
    ax_r.plot(t_fu, truth_up[:, c], color='forestgreen', lw=1.2, ls='--',
              label='pooled truth')
    ax_r.plot(t_fu, pred_up[:, c], color='crimson', lw=1.5, label='prediction')
    ax_r.axvline(L * F, color='k', lw=0.8, ls=':')
    ax_r.set_title(f'raw   MSE={mse_r:.4f}   floor={mse_f:.4f}'
                   f'   model adds {mse_r - mse_f:+.4f}', fontsize=9)
    ax_r.grid(alpha=0.3)
    if legend:
        ax_c.legend(fontsize=7)
        ax_r.legend(fontsize=7, ncol=2)
    return mse_c, mse_r, mse_f


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--split', type=str, default='val', choices=['train', 'val', 'test'])
    p.add_argument('--n', type=int, default=6)
    p.add_argument('--from_end', action='store_true')
    p.add_argument('--grid', action='store_true')
    p.add_argument('--out', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='./coarse_plots')
    p.add_argument('--plot_channel', type=int, default=0)
    p.add_argument('--upsample', type=str, default='step', choices=['step', 'linear'])
    p.add_argument('--ckpt', type=str, default='best_e1')
    p.add_argument('--no_config', action='store_true')
    viz, remaining = p.parse_known_args()

    sys.argv = [sys.argv[0]] + remaining
    args = _coarse_args()
    args.ckpt = viz.ckpt
    if not viz.no_config:
        adopted = adopt_config(args, remaining)
        if adopted is None:
            print(f'  (no config.json in {args.checkpoints})', flush=True)
        elif adopted:
            print('  adopted from config.json: '
                  + ', '.join(f'{k}={v}' for k, v in sorted(adopted.items())), flush=True)

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    F = args.downsample_factor

    # Base dataset at the scaled lengths — the raw windows the coarse view is
    # built from, kept here so both resolutions can be drawn.
    scaled = argparse.Namespace(**vars(args))
    scaled.seq_len = args.seq_len * F
    scaled.pred_len = args.pred_len * F
    scaled.label_len = 0
    provider = (univariate_data_provider if getattr(args, 'univariate', False)
                else multi_data_provider)
    # Two independent builds over the same windows: one left raw for display, one
    # smoothed exactly as the run was. Feeding the model an unsmoothed input when
    # it was trained on a smoothed one would silently mis-evaluate it.
    base_raw, _ = provider(scaled, viz.split)
    base_sm, _ = provider(scaled, viz.split)
    sw = getattr(args, 'smooth_window', 0) or 0
    if sw > 1:
        _smooth_leaves(base_sm, sw, getattr(args, 'smooth_kernel', 'hann'),
                       getattr(args, 'smooth_causal', False))
    N = len(base_raw)
    print(f'{viz.split}: {N:,} windows of {scaled.seq_len:,}+{scaled.pred_len:,} raw '
          f'steps  (F={F}, {args.downsample_method}'
          + (f', pre-smoothed {"causal" if getattr(args, "smooth_causal", False) else "centred"}'
             f' {args.smooth_kernel} {sw}' if sw > 1
             else ', no pre-smoothing') + ')', flush=True)
    if N == 0:
        raise SystemExit(f'{viz.split} split holds no window at F={F}.')

    n = min(viz.n, N)
    idxs = (list(range(max(0, N - n), N)) if viz.from_end
            else [int(i * (N - 1) / max(n - 1, 1)) for i in range(n)])

    model = build_model(args, base_raw.enc_in).to(device)
    ck = os.path.join(args.checkpoints, f'{args.ckpt}.pth')
    model.load_state_dict(torch.load(ck, map_location=device))
    model.eval()
    print(f'  loaded {ck}  (enc_in={base_raw.enc_in})', flush=True)

    stats = []
    if viz.grid:
        fig, axes = plt.subplots(n, 2, figsize=(15, 2.7 * n), squeeze=False)
        for r, i in enumerate(idxs):
            stats.append(sample_panels(axes[r][0], axes[r][1], base_raw, base_sm,
                                       model, device, args, i, viz.upsample,
                                       viz.plot_channel, legend=(r == 0)))
        fig.suptitle(f'{viz.split.upper()}  |  {args.checkpoints}  ckpt={args.ckpt}'
                     f'  |  left: coarse (what the model sees)   right: raw',
                     fontsize=11, fontweight='bold')
        plt.tight_layout(rect=[0, 0, 1, 0.98])
        out = viz.out or os.path.join(args.checkpoints, f'coarse_grid_{viz.split}.png')
        plt.savefig(out, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'Saved -> {out}', flush=True)
    else:
        os.makedirs(viz.out_dir, exist_ok=True)
        for i in idxs:
            fig, axes = plt.subplots(1, 2, figsize=(15, 3.2), squeeze=False)
            stats.append(sample_panels(axes[0][0], axes[0][1], base_raw, base_sm,
                                       model, device, args, i, viz.upsample,
                                       viz.plot_channel, legend=True))
            plt.tight_layout()
            out = os.path.join(viz.out_dir, f'coarse_{viz.split}_{i:06d}.png')
            plt.savefig(out, dpi=150, bbox_inches='tight')
            plt.close(fig)
            print(f'  Saved -> {out}', flush=True)

    c, r, f = (np.mean([s[k] for s in stats]) for k in range(3))
    print(f'\nover {len(stats)} samples:')
    print(f'  coarse MSE          {c:.4f}   (the task the model was trained on)')
    print(f'  raw MSE             {r:.4f}')
    floor_of = 'smoothing + pooling' if sw > 1 else 'pooling'
    print(f'  floor               {f:.4f}   (cost of {floor_of} alone — a perfect '
          f'coarse forecast is still this bad in raw units)')
    print(f'  model contribution  {r - f:+.4f}   ({100 * (f / r if r else 0):.0f}% of raw error '
          f'is the coarsening, not the model)')


if __name__ == '__main__':
    main()
