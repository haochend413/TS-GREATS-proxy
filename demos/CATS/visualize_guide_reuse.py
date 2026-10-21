#!/usr/bin/env python3
"""Visualize per-sample loss fluctuation from train_greats_reuseguide_savematrix.py's
guide_traces/*.json files — one guiding batch reused across multiple consecutive
training steps, with its per-sample loss retraced after every step's model update.

Modes
-----
  window   Plot a single reuse window: one line per guiding sample, x = step
           within the window (0 = baseline, before any update in this window),
           y = loss. Shows exactly how each sample's loss moved while its own
           batch was actively being used.

  concat   Plot every window in a trace directory back to back, x = global_step
           (continuous across the whole run), with a vertical dashed line at
           each window boundary (where the guiding batch was swapped). Shows
           the fluctuation pattern across the entire training run at a glance.

  sample   Pick one specific validation sample (--index, its dataset index)
           from one specific reuse window (--batch_id), and plot its actual
           input/forecast sequence side by side with its loss trajectory
           across that window. Rebuilds the guiding dataset from
           <checkpoints>/config.json (found automatically next to
           guide_traces/), so that must still be reachable. If the training
           run saved window-aligned checkpoints (the default —
           <checkpoints>/step_ckpts/step_<N>.pth, see --no_step_ckpts in the
           training script), the model's actual prediction at the window's
           start and end is also overlaid on the sequence plot; otherwise
           that overlay is silently skipped.

  batch    Give it just --batch_id: everything about that one batch on a
           single PNG. Top panel: every sample's loss curve for that window
           (like --mode window). Below it, one panel per sample: its actual
           shape plus the prediction-@-start / prediction-@-end overlay
           (like --mode sample's left panel, minus the loss subplot, since
           that's already covered by the top panel). Each sample's color is
           consistent between the top panel's curve and its own panel's
           title, so you can tell at a glance which curve is which index.

Usage
-----
  python visualize_guide_reuse.py --trace ./checkpoints/guide_traces/trace_batch0003_step000012.json --mode window
  python visualize_guide_reuse.py --trace_dir ./checkpoints/guide_traces --mode concat
  python visualize_guide_reuse.py --trace_dir ./checkpoints/guide_traces --mode sample --batch_id 3 --index 1560
  python visualize_guide_reuse.py --trace_dir ./checkpoints/guide_traces --mode batch --batch_id 3
"""

import sys
import os
import re
import json
import glob
import math
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)


def build_args():
    p = argparse.ArgumentParser()
    p.add_argument('--trace',     type=str, default=None,
                   help='Path to a single trace_batch*.json file (--mode window)')
    p.add_argument('--trace_dir', type=str, default=None,
                   help='Directory of trace_batch*.json files (--mode concat, or --mode window '
                        'with --batch_id instead of --trace)')
    p.add_argument('--batch_id',  type=int, default=None,
                   help='Which batch_id to plot from --trace_dir (--mode window/sample). '
                        'Default: the first one found.')
    p.add_argument('--index',     type=int, default=None,
                   help='Dataset index of the specific validation sample to inspect (--mode sample). '
                        'Must be one of the sample\'s guiding batch\'s guide_indices.')
    p.add_argument('--mode',      type=str, default='window',
                   choices=['window', 'concat', 'sample', 'batch'])
    p.add_argument('--max_samples', type=int, default=None,
                   help='Cap the number of sample lines drawn per window (default: all)')
    p.add_argument('--out',       type=str, default=None,
                   help='Output PNG path. Default: alongside the input.')
    return p.parse_args()


def _load_trace_dir(trace_dir):
    paths = sorted(glob.glob(os.path.join(trace_dir, 'trace_batch*.json')),
                    key=lambda p: [int(x) for x in re.findall(r'\d+', os.path.basename(p))])
    if not paths:
        raise ValueError(f'No trace_batch*.json files found in {trace_dir}')
    return paths


def _resolve_trace(args):
    """Return (trace_dict, source_path) per --trace / --trace_dir + --batch_id."""
    if args.trace:
        return json.load(open(args.trace)), args.trace

    if not args.trace_dir:
        raise ValueError('Need --trace or --trace_dir')
    paths = _load_trace_dir(args.trace_dir)
    if args.batch_id is not None:
        matched = [p for p in paths if json.load(open(p))['batch_id'] == args.batch_id]
        if not matched:
            raise ValueError(f'No trace with batch_id={args.batch_id} in {args.trace_dir}')
        src = matched[0]
    else:
        src = paths[0]
    return json.load(open(src)), src


def _checkpoints_dir_from_trace_src(trace_src: str) -> str:
    """<checkpoints> is always the parent of guide_traces/, which is always
    the parent (or self) of a trace file / the guide_traces dir itself."""
    guide_traces_dir = trace_src if os.path.isdir(trace_src) else os.path.dirname(os.path.abspath(trace_src))
    return os.path.dirname(os.path.abspath(guide_traces_dir))


def _find_config(trace_src: str) -> dict:
    """Locate <checkpoints>/config.json, given a trace file path or the
    guide_traces directory itself — config.json is always its sibling."""
    cfg_path = os.path.join(_checkpoints_dir_from_trace_src(trace_src), 'config.json')
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(
            f'Could not find {cfg_path} — expected config.json next to the guide_traces '
            f'directory (<checkpoints>/config.json, saved by train_greats_reuseguide_savematrix.py).')
    with open(cfg_path) as f:
        return json.load(f)


def _rebuild_guide_dataset(config: dict):
    """Reconstruct the guiding/validation dataset from the run's saved config,
    so we can pull out a specific sample's actual (input, target) sequence —
    the trace logs only store loss numbers, not the raw sample data."""
    sys.path.insert(0, MODEL_DIR)
    sys.path.insert(0, DEMOS_DIR)
    from train_greats_reuseguide_savematrix import _data_provider

    guide_args = argparse.Namespace(**config)
    guide_args.data = config['greats_data']
    ds, _ = _data_provider(guide_args, 'val', data_attr='data')
    return ds


def _load_model_at_step(config: dict, ds, trace_src: str, step: int):
    """Load the window-aligned checkpoint saved by train_greats_reuseguide_savematrix.py
    at exactly global_step `step` (<checkpoints>/step_ckpts/step_<step>.pth).
    Returns None if it doesn't exist (older run, or trained with --no_step_ckpts) —
    caller should skip the prediction overlay in that case rather than guess."""
    sys.path.insert(0, MODEL_DIR)
    sys.path.insert(0, DEMOS_DIR)
    from train_greats_reuseguide_savematrix import build_model

    ckpt_path = os.path.join(_checkpoints_dir_from_trace_src(trace_src), 'step_ckpts', f'step_{step:06d}.pth')
    if not os.path.exists(ckpt_path):
        print(f'  Note: no checkpoint at {ckpt_path} — skipping this prediction '
              f'(older run, or trained with --no_step_ckpts).')
        return None

    print(f'  Loading checkpoint ← {ckpt_path}')
    model = build_model(argparse.Namespace(**config), ds.enc_in)
    model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
    model.eval()
    return model


@torch.no_grad()
def _predict(model, seq_x: torch.Tensor, pred_len: int):
    bx  = seq_x.unsqueeze(0).float()
    out = model(bx)[:, -pred_len:, :]
    return out[0, :, 0].numpy()


def _plot_window(trace, max_samples, out_path):
    guide_indices = trace['guide_indices']
    baseline      = trace['baseline_loss']
    steps         = trace['steps']
    n             = len(guide_indices) if max_samples is None else min(max_samples, len(guide_indices))

    xs = [0] + [s['step_in_window'] for s in steps]
    fig, ax = plt.subplots(figsize=(max(6, len(xs) * 0.8), 5))

    cmap = plt.get_cmap('tab20' if n <= 20 else 'nipy_spectral')
    for i in range(n):
        ys = [baseline[i]] + [s['guide_losses'][i] for s in steps]
        ax.plot(xs, ys, marker='o', markersize=3, lw=1.2, color=cmap(i / max(1, n - 1)),
                 label=f'idx={guide_indices[i]}')

    ax.axvline(0, color='black', lw=0.8, ls=':', alpha=0.6)
    ax.set_xlabel('step within reuse window (0 = baseline, before any update)', fontsize=10)
    ax.set_ylabel('per-sample loss', fontsize=10)
    ax.set_title(
        f'Guiding batch {trace["batch_id"]}  |  steps {trace["start_global_step"]}–{trace["end_global_step"]}  '
        f'({"complete" if trace["complete"] else "partial"}, {len(guide_indices)} samples)',
        fontsize=10,
    )
    if n <= 20:
        ax.legend(fontsize=7, loc='upper right', ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_path}')


def _plot_concat(paths, max_samples, out_path):
    fig, ax = plt.subplots(figsize=(max(10, len(paths) * 0.6), 5.5))
    cmap = plt.get_cmap('viridis')

    for w_i, path in enumerate(paths):
        trace = json.load(open(path))
        guide_indices = trace['guide_indices']
        baseline      = trace['baseline_loss']
        steps         = trace['steps']
        n = len(guide_indices) if max_samples is None else min(max_samples, len(guide_indices))

        xs = [trace['start_global_step'] - 1] + [s['global_step'] for s in steps]
        color = cmap(w_i / max(1, len(paths) - 1))
        for i in range(n):
            ys = [baseline[i]] + [s['guide_losses'][i] for s in steps]
            ax.plot(xs, ys, lw=0.8, alpha=0.6, color=color)

        ax.axvline(xs[0], color='gray', lw=0.6, ls=':', alpha=0.5)

    ax.set_xlabel('global_step', fontsize=10)
    ax.set_ylabel('per-sample loss', fontsize=10)
    ax.set_title(
        f'Guiding-batch loss fluctuation across {len(paths)} reuse windows\n'
        f'(color = window order; dotted lines = window boundaries / batch swaps)',
        fontsize=10,
    )
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_path}')


def _plot_sample(trace, config, index, trace_src, out_path):
    guide_indices = trace['guide_indices']
    if index not in guide_indices:
        raise ValueError(
            f'Sample index {index} is not in batch {trace["batch_id"]}\'s guiding batch. '
            f'Its guide_indices are: {guide_indices}')
    pos = guide_indices.index(index)

    print('  Rebuilding guiding dataset from config ...')
    ds       = _rebuild_guide_dataset(config)
    pred_len = config['pred_len']

    seq_x, seq_y, _, _ = ds[index]
    ctx      = seq_x.numpy()[:, 0]
    tgt_full = seq_y.numpy()[:, 0]
    forecast = tgt_full[-pred_len:]

    baseline = trace['baseline_loss'][pos]
    steps    = trace['steps']
    xs_loss  = [0] + [s['step_in_window'] for s in steps]
    ys_loss  = [baseline] + [s['guide_losses'][pos] for s in steps]

    # Model predictions at the window's start/end, if the training run saved
    # window-aligned checkpoints (see --no_step_ckpts in the training script).
    start_step  = trace['start_global_step'] - 1
    end_step    = trace['end_global_step']
    model_start = _load_model_at_step(config, ds, trace_src, start_step)
    model_end   = _load_model_at_step(config, ds, trace_src, end_step)
    pred_start  = _predict(model_start, seq_x, pred_len) if model_start is not None else None
    pred_end    = _predict(model_end,   seq_x, pred_len) if model_end   is not None else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    xs_ctx = np.arange(len(ctx))
    xs_fc  = np.arange(len(ctx), len(ctx) + len(forecast))
    ax1.plot(xs_ctx, ctx, color='gray', lw=1, label='input context')
    ax1.plot(xs_fc, forecast, color='crimson', lw=1.4, label='forecast target')
    if pred_start is not None:
        ax1.plot(xs_fc, pred_start, color='darkorange', lw=1.2, ls='--',
                  label=f'prediction @ window start (step {start_step})')
    if pred_end is not None:
        ax1.plot(xs_fc, pred_end, color='black', lw=1.2, ls='--',
                  label=f'prediction @ window end (step {end_step})')
    ax1.axvline(len(ctx), color='black', lw=0.6, ls=':')
    ax1.set_xlabel('time step', fontsize=9)
    ax1.set_ylabel('value', fontsize=9)
    ax1.set_title(f'Sample shape (dataset index {index})', fontsize=10)
    ax1.legend(fontsize=7)
    ax1.tick_params(labelsize=7)
    ax1.grid(True, alpha=0.3)

    ax2.plot(xs_loss, ys_loss, marker='o', color='steelblue', lw=1.6)
    ax2.axvline(0, color='black', lw=0.8, ls=':', alpha=0.6)
    ax2.set_xlabel('step within reuse window (0 = baseline)', fontsize=9)
    ax2.set_ylabel('loss', fontsize=9)
    ax2.set_title(
        f'Loss trajectory  |  batch {trace["batch_id"]}  '
        f'steps {trace["start_global_step"]}–{trace["end_global_step"]}',
        fontsize=10,
    )
    ax2.grid(True, alpha=0.3)

    fig.suptitle(f'Validation sample idx={index}  in guiding batch {trace["batch_id"]}', fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_path}')
    print(f'  loss: baseline={baseline:.4f}  final={ys_loss[-1]:.4f}  delta={ys_loss[-1] - baseline:+.4f}')


def _plot_batch(trace, config, trace_src, max_samples, out_path):
    guide_indices = trace['guide_indices']
    n_total = len(guide_indices)
    n = n_total if max_samples is None else min(max_samples, n_total)

    print('  Rebuilding guiding dataset from config ...')
    ds       = _rebuild_guide_dataset(config)
    pred_len = config['pred_len']

    baseline = trace['baseline_loss']
    steps    = trace['steps']
    xs_loss  = [0] + [s['step_in_window'] for s in steps]

    # Model predictions at the window's start/end (loaded once, reused for
    # every sample panel below) — silently skipped if not available.
    start_step  = trace['start_global_step'] - 1
    end_step    = trace['end_global_step']
    model_start = _load_model_at_step(config, ds, trace_src, start_step)
    model_end   = _load_model_at_step(config, ds, trace_src, end_step)

    cmap = plt.get_cmap('tab20' if n_total <= 20 else 'nipy_spectral')

    n_cols = min(4, max(1, n))
    n_rows = math.ceil(n / n_cols)
    fig = plt.figure(figsize=(4.2 * n_cols, 4.5 + 3.4 * n_rows))
    gs = fig.add_gridspec(n_rows + 1, n_cols,
                            height_ratios=[3] + [2.2] * n_rows, hspace=0.6, wspace=0.35)

    # --- top panel: loss curves for every sample, colored consistently ---
    ax_loss = fig.add_subplot(gs[0, :])
    for i in range(n_total):
        ys = [baseline[i]] + [s['guide_losses'][i] for s in steps]
        ax_loss.plot(xs_loss, ys, marker='o', markersize=3, lw=1.2, color=cmap(i / max(1, n_total - 1)),
                      label=f'idx={guide_indices[i]}')
    ax_loss.axvline(0, color='black', lw=0.8, ls=':', alpha=0.6)
    ax_loss.set_xlabel('step within reuse window (0 = baseline)', fontsize=9)
    ax_loss.set_ylabel('per-sample loss', fontsize=9)
    ax_loss.set_title(
        f'Guiding batch {trace["batch_id"]}  |  steps {trace["start_global_step"]}–{trace["end_global_step"]}  '
        f'({"complete" if trace["complete"] else "partial"}, {n_total} samples)',
        fontsize=11,
    )
    if n_total <= 20:
        ax_loss.legend(fontsize=6.5, loc='upper right', ncol=min(4, n_total))
    ax_loss.grid(True, alpha=0.3)

    # --- one panel per sample: shape + prediction @ start/end ---
    for i in range(n):
        idx   = guide_indices[i]
        color = cmap(i / max(1, n_total - 1))
        ax    = fig.add_subplot(gs[1 + i // n_cols, i % n_cols])

        seq_x, seq_y, _, _ = ds[idx]
        ctx      = seq_x.numpy()[:, 0]
        tgt_full = seq_y.numpy()[:, 0]
        forecast = tgt_full[-pred_len:]
        xs_ctx = np.arange(len(ctx))
        xs_fc  = np.arange(len(ctx), len(ctx) + len(forecast))

        ax.plot(xs_ctx, ctx, color='gray', lw=0.9)
        ax.plot(xs_fc, forecast, color=color, lw=1.4, label='ground truth')
        if model_start is not None:
            ax.plot(xs_fc, _predict(model_start, seq_x, pred_len), color='darkorange', lw=1.0, ls='--',
                     label='pred @ start')
        if model_end is not None:
            ax.plot(xs_fc, _predict(model_end, seq_x, pred_len), color='black', lw=1.0, ls='--',
                     label='pred @ end')
        ax.axvline(len(ctx), color='black', lw=0.5, ls=':')
        ax.set_title(f'idx={idx}', fontsize=9, color=color, fontweight='bold')
        ax.tick_params(labelsize=6)
        if i == 0:
            ax.legend(fontsize=6, loc='best')

    fig.suptitle(f'Guiding batch {trace["batch_id"]} — loss fluctuation + per-sample predictions', fontsize=13)
    fig.subplots_adjust(top=0.93)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_path}')


def main():
    args = build_args()

    if args.mode == 'window':
        trace, src = _resolve_trace(args)
        out = args.out or src.replace('.json', '_window.png')
        _plot_window(trace, args.max_samples, out)

    elif args.mode == 'sample':
        if args.index is None:
            raise ValueError('--mode sample needs --index (the dataset index to inspect)')
        trace, src = _resolve_trace(args)
        config = _find_config(src)
        out = args.out or src.replace('.json', f'_sample{args.index}.png')
        _plot_sample(trace, config, args.index, src, out)

    elif args.mode == 'batch':
        trace, src = _resolve_trace(args)
        config = _find_config(src)
        out = args.out or src.replace('.json', '_batch_overview.png')
        _plot_batch(trace, config, src, args.max_samples, out)

    else:
        if not args.trace_dir:
            raise ValueError('--mode concat needs --trace_dir')
        paths = _load_trace_dir(args.trace_dir)
        print(f'Loaded {len(paths)} windows from {args.trace_dir}')
        out = args.out or os.path.join(args.trace_dir, 'guide_reuse_concat.png')
        _plot_concat(paths, args.max_samples, out)


if __name__ == '__main__':
    main()
