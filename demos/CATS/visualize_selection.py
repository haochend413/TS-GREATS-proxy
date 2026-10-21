#!/usr/bin/env python3
"""Visualize which training samples GREATS selected during training.

Reads selection_log.json produced by train_greats_logselect.py.

Two modes:

  --mode freq
    Show selection frequency across the dataset.
    For each channel: scatter / histogram of how often each window_start
    was selected over all logged steps. Reveals temporal bias.

  --mode samples  (default)
    Pick specific logged steps and draw the raw time-series of each
    selected sample. Requires the original CSV data flags.

Usage examples:

  # Frequency map (no data needed)
  python visualize_selection.py \
      --log checkpoints/selection_log.json \
      --mode freq --out freq.png

  # Show selected samples at step 42
  python visualize_selection.py \
      --log checkpoints/selection_log.json \
      --mode samples --step 42 \
      --data ETTh1 --dataset_path ../local_data \
      --univariate --features M --seq_len 96 --pred_len 96 \
      --out step42.png

  # Show selected samples from the first greats-active step
  python visualize_selection.py \
      --log checkpoints/selection_log.json \
      --mode samples --step first_active \
      ...same data flags...
"""

import sys
import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(description='Visualize GREATS selection log')
    p.add_argument('--log',          type=str, required=True,
                   help='Path to selection_log.json')
    p.add_argument('--mode',         type=str, default='samples',
                   choices=['samples', 'freq'],
                   help='"samples": show time-series of selected samples at a given step. '
                        '"freq": show how often each window_start was selected across all steps.')
    # ── step selection (samples mode) ──────────────────────────────────────
    p.add_argument('--step',         type=str, default='first_active',
                   help='Which logged step to visualize. '
                        'Integer (global_step number), "first_active" (first GREATS-on step), '
                        '"last", or "all" (one panel per step, printed to --out_dir).')
    p.add_argument('--out_dir',      type=str, default='./selection_plots',
                   help='Output directory when --step all')
    # ── frequency mode ─────────────────────────────────────────────────────
    p.add_argument('--channels_show', type=int, nargs='+', default=None,
                   help='Channels to include in freq plot. Default: all.')
    p.add_argument('--greats_only',  action='store_true',
                   help='Ignore warmup steps (greats_active=False) in freq mode.')
    # ── data (needed for samples mode) ─────────────────────────────────────
    p.add_argument('--data',         type=str, nargs='+', default=None)
    p.add_argument('--dataset_path', type=str, default=None)
    p.add_argument('--cache_dir',    type=str, default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--features',     type=str, default='M')
    p.add_argument('--target',       type=str, default='OT')
    p.add_argument('--seq_len',      type=int, default=None)
    p.add_argument('--label_len',    type=int, default=48)
    p.add_argument('--pred_len',     type=int, default=None)
    p.add_argument('--batch_size',   type=int, default=32)
    p.add_argument('--num_workers',  type=int, default=0)
    p.add_argument('--univariate',   action='store_true', default=True)
    # ── output ─────────────────────────────────────────────────────────────
    p.add_argument('--out',          type=str, default=None,
                   help='Output PNG path. Defaults to <log_dir>/selection_<mode>.png')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_log(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def _resolve_step(steps: list, spec: str):
    """Return a list of step-records matching the spec."""
    if spec == 'all':
        return steps
    if spec == 'first_active':
        for s in steps:
            if s['greats_active']:
                return [s]
        return [steps[0]]
    if spec == 'last':
        return [steps[-1]]
    target = int(spec)
    matched = [s for s in steps if s['global_step'] == target]
    if not matched:
        available = [s['global_step'] for s in steps]
        raise ValueError(
            f'Step {target} not found in log. Available: {available[:10]}...'
        )
    return matched


# ---------------------------------------------------------------------------
# Mode: samples
# ---------------------------------------------------------------------------

def _load_train_ds(log: dict, args):
    from data_provider import univariate_data_provider
    cfg = argparse.Namespace(
        data         = args.data or log['config']['data'],
        dataset_path = args.dataset_path or log['config'].get('dataset_path'),
        cache_dir    = args.cache_dir,
        features     = args.features,
        target       = args.target,
        seq_len      = args.seq_len  or log['config']['seq_len'],
        label_len    = args.label_len,
        pred_len     = args.pred_len or log['config']['pred_len'],
        batch_size   = args.batch_size,
        num_workers  = args.num_workers,
        univariate   = True,
    )
    ds, _ = univariate_data_provider(cfg, 'train')
    return ds, cfg


def _plot_step_samples(step_rec: dict, ds, cfg, out_path: str):
    selected = step_rec['selected']
    n = len(selected)
    if n == 0:
        print(f'  Step {step_rec["global_step"]}: no selections recorded, skipping.')
        return

    ncols = min(4, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 6, nrows * 3.5),
                             squeeze=False)

    t_x = np.arange(cfg.seq_len)

    for plot_i, sel in enumerate(selected):
        row, col = divmod(plot_i, ncols)
        ax = axes[row][col]
        ds_idx      = sel['dataset_idx']
        window_start = sel['window_start']
        channel      = sel['channel']

        try:
            seq_x, seq_y, _, _ = ds[ds_idx]
        except Exception as e:
            ax.set_title(f'#{ds_idx} ERROR: {e}', fontsize=8)
            continue

        x_np = seq_x[:, 0].numpy()
        t_global_start = window_start  # offset in train timeline

        ax.plot(t_x + t_global_start, x_np, color='steelblue', lw=1.5)
        ax.set_title(
            f'ds_idx={ds_idx}  win={window_start}  ch={channel}',
            fontsize=8,
        )
        ax.set_xlabel('Train timeline offset', fontsize=7)
        ax.grid(True, alpha=0.3)

    for i in range(n, nrows * ncols):
        axes[i // ncols][i % ncols].set_visible(False)

    greats_str = 'GREATS-on' if step_rec['greats_active'] else 'warmup'
    fig.suptitle(
        f'Selected samples  |  step={step_rec["global_step"]}  '
        f'epoch={step_rec["epoch"]}  {greats_str}  '
        f'({step_rec["n_selected"]}/{step_rec["batch_size"]} kept)',
        fontsize=11, fontweight='bold',
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_path}')


# ---------------------------------------------------------------------------
# Mode: freq
# ---------------------------------------------------------------------------

def _plot_freq(log: dict, args, out_path: str):
    steps = log['steps']
    seq_len      = log.get('seq_len', 96)
    total        = log.get('total_train_samples', None)

    if args.greats_only:
        steps = [s for s in steps if s['greats_active']]
    if not steps:
        print('No steps to plot (maybe all filtered by --greats_only).')
        return

    # Collect (window_start, channel) pairs across all steps
    all_windows  = []
    all_channels = []
    for s in steps:
        for sel in s['selected']:
            all_windows.append(sel['window_start'])
            all_channels.append(sel['channel'])

    all_windows  = np.array(all_windows)
    all_channels = np.array(all_channels)

    unique_channels = sorted(set(all_channels.tolist()))
    if args.channels_show:
        unique_channels = [c for c in unique_channels if c in args.channels_show]

    n_ch = len(unique_channels)
    if n_ch == 0:
        print('No channels to plot.')
        return

    fig, axes = plt.subplots(n_ch, 1,
                             figsize=(14, max(3, 2.5 * n_ch)),
                             squeeze=False)

    cmap   = cm.viridis
    colors = [cmap(i / max(n_ch - 1, 1)) for i in range(n_ch)]

    for plot_i, ch in enumerate(unique_channels):
        ax = axes[plot_i][0]
        mask    = (all_channels == ch)
        windows = all_windows[mask]

        if len(windows) == 0:
            ax.set_ylabel(f'ch {ch}', fontsize=9)
            continue

        # Histogram of window_start
        max_win = int(windows.max()) + seq_len + 1
        bins    = np.arange(0, max_win + 1, max(1, max_win // 200))
        ax.hist(windows, bins=bins, color=colors[plot_i], alpha=0.75, edgecolor='none')
        ax.set_ylabel(f'ch {ch}', fontsize=9)
        ax.set_xlabel('window_start (train timeline offset)', fontsize=8)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_title(
            f'Channel {ch}  —  {len(windows):,} selections over {len(steps):,} steps',
            fontsize=9,
        )

    greats_label = 'GREATS-active steps only' if args.greats_only else 'all logged steps'
    fig.suptitle(
        f'GREATS selection frequency  |  {greats_label}  |  total train samples={total}',
        fontsize=11, fontweight='bold',
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {out_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = build_args()
    log  = _load_log(args.log)

    log_dir  = os.path.dirname(os.path.abspath(args.log))
    default_out = os.path.join(log_dir, f'selection_{args.mode}.png')
    out_path = args.out or default_out

    steps = log['steps']
    print(f'Loaded {len(steps)} step records from {args.log}', flush=True)

    if args.mode == 'freq':
        _plot_freq(log, args, out_path)

    else:  # samples
        step_spec = args.step
        matched   = _resolve_step(steps, step_spec)

        print('Loading training dataset ...', flush=True)
        ds, cfg = _load_train_ds(log, args)
        print(f'  {len(ds):,} train samples', flush=True)

        if step_spec == 'all':
            os.makedirs(args.out_dir, exist_ok=True)
            for rec in matched:
                fname = os.path.join(args.out_dir, f'step_{rec["global_step"]:06d}.png')
                _plot_step_samples(rec, ds, cfg, fname)
        else:
            _plot_step_samples(matched[0], ds, cfg, out_path)


if __name__ == '__main__':
    main()
