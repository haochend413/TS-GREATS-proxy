#!/usr/bin/env python3
"""Visualize training loss from loss_log.json produced by train.py / train_greats.py.

Usage
-----
  # Single run
  python visualize_loss.py --log ./checkpoints/loss_log.json

  # Compare two runs on the same axes
  python visualize_loss.py \
      --log ./checkpoints_baseline/loss_log.json \
           ./checkpoints_greats/loss_log.json \
      --labels baseline greats

  # Smooth heavily and save
  python visualize_loss.py --log ./checkpoints/loss_log.json --smooth 50 --out loss.png
"""

import sys
import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


def build_args():
    p = argparse.ArgumentParser()
    p.add_argument('--log',    type=str, nargs='+', required=True,
                   help='Path(s) to loss_log.json file(s)')
    p.add_argument('--labels', type=str, nargs='+', default=None,
                   help='Display labels for each log (default: directory name)')
    p.add_argument('--smooth', type=int, default=20,
                   help='Exponential moving average window (default: 20, 1 = raw)')
    p.add_argument('--out',    type=str, default=None,
                   help='Output PNG path (default: loss_comparison.png in cwd)')
    p.add_argument('--xaxis',  type=str, default='step',
                   choices=['step', 'epoch'],
                   help='X-axis unit (default: step)')
    return p.parse_args()


def _load(path):
    with open(path) as f:
        return json.load(f)


def _label(path, idx):
    """Fallback label: parent directory name."""
    return os.path.basename(os.path.dirname(os.path.abspath(path)))


def _ema(values, alpha):
    """Exponential moving average smoothing."""
    out = np.empty(len(values))
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return out


def _smooth(values, window):
    if window <= 1:
        return np.array(values, dtype=float)
    alpha = 2.0 / (window + 1)
    return _ema(np.array(values, dtype=float), alpha)


def main():
    args   = build_args()
    logs   = [_load(p) for p in args.log]
    labels = args.labels or [_label(p, i) for i, p in enumerate(args.log)]

    if len(labels) < len(logs):
        labels += [_label(args.log[i], i) for i in range(len(labels), len(logs))]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8),
                             gridspec_kw={'height_ratios': [3, 1]})
    ax_loss, ax_epoch = axes

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    for idx, (data, label) in enumerate(zip(logs, labels)):
        steps  = data['steps']
        color  = colors[idx % len(colors)]

        xs     = [s['epoch'] if args.xaxis == 'epoch' else s['global_step']
                  for s in steps]
        losses = [s['loss'] for s in steps]

        raw_arr      = np.array(losses)
        smoothed_arr = _smooth(losses, args.smooth)

        # Raw loss (faint)
        ax_loss.plot(xs, raw_arr, color=color, alpha=0.18, linewidth=0.8)
        # Smoothed loss
        ax_loss.plot(xs, smoothed_arr, color=color, linewidth=1.8,
                     label=f'{label}  (final={losses[-1]:.4f})')

        # GREATS active marker (only present in train_greats logs)
        greats_flags = [s.get('greats_active') for s in steps]
        if any(f is not None for f in greats_flags):
            warmup_end = next((s['global_step'] for s in steps
                               if s.get('greats_active') is True), None)
            if warmup_end is not None:
                x_mark = warmup_end if args.xaxis == 'step' else \
                         next(s['epoch'] for s in steps
                              if s['global_step'] == warmup_end)
                ax_loss.axvline(x_mark, color=color, lw=1.0, ls=':',
                                alpha=0.7, label=f'{label} GREATS start')

        # Epoch boundary markers (bottom panel)
        epoch_ends = {}
        for s in steps:
            e = s['epoch']
            x = s['epoch'] if args.xaxis == 'epoch' else s['global_step']
            epoch_ends[e] = x
        for e, x in sorted(epoch_ends.items()):
            ax_epoch.axvline(x, color=color, lw=0.8, alpha=0.5)

    # Epoch boundaries on loss plot
    if args.xaxis == 'step' and len(logs) > 0:
        all_steps = logs[0]['steps']
        epoch_ends = {}
        for s in all_steps:
            epoch_ends[s['epoch']] = s['global_step']
        for e, x in sorted(epoch_ends.items()):
            ax_loss.axvline(x, color='grey', lw=0.6, ls='--', alpha=0.4)
            ax_loss.text(x, ax_loss.get_ylim()[0], f'E{e}', fontsize=6,
                         color='grey', va='bottom', ha='right')

    ax_loss.set_ylabel('Loss', fontsize=10)
    ax_loss.set_title('Training loss' +
                      (f'  (EMA smooth={args.smooth})' if args.smooth > 1 else ''),
                      fontsize=11)
    ax_loss.legend(fontsize=8, loc='upper right')
    ax_loss.grid(True, alpha=0.3)
    ax_loss.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # Bottom panel: per-epoch mean loss
    ax_epoch.set_ylabel('Epoch mean', fontsize=9)
    ax_epoch.set_xlabel('Global step' if args.xaxis == 'step' else 'Epoch', fontsize=10)
    for idx, (data, label) in enumerate(zip(logs, labels)):
        color  = colors[idx % len(colors)]
        steps  = data['steps']
        by_epoch = {}
        for s in steps:
            by_epoch.setdefault(s['epoch'], []).append(s['loss'])
        epoch_nums  = sorted(by_epoch)
        epoch_means = [np.mean(by_epoch[e]) for e in epoch_nums]
        # x position: last step of each epoch
        if args.xaxis == 'step':
            epoch_xs = [max(s['global_step'] for s in steps if s['epoch'] == e)
                        for e in epoch_nums]
        else:
            epoch_xs = epoch_nums
        ax_epoch.plot(epoch_xs, epoch_means, 'o-', color=color,
                      markersize=4, linewidth=1.2, label=label)
    ax_epoch.legend(fontsize=7, loc='upper right')
    ax_epoch.grid(True, alpha=0.3)
    ax_epoch.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    plt.tight_layout()
    out = args.out or 'loss_comparison.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {out}')


if __name__ == '__main__':
    main()
