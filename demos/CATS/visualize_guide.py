#!/usr/bin/env python3
"""Visualize guide (validation) sample losses and gradient norms from s_matrix.json.

Each record in s_matrix.json produced by train_greats_savematrix.py contains:
  guide_losses      [B_gu]  per-sample MSE loss of each guide sample
  guide_grad_norms  [B_gu]  L2 norm of each guide sample's raw gradient vector

This script plots those quantities over training steps to reveal:
  - Which guide samples are consistently hard / easy
  - Whether guide gradient magnitudes grow or shrink during training
  - How diversity among guide losses / norms evolves

Usage
-----
  # All guide samples over all recorded steps
  python visualize_guide.py --log ./checkpoints/s_matrix.json

  # Only gradient norms
  python visualize_guide.py --log ./checkpoints/s_matrix.json --mode grad_norm

  # Single step inspection
  python visualize_guide.py --log ./checkpoints/s_matrix.json --step 200
"""

import sys
import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm


def build_args():
    p = argparse.ArgumentParser()
    p.add_argument('--log',  type=str, required=True,
                   help='Path to s_matrix.json')
    p.add_argument('--mode', type=str, default='both',
                   choices=['loss', 'grad_norm', 'both'],
                   help='Which quantity to plot (default: both)')
    p.add_argument('--step', type=str, default='all',
                   help='Step to inspect: integer, "first", "last", or "all" (default)')
    p.add_argument('--out',  type=str, default=None,
                   help='Output PNG (default: guide_<mode>.png beside the log file)')
    return p.parse_args()


def _load(path):
    with open(path) as f:
        return json.load(f)


def _resolve(records, spec):
    if spec == 'all':   return records
    if spec == 'first': return [records[0]]
    if spec == 'last':  return [records[-1]]
    target  = int(spec)
    matched = [r for r in records if r['global_step'] == target]
    if not matched:
        avail = [r['global_step'] for r in records]
        raise ValueError(f'Step {target} not found. Available: {avail}')
    return matched


# ---------------------------------------------------------------------------
# Single-step bar charts
# ---------------------------------------------------------------------------

def _plot_single(rec, mode, out_path):
    B_gu = rec['B_gu']
    xs   = np.arange(B_gu)
    step = rec['global_step']

    if mode == 'both':
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    else:
        fig, axes = plt.subplots(1, 1, figsize=(6, 4))
        axes = [axes]

    def _bar(ax, vals, title, color, ylabel):
        ax.bar(xs, vals, color=color, edgecolor='black', linewidth=0.5)
        ax.axhline(np.mean(vals), color='crimson', lw=1.5, ls='--',
                   label=f'mean={np.mean(vals):.4f}')
        ax.set_xticks(xs)
        ax.set_xticklabels([f'g{j}' for j in xs], fontsize=8)
        ax.set_xlabel('Guide sample index', fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(f'{title}  |  step={step}  epoch={rec["epoch"]}', fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(True, axis='y', alpha=0.3)

    if mode in ('loss', 'both'):
        _bar(axes[0], rec['guide_losses'], 'Guide MSE loss per sample',
             'steelblue', 'MSE loss')
    if mode in ('grad_norm', 'both'):
        ax_idx = 1 if mode == 'both' else 0
        _bar(axes[ax_idx], rec['guide_grad_norms'], 'Guide gradient L2 norm per sample',
             'darkorange', '‖∇‖₂')

    fig.suptitle(f'Guide sample statistics  |  B_gu={B_gu}', fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {out_path}')


# ---------------------------------------------------------------------------
# Multi-step trajectory plots
# ---------------------------------------------------------------------------

def _plot_trajectory(records, mode, out_path):
    steps  = [r['global_step'] for r in records]
    B_gu   = records[0]['B_gu']
    colors = cm.tab10(np.linspace(0, 1, B_gu))

    n_panels = 2 if mode == 'both' else 1
    fig, axes = plt.subplots(n_panels, 1, figsize=(12, 4 * n_panels), sharex=True)
    if n_panels == 1:
        axes = [axes]

    def _trajectory(ax, key, title, ylabel):
        # One line per guide sample
        matrix = np.array([r[key] for r in records])   # [n_steps, B_gu]
        for j in range(B_gu):
            ax.plot(steps, matrix[:, j], '-o', markersize=3,
                    color=colors[j], label=f'g{j}', linewidth=1.2)
        # Mean over guide samples
        ax.plot(steps, matrix.mean(axis=1), 'k--', linewidth=2.0,
                label='mean', zorder=10)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7, ncol=min(B_gu + 1, 5), loc='upper right')
        ax.grid(True, alpha=0.3)

    panel = 0
    if mode in ('loss', 'both'):
        _trajectory(axes[panel], 'guide_losses',
                    'Guide MSE loss per sample over training', 'MSE loss')
        panel += 1
    if mode in ('grad_norm', 'both'):
        _trajectory(axes[panel], 'guide_grad_norms',
                    'Guide gradient L2 norm per sample over training', '‖∇‖₂')

    axes[-1].set_xlabel('Global step', fontsize=10)
    fig.suptitle(
        f'Guide sample statistics over {len(records)} recorded steps  |  B_gu={B_gu}',
        fontsize=10, fontweight='bold',
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {out_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args    = build_args()
    data    = _load(args.log)
    records = data['records']

    # Filter to records that actually have guide stats
    records = [r for r in records
               if 'guide_losses' in r and 'guide_grad_norms' in r]
    if not records:
        print('No records with guide_losses / guide_grad_norms found in log.')
        return

    print(f'Loaded {len(records)} records from {args.log}')
    matched = _resolve(records, args.step)

    log_dir  = os.path.dirname(os.path.abspath(args.log))
    out_base = args.out or os.path.join(log_dir, f'guide_{args.mode}.png')

    if args.step == 'all' and len(matched) > 1:
        _plot_trajectory(matched, args.mode, out_base)
    else:
        _plot_single(matched[0], args.mode, out_base)


if __name__ == '__main__':
    main()
