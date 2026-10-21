#!/usr/bin/env python3
"""Visualize the full validation/guiding-dataset loss (or gradient-norm)
distribution, with the selected final guiding samples highlighted.

Consumes val_loss_snapshots.json or val_gradnorm_snapshots.json, produced by
train_greats_lossselect_savematrix.py — at every --save_s_every step, a value
(loss, or raw gradient norm) for *every* sample in the guiding/validation
dataset, plus which of those samples were selected as the final guiding batch
that step. Both logs share the same shape (a list of snapshots, each holding
one value per dataset index plus selected_indices); pass --value_key to pick
which field to read (default: val_losses).

Answers: where do the loss-selected samples sit within the overall
distribution — are they truly the global hardest, or just the hardest within
whatever pool/subset was available that step?

Modes
-----
  sorted   All dataset samples sorted by value (descending), plotted as a
           line; selected samples marked as points on top. Shows both the
           overall curve shape and exactly where in the ranking the selected
           batch falls.

  hist     Histogram of all validation values, with the selected samples'
           values drawn as a rug of vertical lines at the bottom. Shows the
           overall distribution shape (long-tailed? bimodal?) and whether
           selected samples sit in the tail.

  evolution    How summary statistics (max / mean / selected-mean) of the
               full validation distribution change across all logged steps.

  trajectory   Pick ~--n_samples dataset samples — half the highest-value,
               half the lowest-value, ranked at --rank_step — then plot each
               one's individual value across every logged step. Answers: do
               the initially-hardest samples stay hard, or does the model
               catch up on them (and do easy samples stay easy, or drift)?

  examples     Pick --n_examples highest-value and --n_examples lowest-value
               samples at --step, and plot their *actual* input/forecast
               sequences (not just the number) side by side, so you can look
               at what a "hard" vs "easy" sample actually looks like. Rebuilds
               the guiding dataset from the log's saved config, and — if the
               training script saved a step-aligned checkpoint
               (<checkpoints>/step_ckpts/step_<N>.pth) — also loads the
               model's exact weights at that step and overlays its actual
               prediction on each example.

Usage
-----
  python visualize_val_loss.py --log val_loss_snapshots.json --step last --mode sorted
  python visualize_val_loss.py --log val_loss_snapshots.json --step last --mode hist
  python visualize_val_loss.py --log val_loss_snapshots.json --mode evolution
  python visualize_val_loss.py --log val_loss_snapshots.json --mode trajectory --n_samples 50
  python visualize_val_loss.py --log val_loss_snapshots.json --step last --mode examples --n_examples 5
  python visualize_val_loss.py --log val_loss_snapshots.json --step all --mode sorted --out_dir ./val_loss_plots

  # same modes work on the gradient-norm log:
  python visualize_val_loss.py --log val_gradnorm_snapshots.json --value_key val_gradnorms --mode sorted
"""

import sys
import os
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser()
    p.add_argument('--log',     type=str, required=True,
                   help='Path to val_loss_snapshots.json or val_gradnorm_snapshots.json')
    p.add_argument('--value_key', type=str, default='val_losses',
                   help='Which per-sample field to read from each snapshot '
                        '(default: val_losses; use val_gradnorms for the gradnorm log)')
    p.add_argument('--step',    type=str, default='last',
                   help='Which snapshot to inspect (not used by --mode evolution/trajectory). '
                        'Integer (global_step), "first", "last", or "all".')
    p.add_argument('--mode',    type=str, default='sorted',
                   choices=['sorted', 'hist', 'evolution', 'trajectory', 'examples'])
    p.add_argument('--bins',    type=int, default=60,
                   help='Number of histogram bins (--mode hist)')
    p.add_argument('--n_samples', type=int, default=50,
                   help='Total number of samples to track (--mode trajectory); split evenly '
                        'between highest-value and lowest-value')
    p.add_argument('--rank_step', type=str, default='first',
                   help='Which snapshot to rank samples by, to pick the high/low-value set '
                        '(--mode trajectory). "first", "last", or an integer global_step.')
    p.add_argument('--n_examples', type=int, default=5,
                   help='Number of highest-value and lowest-value example sequences to plot '
                        '(--mode examples)')
    p.add_argument('--out',     type=str, default=None,
                   help='Output PNG path (single snapshot). '
                        'Default: <log_dir>/<value_key>_<mode>_step<N>.png')
    p.add_argument('--out_dir', type=str, default=None,
                   help='Output directory when --step all')
    return p.parse_args()


def _load(path):
    with open(path) as f:
        return json.load(f)


def _resolve_step(snapshots, spec):
    if spec == 'all':
        return snapshots
    if spec == 'first':
        return [snapshots[0]]
    if spec == 'last':
        return [snapshots[-1]]
    target = int(spec)
    matched = [s for s in snapshots if s['global_step'] == target]
    if not matched:
        avail = [s['global_step'] for s in snapshots]
        raise ValueError(f'Step {target} not in log. Available: {avail}')
    return matched


def _default_out(log_path, value_key, mode, step):
    log_dir = os.path.dirname(os.path.abspath(log_path))
    return os.path.join(log_dir, f'{value_key}_{mode}_step{step:06d}.png')


def _value_label(value_key: str) -> str:
    return 'gradient norm' if 'grad' in value_key.lower() else 'loss'


# ---------------------------------------------------------------------------
# Plot: sorted value curve with selected samples marked
# ---------------------------------------------------------------------------

def _plot_sorted(snap, value_key, out_path):
    values   = np.array(snap[value_key])
    selected = set(snap['selected_indices'])
    N        = len(values)
    label    = _value_label(value_key)

    order = np.argsort(values)[::-1]          # descending
    rank_of = np.empty(N, dtype=int)
    rank_of[order] = np.arange(N)              # dataset index -> rank

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(np.arange(N), values[order], color='steelblue', lw=1,
             label=f'all validation samples (N={N:,})')

    if selected:
        sel_ranks  = [rank_of[i] for i in selected if 0 <= i < N]
        sel_values = [values[i] for i in selected if 0 <= i < N]
        ax.scatter(sel_ranks, sel_values, color='crimson', s=18, zorder=5,
                    label=f'selected final guiding samples ({len(selected)})')

    ax.set_xlabel('rank (sorted by value, descending)', fontsize=10)
    ax.set_ylabel(f'per-sample {label}', fontsize=10)
    ax.set_title(
        f'Validation {label} distribution  |  step={snap["global_step"]}  epoch={snap["epoch"]}',
        fontsize=10,
    )
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_path}')


# ---------------------------------------------------------------------------
# Plot: histogram with selected samples as a rug
# ---------------------------------------------------------------------------

def _plot_hist(snap, value_key, bins, out_path):
    values   = np.array(snap[value_key])
    label    = _value_label(value_key)
    selected = [i for i in snap['selected_indices'] if 0 <= i < len(values)]
    sel_values = values[selected] if selected else np.array([])

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(values, bins=bins, color='steelblue', edgecolor='white', alpha=0.85,
             label=f'all validation samples (N={len(values):,})')

    if len(sel_values):
        ymax = ax.get_ylim()[1]
        ax.vlines(sel_values, ymin=0, ymax=ymax * 0.08, color='crimson', lw=1.2,
                   label=f'selected final guiding samples ({len(sel_values)})')

    ax.set_xlabel(f'per-sample {label}', fontsize=10)
    ax.set_ylabel('count', fontsize=10)
    ax.set_title(
        f'Validation {label} histogram  |  step={snap["global_step"]}  epoch={snap["epoch"]}',
        fontsize=10,
    )
    ax.legend(fontsize=8)
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_path}')


# ---------------------------------------------------------------------------
# Plot: evolution of distribution summary stats over training
# ---------------------------------------------------------------------------

def _plot_evolution(snapshots, value_key, out_path):
    label       = _value_label(value_key)
    steps       = [s['global_step'] for s in snapshots]
    all_max     = [max(s[value_key]) for s in snapshots]
    all_mean    = [float(np.mean(s[value_key])) for s in snapshots]
    sel_mean    = [
        float(np.mean([s[value_key][i] for i in s['selected_indices']]))
        if s['selected_indices'] else float('nan')
        for s in snapshots
    ]

    fig, ax = plt.subplots(figsize=(max(8, len(steps) * 0.15), 4.5))
    ax.plot(steps, all_max,  color='darkorange', lw=1.2, label=f'max {label} (whole dataset)')
    ax.plot(steps, all_mean, color='steelblue',  lw=1.2, label=f'mean {label} (whole dataset)')
    ax.plot(steps, sel_mean, color='crimson',    lw=1.2, ls='--',
             label=f'mean {label} (selected final guiding samples)')
    ax.set_xlabel('global_step', fontsize=10)
    ax.set_ylabel(label, fontsize=10)
    ax.set_title(f'Validation {label} distribution over training', fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_path}')


# ---------------------------------------------------------------------------
# Plot: per-sample value trajectories for a fixed high/low cohort
# ---------------------------------------------------------------------------

def _plot_trajectory(snapshots, value_key, n_samples, rank_step, out_path):
    label = _value_label(value_key)
    if len(snapshots) < 2:
        print('  Warning: fewer than 2 snapshots logged — trajectories will be a single point.')

    ref = _resolve_step(snapshots, rank_step)[0]
    ref_values = np.array(ref[value_key])
    N = len(ref_values)

    n_low  = min(n_samples // 2, N)
    n_high = min(n_samples - n_low, N - n_low)
    order  = np.argsort(ref_values)                 # ascending
    low_idx  = order[:n_low].tolist()
    high_idx = order[::-1][:n_high].tolist()

    steps = [s['global_step'] for s in snapshots]

    def _traj(idx):
        return [s[value_key][idx] for s in snapshots]

    fig, ax = plt.subplots(figsize=(max(8, len(steps) * 0.2), 5.5))

    for i, idx in enumerate(high_idx):
        ax.plot(steps, _traj(idx), color='crimson', alpha=0.3, lw=0.8,
                 label=f'high-{label} samples (n={n_high})' if i == 0 else None)
    for i, idx in enumerate(low_idx):
        ax.plot(steps, _traj(idx), color='steelblue', alpha=0.3, lw=0.8,
                 label=f'low-{label} samples (n={n_low})' if i == 0 else None)

    if high_idx:
        high_mean = np.mean([_traj(idx) for idx in high_idx], axis=0)
        ax.plot(steps, high_mean, color='darkred', lw=2.2, label=f'high-{label} group mean')
    if low_idx:
        low_mean = np.mean([_traj(idx) for idx in low_idx], axis=0)
        ax.plot(steps, low_mean, color='navy', lw=2.2, label=f'low-{label} group mean')

    ax.axvline(ref['global_step'], color='black', lw=1, ls=':', alpha=0.6,
               label=f'ranked at step {ref["global_step"]}')
    ax.set_xlabel('global_step', fontsize=10)
    ax.set_ylabel(f'per-sample {label}', fontsize=10)
    ax.set_title(
        f'{label.capitalize()} trajectories — {n_high} high + {n_low} low samples '
        f'(ranked at step {ref["global_step"]}, N={N:,} total)',
        fontsize=10,
    )
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_path}')
    print(f'  high-{label} dataset indices: {high_idx}')
    print(f'  low-{label} dataset indices:  {low_idx}')


# ---------------------------------------------------------------------------
# Plot: actual example sequences for high/low-value samples
# ---------------------------------------------------------------------------

def _rebuild_guide_dataset(config: dict):
    """Reconstruct the guiding/validation dataset from a snapshot log's saved
    config, so we can pull out the actual (input, target) sequences for
    specific dataset indices — the logs only store per-sample numbers, not
    the raw sample data.
    """
    sys.path.insert(0, MODEL_DIR)
    sys.path.insert(0, DEMOS_DIR)
    from train_greats_lossselect_savematrix import _data_provider

    guide_args = argparse.Namespace(**config)
    guide_args.data = config['greats_data']
    ds, _ = _data_provider(guide_args, 'val', data_attr='data')
    return ds


def _load_step_model(config: dict, ds, log_path: str, global_step: int):
    """Load the step-aligned checkpoint saved by train_greats_lossselect_savematrix.py
    (or the cosine variant) — <checkpoints>/step_ckpts/step_<global_step>.pth — so
    predictions reflect the model's exact weights at this snapshot, not the nearest
    epoch boundary. Returns None (with a warning) if no such checkpoint exists
    (older logs, or the run used --no_step_ckpts).
    """
    sys.path.insert(0, MODEL_DIR)
    sys.path.insert(0, DEMOS_DIR)
    from train_greats_lossselect_savematrix import build_model

    ckpt_dir  = os.path.dirname(os.path.abspath(log_path))
    ckpt_path = os.path.join(ckpt_dir, 'step_ckpts', f'step_{global_step}.pth')
    if not os.path.exists(ckpt_path):
        print(f'  Warning: no step checkpoint at {ckpt_path} — skipping prediction overlay '
              f'(older log, or the run used --no_step_ckpts).')
        return None

    print(f'  Loading step checkpoint ← {ckpt_path}')
    model_args = argparse.Namespace(**config)
    model = build_model(model_args, ds.enc_in)
    model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
    model.eval()
    return model


@torch.no_grad()
def _predict_examples(model, ds, indices, pred_len):
    """Forecast (last pred_len steps) for a list of dataset indices, as a
    {idx: np.ndarray[pred_len]} map. Assumes single-channel (univariate) plotting."""
    bx = torch.stack([ds[i][0] for i in indices]).float()
    out = model(bx)[:, -pred_len:, :]
    return {idx: out[j, :, 0].numpy() for j, idx in enumerate(indices)}


def _plot_examples(snap, config, value_key, n_examples, log_path, out_path):
    values = np.array(snap[value_key])
    label  = _value_label(value_key)
    N      = len(values)
    n_examples = min(n_examples, N)

    order    = np.argsort(values)
    low_idx  = order[:n_examples].tolist()
    high_idx = order[::-1][:n_examples].tolist()

    print(f'  Rebuilding guiding dataset from log config ...')
    ds = _rebuild_guide_dataset(config)
    pred_len = config['pred_len']

    model = _load_step_model(config, ds, log_path, snap['global_step'])
    preds = _predict_examples(model, ds, high_idx + low_idx, pred_len) if model is not None else {}

    fig, axes = plt.subplots(2, n_examples, figsize=(3.0 * n_examples, 6), squeeze=False)

    def _draw(ax, idx, color):
        seq_x, seq_y, _, _ = ds[idx]
        ctx      = seq_x.numpy()[:, 0]
        tgt_full = seq_y.numpy()[:, 0]
        forecast = tgt_full[-pred_len:]
        xs_ctx = np.arange(len(ctx))
        xs_fc  = np.arange(len(ctx), len(ctx) + len(forecast))
        ax.plot(xs_ctx, ctx, color='gray', lw=1)
        ax.plot(xs_fc, forecast, color=color, lw=1.4, label='ground truth')
        if idx in preds:
            ax.plot(xs_fc, preds[idx], color='black', lw=1.2, ls='--', label='prediction')
        ax.axvline(len(ctx), color='black', lw=0.6, ls=':')
        ax.tick_params(labelsize=6)

    for col, idx in enumerate(high_idx):
        _draw(axes[0, col], idx, 'crimson')
        axes[0, col].set_title(f'idx={idx}\n{label}={values[idx]:.3f}', fontsize=7)
    for col, idx in enumerate(low_idx):
        _draw(axes[1, col], idx, 'steelblue')
        axes[1, col].set_title(f'idx={idx}\n{label}={values[idx]:.3f}', fontsize=7)

    axes[0, 0].set_ylabel(f'HIGH {label}', fontsize=10, fontweight='bold')
    axes[1, 0].set_ylabel(f'LOW {label}', fontsize=10, fontweight='bold')

    handles, labels_ = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels_, loc='lower center', bbox_to_anchor=(0.5, -0.03),
                   fontsize=8, ncol=2)

    pred_note = 'colored solid = ground truth, black dashed = prediction' if preds \
        else 'colored = forecast horizon (no step checkpoint found — no prediction overlay)'
    fig.suptitle(
        f'Example samples by {label}  |  step={snap["global_step"]}  epoch={snap["epoch"]}  '
        f'(gray = input context, {pred_note})',
        fontsize=10,
    )
    plt.tight_layout(rect=(0, 0.03, 1, 1))
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_path}')
    print(f'  high-{label} indices: {high_idx}')
    print(f'  low-{label} indices:  {low_idx}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args      = build_args()
    data      = _load(args.log)
    snapshots = data['snapshots']
    print(f'Loaded {len(snapshots)} snapshots from {args.log}  '
          f'(dataset_len={data.get("dataset_len")}, value_key={args.value_key})')

    if args.mode == 'evolution':
        out = args.out or os.path.join(
            os.path.dirname(os.path.abspath(args.log)), f'{args.value_key}_evolution.png')
        _plot_evolution(snapshots, args.value_key, out)
        return

    if args.mode == 'trajectory':
        out = args.out or os.path.join(
            os.path.dirname(os.path.abspath(args.log)), f'{args.value_key}_trajectory.png')
        _plot_trajectory(snapshots, args.value_key, args.n_samples, args.rank_step, out)
        return

    matched = _resolve_step(snapshots, args.step)

    if args.mode == 'examples':
        if args.step == 'all':
            raise ValueError('--mode examples does not support --step all (pick one snapshot)')
        snap = matched[0]
        out = args.out or _default_out(args.log, args.value_key, args.mode, snap['global_step'])
        _plot_examples(snap, data['config'], args.value_key, args.n_examples, args.log, out)
        return

    if args.step == 'all':
        out_dir = args.out_dir or os.path.join(
            os.path.dirname(os.path.abspath(args.log)), f'{args.value_key}_{args.mode}_all'
        )
        os.makedirs(out_dir, exist_ok=True)
        for snap in matched:
            out = os.path.join(out_dir, f'step_{snap["global_step"]:06d}.png')
            _dispatch(args.mode, snap, args.value_key, args.bins, out)
    else:
        snap = matched[0]
        out = args.out or _default_out(args.log, args.value_key, args.mode, snap['global_step'])
        _dispatch(args.mode, snap, args.value_key, args.bins, out)


def _dispatch(mode, snap, value_key, bins, out_path):
    if mode == 'sorted':
        _plot_sorted(snap, value_key, out_path)
    elif mode == 'hist':
        _plot_hist(snap, value_key, bins, out_path)


if __name__ == '__main__':
    main()
