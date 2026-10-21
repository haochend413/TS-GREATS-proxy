#!/usr/bin/env python3
"""Visualize overlap between selected final-guiding samples across steps.

Consumes guide_indices.json, produced by train_greats_lossselect_savematrix.py
— a per-step list of the underlying dataset indices of the loss-selected final
guiding batch. Answers: how much do consecutive (or nearby) steps reuse the
same guiding samples?

Modes
-----
  adjacent    Line plot of Jaccard overlap between step i and step i-1, over
              the whole run. High + flat = the guiding batch barely changes;
              drops = the hardest samples shifted.

  recurrence  Bar chart of how many times each dataset index was ever
              selected, sorted descending. Reveals whether a small handful of
              samples dominate ("perpetually hard") or selection is spread
              out evenly across the guiding dataset.

  heatmap     Pairwise Jaccard overlap matrix over a window of consecutive
              logged steps (--window steps, default 30, starting at --start).
              Shows block structure: is there one guiding batch reused for a
              long stretch, or does it drift continuously?

Usage
-----
  python visualize_guide_overlap.py --log guide_indices.json --mode adjacent
  python visualize_guide_overlap.py --log guide_indices.json --mode recurrence
  python visualize_guide_overlap.py --log guide_indices.json --mode heatmap --window 40 --start 0
"""

import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser()
    p.add_argument('--log',    type=str, required=True,
                   help='Path to guide_indices.json')
    p.add_argument('--mode',   type=str, default='adjacent',
                   choices=['adjacent', 'recurrence', 'heatmap'])
    p.add_argument('--window', type=int, default=30,
                   help='Number of consecutive logged steps to compare (--mode heatmap)')
    p.add_argument('--start',  type=int, default=0,
                   help='Index (into the logged steps list, not global_step) to start the '
                        'window at (--mode heatmap)')
    p.add_argument('--top_k',  type=int, default=30,
                   help='Number of most-recurring samples to show (--mode recurrence)')
    p.add_argument('--out',    type=str, default=None,
                   help='Output PNG path. Default: <log_dir>/guide_overlap_<mode>.png')
    return p.parse_args()


def _load(path):
    with open(path) as f:
        return json.load(f)


def _default_out(log_path, mode):
    log_dir = os.path.dirname(os.path.abspath(log_path))
    return os.path.join(log_dir, f'guide_overlap_{mode}.png')


def _jaccard(a: set, b: set) -> float:
    union = len(a | b)
    return len(a & b) / union if union else 1.0


# ---------------------------------------------------------------------------
# Plot: adjacent-step overlap over the whole run
# ---------------------------------------------------------------------------

def _plot_adjacent(steps, out_path):
    global_steps = [s['global_step'] for s in steps]
    sets = [set(s['guide_indices']) for s in steps]

    jaccard = [_jaccard(sets[i - 1], sets[i]) for i in range(1, len(sets))]
    raw_frac = [
        len(sets[i - 1] & sets[i]) / max(1, len(sets[i]))
        for i in range(1, len(sets))
    ]
    xs = global_steps[1:]

    fig, ax = plt.subplots(figsize=(max(8, len(xs) * 0.05), 4.5))
    ax.plot(xs, jaccard, color='steelblue', lw=1.2, marker='o', markersize=2,
             label='Jaccard( step i, step i-1 )')
    ax.plot(xs, raw_frac, color='crimson', lw=1.0, alpha=0.6, ls='--',
             label='|intersection| / |final_guiding_size|')
    ax.set_xlabel('global_step', fontsize=10)
    ax.set_ylabel('overlap', fontsize=10)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(
        f'Guiding-batch overlap between consecutive logged steps  '
        f'(mean Jaccard={np.mean(jaccard):.3f})',
        fontsize=10,
    )
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_path}')
    print(f'  mean Jaccard = {np.mean(jaccard):.4f}   '
          f'min = {np.min(jaccard):.4f}   max = {np.max(jaccard):.4f}')


# ---------------------------------------------------------------------------
# Plot: recurrence of each dataset index across the whole run
# ---------------------------------------------------------------------------

def _plot_recurrence(steps, top_k, out_path):
    counts = {}
    for s in steps:
        for idx in s['guide_indices']:
            counts[idx] = counts.get(idx, 0) + 1

    items = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    n_show = min(top_k, len(items))
    top_items = items[:n_show]

    fig, ax = plt.subplots(figsize=(max(6, n_show * 0.3 + 2), 4.5))
    ax.bar([str(idx) for idx, _ in top_items], [c for _, c in top_items],
           color='steelblue', edgecolor='none')
    ax.set_xlabel('dataset index (guiding sample)', fontsize=10)
    ax.set_ylabel('# times selected as final guiding sample', fontsize=10)
    ax.tick_params(axis='x', rotation=90, labelsize=7)
    n_total_steps = len(steps)
    n_unique = len(counts)
    ax.set_title(
        f'Guiding sample recurrence — top {n_show} of {n_unique} unique samples ever selected  '
        f'(over {n_total_steps} logged steps)',
        fontsize=9,
    )
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_path}')
    print(f'  {n_unique} unique dataset indices ever selected across {n_total_steps} steps')
    print(f'  most-selected: {top_items[:10]}')


# ---------------------------------------------------------------------------
# Plot: pairwise overlap heatmap over a window of steps
# ---------------------------------------------------------------------------

def _plot_heatmap(steps, start, window, out_path):
    end = min(start + window, len(steps))
    window_steps = steps[start:end]
    sets = [set(s['guide_indices']) for s in window_steps]
    labels = [s['global_step'] for s in window_steps]
    n = len(sets)

    M = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            M[i, j] = _jaccard(sets[i], sets[j])

    fig, ax = plt.subplots(figsize=(max(5, n * 0.3 + 1.5), max(5, n * 0.3 + 1.5)))
    im = ax.imshow(M, aspect='auto', cmap='viridis', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label='Jaccard overlap')
    step_n = max(1, n // 20)
    ax.set_xticks(range(0, n, step_n))
    ax.set_xticklabels(labels[::step_n], rotation=90, fontsize=7)
    ax.set_yticks(range(0, n, step_n))
    ax.set_yticklabels(labels[::step_n], fontsize=7)
    ax.set_xlabel('global_step', fontsize=10)
    ax.set_ylabel('global_step', fontsize=10)
    ax.set_title(
        f'Pairwise guiding-batch overlap, logged steps [{start}:{end}) '
        f'(global_step {labels[0]}–{labels[-1]})',
        fontsize=9,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args  = build_args()
    data  = _load(args.log)
    steps = data['steps']
    print(f'Loaded {len(steps)} logged steps from {args.log}  '
          f'(final_guiding_size={data.get("final_guiding_size")})')

    if len(steps) < 2:
        raise ValueError('Need at least 2 logged steps to compute overlap.')

    out = args.out or _default_out(args.log, args.mode)

    if args.mode == 'adjacent':
        _plot_adjacent(steps, out)
    elif args.mode == 'recurrence':
        _plot_recurrence(steps, args.top_k, out)
    elif args.mode == 'heatmap':
        _plot_heatmap(steps, args.start, args.window, out)


if __name__ == '__main__':
    main()
