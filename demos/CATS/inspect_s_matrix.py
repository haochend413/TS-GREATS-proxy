#!/usr/bin/env python3
"""Inspect the S-matrix log produced by train_greats_savematrix.py.

S[i, j] = GREATS score between training sample i and guide sample j.

Modes
-----
  heatmap   Full [B_tr x B_gu] matrix as a colour heatmap. Shows the overall
            structure of alignment between all train/guide pairs.

  row       One row i of S: scores of training sample i against every guide
            sample. High value → this training sample aligns with that guide.
            Red bars are the selected training samples.

  col       One column j of S: scores of every training sample against guide
            sample j. High value → that training sample aligns well with
            guide j and is more likely to be selected.

  rowdist   Distribution of all row means (the final selection score) across
            the batch. Shows how spread out or concentrated the scores are.

Usage
-----
  # heatmap at step 100
  python inspect_s_matrix.py --log s_matrix.json --step 100 --mode heatmap

  # row 5 at the first recorded step
  python inspect_s_matrix.py --log s_matrix.json --step first --mode row --idx 5

  # column 2 at the last recorded step
  python inspect_s_matrix.py --log s_matrix.json --step last --mode col --idx 2

  # all steps, one heatmap PNG each, dumped to a directory
  python inspect_s_matrix.py --log s_matrix.json --step all --mode heatmap --out_dir ./s_plots
"""

import sys
import os
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser()
    p.add_argument('--log',     type=str, required=True,
                   help='Path to s_matrix.json')
    p.add_argument('--step',   type=str, default='first',
                   help='Which recorded step to inspect. '
                        'Integer (global_step), "first", "last", or "all".')
    p.add_argument('--mode',   type=str, default='heatmap',
                   choices=['heatmap', 'row', 'col', 'rowdist'],
                   help='Visualization mode (default: heatmap)')
    p.add_argument('--idx',    type=int, default=0,
                   help='Row index (for --mode row) or column index (for --mode col)')
    p.add_argument('--out',    type=str, default=None,
                   help='Output PNG path (single step). '
                        'Default: <log_dir>/s_<mode>_step<N>.png')
    p.add_argument('--out_dir', type=str, default=None,
                   help='Output directory when --step all')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load(path):
    with open(path) as f:
        return json.load(f)


def _resolve_step(records, spec):
    if spec == 'all':
        return records
    if spec == 'first':
        return [records[0]]
    if spec == 'last':
        return [records[-1]]
    target = int(spec)
    matched = [r for r in records if r['global_step'] == target]
    if not matched:
        avail = [r['global_step'] for r in records]
        raise ValueError(f'Step {target} not in log. Available: {avail}')
    return matched


def _default_out(log_path, mode, step):
    log_dir = os.path.dirname(os.path.abspath(log_path))
    return os.path.join(log_dir, f's_{mode}_step{step:06d}.png')


# ---------------------------------------------------------------------------
# Plot functions
# ---------------------------------------------------------------------------

def _plot_heatmap(rec, out_path):
    S = np.array(rec['S'])          # [B_tr, B_gu]
    selected = set(rec['selected'])

    fig, ax = plt.subplots(figsize=(max(4, S.shape[1] * 0.7 + 1.5),
                                    max(4, S.shape[0] * 0.25 + 2)))
    im = ax.imshow(S, aspect='auto', cmap='RdBu_r',
                   vmin=-abs(S).max(), vmax=abs(S).max())
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label='score')

    ax.set_xlabel('Guide sample index (j)', fontsize=10)
    ax.set_ylabel('Train sample index (i)', fontsize=10)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # Highlight selected rows
    for i in selected:
        ax.axhline(i, color='lime', lw=0.8, alpha=0.7)

    ax.set_title(
        f'S matrix  |  step={rec["global_step"]}  epoch={rec["epoch"]}  '
        f'B_tr={rec["B_tr"]}  B_gu={rec["B_gu"]}\n'
        f'green lines = selected train samples ({len(selected)} of {rec["B_tr"]})',
        fontsize=9,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_path}')


def _plot_row(rec, row_idx, out_path):
    S       = np.array(rec['S'])         # [B_tr, B_gu]
    B_tr, B_gu = S.shape
    selected = set(rec['selected'])

    if row_idx >= B_tr:
        raise ValueError(f'--idx {row_idx} out of range (B_tr={B_tr})')

    row = S[row_idx]                     # [B_gu]
    xs  = np.arange(B_gu)

    fig, ax = plt.subplots(figsize=(max(5, B_gu * 0.7 + 1.5), 4))
    colors = ['steelblue'] * B_gu
    bars = ax.bar(xs, row, color=colors, edgecolor='black', linewidth=0.5)

    # Annotate value on each bar
    for b, v in zip(bars, row):
        ax.text(b.get_x() + b.get_width() / 2, v,
                f'{v:.3f}', ha='center',
                va='bottom' if v >= 0 else 'top', fontsize=8)

    ax.axhline(0, color='black', lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([f'g{j}' for j in xs])
    ax.set_xlabel('Guide sample j', fontsize=10)
    ax.set_ylabel('Score S[i, j]', fontsize=10)

    is_selected = row_idx in selected
    sel_str = '✓ SELECTED' if is_selected else '✗ not selected'
    ax.set_title(
        f'Row {row_idx} of S  |  step={rec["global_step"]}  epoch={rec["epoch"]}  '
        f'[{sel_str}]\n'
        f'row mean = {row.mean():.4f}  (threshold rank ≤ {len(selected)}/{B_tr})',
        fontsize=9,
    )
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_path}')


def _plot_col(rec, col_idx, out_path):
    S       = np.array(rec['S'])         # [B_tr, B_gu]
    B_tr, B_gu = S.shape
    selected = set(rec['selected'])

    if col_idx >= B_gu:
        raise ValueError(f'--idx {col_idx} out of range (B_gu={B_gu})')

    col = S[:, col_idx]                  # [B_tr]
    xs  = np.arange(B_tr)
    colors = ['crimson' if i in selected else 'steelblue' for i in xs]

    fig, ax = plt.subplots(figsize=(max(6, B_tr * 0.25 + 2), 4))
    bars = ax.bar(xs, col, color=colors, edgecolor='none', width=0.8)

    ax.axhline(0, color='black', lw=0.8)
    ax.set_xlabel('Train sample index (i)', fontsize=10)
    ax.set_ylabel(f'Score S[i, {col_idx}]', fontsize=10)

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color='crimson',   label='selected'),
        Patch(color='steelblue', label='not selected'),
    ], fontsize=8, loc='upper right')

    ax.set_title(
        f'Column {col_idx} of S  |  step={rec["global_step"]}  epoch={rec["epoch"]}  '
        f'B_tr={B_tr}  B_gu={B_gu}\n'
        f'col mean={col.mean():.4f}  col max={col.max():.4f}  col min={col.min():.4f}',
        fontsize=9,
    )
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_path}')


def _plot_rowdist(rec, out_path):
    row_scores = np.array(rec['row_scores'])   # [B_tr]
    selected   = set(rec['selected'])
    B_tr       = rec['B_tr']
    xs         = np.arange(B_tr)

    colors = ['crimson' if i in selected else 'steelblue' for i in xs]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Bar chart: row mean scores sorted by value
    order = np.argsort(row_scores)[::-1]
    ax = axes[0]
    ax.bar(np.arange(B_tr), row_scores[order],
           color=[colors[i] for i in order], edgecolor='none', width=0.8)
    ax.axhline(0, color='black', lw=0.8)
    ax.set_xlabel('Train sample rank (by score)', fontsize=9)
    ax.set_ylabel('Row mean score', fontsize=9)
    ax.set_title('Row scores sorted (red = selected)', fontsize=9)
    ax.grid(True, axis='y', alpha=0.3)

    # Histogram
    ax2 = axes[1]
    ax2.hist(row_scores, bins=max(8, B_tr // 4), color='steelblue',
             edgecolor='white', alpha=0.8)
    threshold = np.sort(row_scores)[::-1][len(selected) - 1]
    ax2.axvline(threshold, color='crimson', lw=1.5, ls='--',
                label=f'selection threshold ({threshold:.4f})')
    ax2.set_xlabel('Row mean score', fontsize=9)
    ax2.set_ylabel('Count', fontsize=9)
    ax2.set_title('Score distribution', fontsize=9)
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        f'Row score distribution  |  step={rec["global_step"]}  epoch={rec["epoch"]}  '
        f'{len(selected)}/{B_tr} selected',
        fontsize=10, fontweight='bold',
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args    = build_args()
    data    = _load(args.log)
    records = data['records']
    print(f'Loaded {len(records)} records from {args.log}')

    matched = _resolve_step(records, args.step)

    if args.step == 'all':
        out_dir = args.out_dir or os.path.join(
            os.path.dirname(os.path.abspath(args.log)), f's_{args.mode}_all'
        )
        os.makedirs(out_dir, exist_ok=True)
        for rec in matched:
            out = os.path.join(out_dir, f'step_{rec["global_step"]:06d}.png')
            _dispatch(args.mode, rec, args.idx, out)
    else:
        rec = matched[0]
        out = args.out or _default_out(args.log, args.mode, rec['global_step'])
        _dispatch(args.mode, rec, args.idx, out)


def _dispatch(mode, rec, idx, out_path):
    if mode == 'heatmap':
        _plot_heatmap(rec, out_path)
    elif mode == 'row':
        _plot_row(rec, idx, out_path)
    elif mode == 'col':
        _plot_col(rec, idx, out_path)
    elif mode == 'rowdist':
        _plot_rowdist(rec, out_path)


if __name__ == '__main__':
    main()
