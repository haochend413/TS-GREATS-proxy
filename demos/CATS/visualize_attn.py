#!/usr/bin/env python3
"""Visualize CATS cross-attention: how future-patch queries weight history patches.

For a single sample, shows a (pred_patches × hist_patches) heatmap per decoder
layer, plus a head-averaged summary — revealing which history patches each future
query considers important.

Usage:
    python visualize_attn.py \
        --checkpoints ./checkpoints_mixed_data \
        --ckpt best_e3 \
        --data ETTh1 --dataset_path ../local_data \
        --univariate --features M \
        --seq_len 96 --label_len 48 --pred_len 96 \
        --sample_idx 0 --split val \
        --out attn.png
"""

import sys
import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)
sys.path.insert(0, MODEL_DIR)

from train import build_args, build_model, _data_provider


# ── Attention extraction ───────────────────────────────────────────────────────

def _extract_attn(model):
    """Return per-layer attention weight tensors.

    Shape per layer: [bs*n_vars, pred_patch_num, n_heads, seq_patch_num]
    Requires the model to have been built with store_attn=True and a forward
    pass to have already been executed.
    """
    layers = model.model.backbone.decoder.layers
    out = []
    for i, layer in enumerate(layers):
        if not hasattr(layer, 'attn'):
            raise RuntimeError(
                f"Layer {i} has no stored attention. "
                "Make sure store_attn=True and a forward pass was run."
            )
        out.append(layer.attn.detach().cpu())
    return out  # list[n_layers] of Tensor[bs*C, pred_P, n_heads, seq_P]


# ── Patch geometry ─────────────────────────────────────────────────────────────

def _patch_geometry(seq_len, pred_len, patch_len, stride, padding_patch):
    seq_patch_num  = int((seq_len - patch_len) / stride + 1)
    if padding_patch == 'end':
        seq_patch_num += 1
    pred_patch_num = (pred_len + patch_len - 1) // patch_len

    # Start positions of each history patch in input-timestep coordinates
    hist_starts = [i * stride for i in range(seq_patch_num)]

    hist_labels = [
        f"H{i+1}\n[{s}–{min(s + patch_len, seq_len)}]"
        for i, s in enumerate(hist_starts)
    ]
    fut_labels = [
        f"F{i+1}\n[+{i*patch_len}–+{(i+1)*patch_len}]"
        for i in range(pred_patch_num)
    ]
    return seq_patch_num, pred_patch_num, hist_starts, hist_labels, fut_labels


# ── Single heatmap ─────────────────────────────────────────────────────────────

def _draw_heatmap(ax, mat, title, hist_labels, fut_labels):
    """mat: [pred_patch_num, seq_patch_num]"""
    vmax = max(mat.max(), 1e-6)
    im = ax.imshow(mat, aspect='auto', cmap='Blues', vmin=0, vmax=vmax)

    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(hist_labels, fontsize=7)
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(fut_labels, fontsize=7)
    ax.set_xlabel('History patch  →  time', fontsize=8)
    ax.set_ylabel('Future patch', fontsize=8)
    ax.set_title(title, fontsize=9, pad=4)

    # Annotate each cell with the weight
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            color = 'white' if mat[r, c] > 0.6 * vmax else 'black'
            ax.text(c, r, f'{mat[r, c]:.3f}',
                    ha='center', va='center', fontsize=7.5, color=color)

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


# ── Main plot ──────────────────────────────────────────────────────────────────

def plot_attn(args, model, sample_x, sample_y, channel, out_path):
    """
    sample_x: [1, seq_len, C]
    sample_y: [1, label_len+pred_len, C]
    """
    device = next(model.parameters()).device
    model.eval()

    with torch.no_grad():
        x_in = sample_x.float().to(device)
        pred = model(x_in)[:, :args.pred_len, :]   # [1, pred_len, C]

    # ── Extract attention ──────────────────────────────────────────────────
    attns = _extract_attn(model)   # list of [bs*C, pred_P, n_heads, seq_P]
    n_layers = len(attns)
    C = attns[0].shape[0]          # bs*n_vars (bs=1, so = n_vars = enc_in)

    if channel >= C:
        raise ValueError(f"--channel {channel} out of range; model has {C} var(s).")

    # Average over heads for each layer: [pred_P, seq_P]
    attn_per_layer = [
        a[channel].mean(dim=1).numpy()   # [pred_P, n_heads, seq_P] → avg heads
        for a in attns
    ]
    attn_avg = np.mean(np.stack(attn_per_layer), axis=0)

    # ── Patch geometry ─────────────────────────────────────────────────────
    seq_P, pred_P, hist_starts, hist_labels, fut_labels = _patch_geometry(
        args.seq_len, args.pred_len, args.patch_len, args.stride, args.padding_patch
    )

    # ── Time series arrays ─────────────────────────────────────────────────
    ch_ts = min(channel, sample_x.shape[2] - 1)
    x_np  = sample_x[0, :, ch_ts].cpu().numpy()                   # [seq_len]
    y_np  = sample_y[0, -args.pred_len:, ch_ts].cpu().numpy()     # [pred_len]
    p_np  = pred[0, :, ch_ts].cpu().numpy()                       # [pred_len]

    # ── Figure layout ──────────────────────────────────────────────────────
    # Top row : time series (full width)
    # Bottom row: per-layer heatmaps + averaged heatmap (side by side)
    n_cols = n_layers + 1   # one per layer + average

    fig = plt.figure(figsize=(n_cols * 4.2, 8.5))
    gs  = gridspec.GridSpec(
        2, n_cols, figure=fig,
        height_ratios=[2.8, 3.5],
        hspace=0.55, wspace=0.45,
    )

    # ── Time series ────────────────────────────────────────────────────────
    ax_ts = fig.add_subplot(gs[0, :])
    t_hist = np.arange(args.seq_len)
    t_fut  = np.arange(args.seq_len, args.seq_len + args.pred_len)

    ax_ts.plot(t_hist, x_np, color='steelblue',   lw=1.5, label='Input')
    ax_ts.plot(t_fut,  y_np, color='forestgreen', lw=1.5, ls='--', label='Ground truth')
    ax_ts.plot(t_fut,  p_np, color='crimson',     lw=1.5, ls='-',  label='Prediction')

    shade_colors = ['#cce5ff', '#fff3cc']
    for i, s in enumerate(hist_starts):
        end = min(s + args.patch_len, args.seq_len)
        ax_ts.axvspan(s, end, alpha=0.22, color=shade_colors[i % 2], zorder=0)
        ax_ts.axvline(s, color='gray', lw=0.6, ls=':')
    ax_ts.axvline(args.seq_len, color='black', lw=1.1, ls='--')

    ax_ts.set_xlim(0, args.seq_len + args.pred_len)
    ax_ts.set_xlabel('Timestep', fontsize=9)
    ax_ts.set_ylabel('Value (RevIN normalised)', fontsize=9)
    ax_ts.set_title(
        f'Sample #{args.sample_idx}  |  channel {channel}  |  '
        f'seq={args.seq_len}, pred={args.pred_len}, patch={args.patch_len}',
        fontsize=10,
    )
    ax_ts.legend(fontsize=8, loc='upper left')

    # Annotate history patch labels on the time axis
    for i, s in enumerate(hist_starts):
        mid = s + args.patch_len / 2
        ax_ts.text(mid, ax_ts.get_ylim()[0], f'H{i+1}',
                   ha='center', va='bottom', fontsize=7, color='gray')

    # ── Per-layer heatmaps ─────────────────────────────────────────────────
    for i, mat in enumerate(attn_per_layer):
        ax = fig.add_subplot(gs[1, i])
        _draw_heatmap(ax, mat, f'Layer {i+1}  (heads avg)', hist_labels, fut_labels)

    # ── Average heatmap ────────────────────────────────────────────────────
    ax_avg = fig.add_subplot(gs[1, n_layers])
    _draw_heatmap(ax_avg, attn_avg, 'All layers avg', hist_labels, fut_labels)

    fig.suptitle(
        'CATS Cross-Attention  —  future-patch queries → history patches',
        fontsize=12, fontweight='bold', y=1.01,
    )

    if out_path:
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        print(f'Saved → {out_path}')
    else:
        plt.show()


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    # Parse viz-only args first, then remove them from sys.argv so that
    # build_args() (which calls parse_args()) sees only flags it knows about.
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--sample_idx', type=int, default=0)
    p.add_argument('--channel',    type=int, default=0)
    p.add_argument('--split',      type=str, default='val',
                   choices=['train', 'val', 'test'])
    p.add_argument('--out',        type=str, default=None)
    viz_args, remaining = p.parse_known_args()

    # Rewrite sys.argv to only the non-viz flags before build_args() parses
    sys.argv = [sys.argv[0]] + remaining
    base_args = build_args()

    base_args.sample_idx = viz_args.sample_idx
    base_args.channel    = viz_args.channel

    # Force attention storage — checkpoint weights are unaffected by this flag
    base_args.store_attn = True

    device = torch.device(f'cuda:{base_args.gpu}' if torch.cuda.is_available() else 'cpu')

    # ── Load data ──────────────────────────────────────────────────────────
    print(f'Loading {viz_args.split} data ...', flush=True)
    ds, _ = _data_provider(base_args, viz_args.split)
    print(f'  {len(ds):,} samples  enc_in={ds.enc_in}', flush=True)

    if viz_args.sample_idx >= len(ds):
        raise IndexError(
            f"--sample_idx {viz_args.sample_idx} out of range "
            f"(split has {len(ds)} samples)."
        )

    # Single sample, no DataLoader needed
    seq_x, seq_y, _, _ = ds[viz_args.sample_idx]
    sample_x = seq_x.unsqueeze(0)   # [1, seq_len, C]
    sample_y = seq_y.unsqueeze(0)   # [1, label_len+pred_len, C]

    # ── Load model ─────────────────────────────────────────────────────────
    print('Loading model ...', flush=True)
    model = build_model(base_args, ds.enc_in).to(device)
    ckpt_path = os.path.join(base_args.checkpoints, f'{base_args.ckpt}.pth')
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    print(f'  Loaded {ckpt_path}', flush=True)

    # ── Plot ───────────────────────────────────────────────────────────────
    plot_attn(base_args, model, sample_x, sample_y,
              channel=viz_args.channel, out_path=viz_args.out)


if __name__ == '__main__':
    main()
