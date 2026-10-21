#!/usr/bin/env python3
"""Plot per-decoder-layer weight-update norms across step checkpoints.

For each consecutive pair of step_*.pth checkpoints, computes the L2 norm
of the parameter delta for each decoder layer — a proxy for the effective
gradient magnitude in that layer over that training interval.

Usage:
    python plot_layer_norms.py --checkpoints ./checkpoints_bad_data_savesteps
    python plot_layer_norms.py --checkpoints ./checkpoints_bad_data_savesteps --out norms.png
    python plot_layer_norms.py --checkpoints ./checkpoints_bad_data_savesteps --mode norm
"""

import os
import re
import argparse
import torch
import matplotlib.pyplot as plt


# ── State-dict helpers ────────────────────────────────────────────────────────

def _layer_flat(state_dict: dict, layer_idx: int) -> torch.Tensor:
    """Flatten all parameters of decoder layer `layer_idx` into one vector."""
    prefix = f'model.backbone.decoder.layers.{layer_idx}.'
    tensors = [v.float().flatten()
               for k, v in state_dict.items()
               if k.startswith(prefix)]
    if not tensors:
        raise KeyError(
            f"No keys found with prefix '{prefix}'. "
            f"Available prefixes: {set('.'.join(k.split('.')[:4]) for k in state_dict)}"
        )
    return torch.cat(tensors)


def _n_decoder_layers(state_dict: dict) -> int:
    indices = set()
    for k in state_dict:
        m = re.match(r'model\.backbone\.decoder\.layers\.(\d+)\.', k)
        if m:
            indices.add(int(m.group(1)))
    return max(indices) + 1 if indices else 0


# ── Checkpoint discovery ───────────────────────────────────────────────────────

def _load_checkpoints(ckpt_dir: str):
    """Return list of (step, state_dict) sorted by step number."""
    files = [f for f in os.listdir(ckpt_dir)
             if re.match(r'step_\d+\.pth$', f)]
    if not files:
        raise FileNotFoundError(f'No step_*.pth files found in {ckpt_dir}')
    files.sort(key=lambda f: int(re.search(r'\d+', f).group()))
    result = []
    for f in files:
        step = int(re.search(r'\d+', f).group())
        sd   = torch.load(os.path.join(ckpt_dir, f), map_location='cpu')
        result.append((step, sd))
    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoints', type=str, required=True,
                   help='Folder containing step_*.pth checkpoints')
    p.add_argument('--out',  type=str, default=None,
                   help='Output PNG path (default: show interactively)')
    p.add_argument('--mode', type=str, default='delta',
                   choices=['delta', 'norm'],
                   help='"delta": L2 norm of weight change between consecutive '
                        'checkpoints (gradient proxy); '
                        '"norm": L2 norm of weights themselves (default: delta)')
    args = p.parse_args()

    print(f'Loading checkpoints from {args.checkpoints} ...', flush=True)
    ckpts = _load_checkpoints(args.checkpoints)
    print(f'  Found {len(ckpts)} checkpoints: '
          f'step {ckpts[0][0]} → step {ckpts[-1][0]}', flush=True)

    n_layers = _n_decoder_layers(ckpts[0][1])
    if n_layers == 0:
        raise RuntimeError('Could not find any decoder layer keys in the checkpoint.')
    print(f'  Detected {n_layers} decoder layers', flush=True)

    if args.mode == 'delta' and len(ckpts) < 2:
        raise ValueError('Need at least 2 checkpoints to compute deltas.')

    # ── Collect per-layer metric ───────────────────────────────────────────────
    if args.mode == 'delta':
        steps  = [ckpts[i+1][0] for i in range(len(ckpts) - 1)]
        series = {i: [] for i in range(n_layers)}
        for i in range(len(ckpts) - 1):
            _, sd_old = ckpts[i]
            _, sd_new = ckpts[i + 1]
            for li in range(n_layers):
                delta = _layer_flat(sd_new, li) - _layer_flat(sd_old, li)
                series[li].append(delta.norm().item())
        ylabel = 'Weight-update L2 norm  (||ΔW||₂)'
        title  = 'Per-decoder-layer weight-update norm across training steps'
    else:
        steps  = [s for s, _ in ckpts]
        series = {i: [] for i in range(n_layers)}
        for _, sd in ckpts:
            for li in range(n_layers):
                series[li].append(_layer_flat(sd, li).norm().item())
        ylabel = 'Weight L2 norm  (||W||₂)'
        title  = 'Per-decoder-layer weight norm across training steps'

    # ── Plot ──────────────────────────────────────────────────────────────────
    colors = ['steelblue', 'crimson', 'forestgreen', 'darkorange', 'purple']
    fig, axes = plt.subplots(n_layers, 1,
                             figsize=(10, 3.2 * n_layers),
                             sharex=True)
    if n_layers == 1:
        axes = [axes]

    for li, ax in enumerate(axes):
        ax.plot(steps, series[li],
                color=colors[li % len(colors)],
                lw=1.8, marker='o', markersize=3)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(f'Decoder Layer {li + 1}', fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))

    axes[-1].set_xlabel('Global training step', fontsize=9)
    fig.suptitle(title, fontsize=11, fontweight='bold', y=1.01)
    plt.tight_layout()

    if args.out:
        plt.savefig(args.out, dpi=150, bbox_inches='tight')
        print(f'Saved → {args.out}')
    else:
        plt.show()


if __name__ == '__main__':
    main()
