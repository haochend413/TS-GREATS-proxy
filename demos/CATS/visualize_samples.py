#!/usr/bin/env python3
"""Look at the samples in real.csv / kernelsynth.csv / tsmixup.csv side by side.

One column per source, `--n` rows of randomly drawn samples, with the
seq_len | pred_len boundary marked so each panel reads as the task it will be
trained on: everything left of the line is input, everything right is target.

The three sources are supposed to look different, and the figure is how you
check that they differ in the intended way:

    real         what the dataset actually does at this resolution
    kernelsynth  a broad prior over shapes — some will look nothing like the
                 data, which is the point; it teaches vocabulary, not content
    tsmixup      mean-scaled convex blends of real windows, so they should read
                 as plausible-but-unseen versions of the real column

If tsmixup looks identical to real, `--mixup_max_k` is probably 1. If it looks
like noise, the components are being blended across incompatible scales — check
that mean-scaling is doing its job by comparing the printed spreads.

Usage
-----
    python visualize_samples.py --dir ./samples/ETTh1_c6
    python visualize_samples.py --dir ./samples/ETTh1_c6 --n 8 --overlay
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SOURCES = ('real', 'kernelsynth', 'tsmixup')
COLOR = {'real': '#1f77b4', 'kernelsynth': '#d62728', 'tsmixup': '#2ca02c'}


def load(d):
    """Every source CSV present in `d`, as [N, T] float arrays."""
    out = {}
    for s in SOURCES:
        p = os.path.join(d, f'{s}.csv')
        if os.path.isfile(p):
            out[s] = pd.read_csv(p).iloc[:, 1:].values.astype(np.float64)
    if not out:
        raise SystemExit(f'no {"/".join(SOURCES)} .csv found in {d}')
    return out


def stats(a):
    """Per-sample summaries, averaged — enough to tell the sources apart."""
    m = a.mean(axis=1)
    sd = a.std(axis=1)
    d1 = np.diff(a, axis=1)
    rough = d1.std(axis=1) / (sd + 1e-12)
    ac1 = np.array([np.corrcoef(x[:-1], x[1:])[0, 1] if x.std() > 1e-9 else np.nan
                    for x in a])
    return dict(n=len(a), level=m.mean(), spread=sd.mean(),
                roughness=np.nanmean(rough), ac1=np.nanmean(ac1))


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', required=True, help='folder written by build_samples.py')
    p.add_argument('--n', type=int, default=6, help='samples drawn per source')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--normalize', action='store_true',
                   help='Per-sample zero-mean unit-variance, i.e. what the model '
                        'sees after its own instance norm. Use this to compare '
                        'shapes rather than levels.')
    p.add_argument('--overlay', action='store_true',
                   help='One panel per source with --n samples drawn over each '
                        'other, instead of a grid. Better for judging the spread '
                        'of a source than any individual sample.')
    p.add_argument('--out', default=None)
    args = p.parse_args()

    data = load(args.dir)
    meta = {}
    mp = os.path.join(args.dir, 'meta.json')
    if os.path.isfile(mp):
        meta = json.load(open(mp))
    L = meta.get('seq_len')
    gapped = meta.get('kind') == 'gapped'
    # Either geometry can land here: the coarse builder records a pooling factor
    # G, the gapped one an invisible gap. Neither is guaranteed to be present.
    geom = (f'gap={meta["gap"]:,}' if gapped
            else f'G={meta["G"]}' if 'G' in meta else 'raw')
    rng = np.random.default_rng(args.seed)

    print(f'{args.dir}')
    if meta:
        print(f'  {meta["dataset"]} ch{meta["channel"]} ({meta.get("channel_name")})'
              f'  {geom}  seq_len={meta["seq_len"]} pred_len={meta["pred_len"]}')
        if gapped:
            print(f'  the dotted line is the seq_len | pred_len boundary; '
                  f'{meta["gap"]:,} steps are missing there and never shown to '
                  f'the model, so a jump across it is expected')
    print(f'\n  {"source":<13} {"n":>8} {"level":>8} {"spread":>8} '
          f'{"roughness":>10} {"lag-1 ac":>9}')
    for s, a in data.items():
        st = stats(a)
        print(f'  {s:<13} {st["n"]:>8,} {st["level"]:>8.3f} {st["spread"]:>8.3f} '
              f'{st["roughness"]:>10.3f} {st["ac1"]:>9.3f}')

    prep = (lambda x: (x - x.mean()) / (x.std() + 1e-8)) if args.normalize \
        else (lambda x: x)
    ncol = len(data)

    if args.overlay:
        fig, axes = plt.subplots(1, ncol, figsize=(5.2 * ncol, 3.6), squeeze=False)
        for c, (s, a) in enumerate(data.items()):
            ax = axes[0][c]
            for i in rng.choice(len(a), min(args.n, len(a)), replace=False):
                ax.plot(prep(a[i]), color=COLOR[s], lw=0.8, alpha=0.55)
            if L:
                ax.axvline(L, color='k', lw=1.0, ls=':')
            ax.set_title(f'{s}  ({len(a):,} samples)', fontsize=10)
            ax.grid(alpha=0.25)
    else:
        fig, axes = plt.subplots(args.n, ncol, figsize=(5.2 * ncol, 1.9 * args.n),
                                 squeeze=False)
        for c, (s, a) in enumerate(data.items()):
            pick = rng.choice(len(a), min(args.n, len(a)), replace=False)
            for r in range(args.n):
                ax = axes[r][c]
                if r < len(pick):
                    y = prep(a[pick[r]])
                    if L:
                        ax.plot(np.arange(L), y[:L], color=COLOR[s], lw=1.1)
                        ax.plot(np.arange(L, len(y)), y[L:], color='0.35', lw=1.3)
                        ax.axvline(L, color='k', lw=0.9, ls=':')
                    else:
                        ax.plot(y, color=COLOR[s], lw=1.1)
                    ax.grid(alpha=0.25)
                else:
                    ax.axis('off')
                if r == 0:
                    ax.set_title(f'{s}  ({len(a):,} samples)', fontsize=10)
        if L:
            axes[0][0].set_ylabel('input | gap | target' if gapped
                                  else 'input | target', fontsize=8)

    title = 'samples' + ('  [per-sample normalized]' if args.normalize else '')
    if meta:
        title += (f'   {meta["dataset"]} ch{meta["channel"]}  {geom}  '
                  f'{meta["seq_len"]}+{meta["pred_len"]}')
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = args.out or os.path.join(
        args.dir, 'samples_overlay.png' if args.overlay else 'samples.png')
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f'\n-> {out}')


if __name__ == '__main__':
    main()
