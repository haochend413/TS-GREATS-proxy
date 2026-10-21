#!/usr/bin/env python3
"""Step 1 of the guiding-set ablation: how far is each block from test?

Cuts one channel into ten equal chronological blocks (`ablation_data`), then
measures, for each of the nine train-region blocks, the two-sample distance
between its windows and the test block's windows. That number is the x-axis of
the whole ablation: `run_ablation.py` trains one model per block using it as the
guiding set, and `plot_ablation.py` asks whether the distance predicts the test
loss.

What is compared
----------------
The *windows the training scripts consume* — same seq_len/pred_len, same
train-fitted scaler, same block borders — not the raw series. A distance on raw
timesteps would answer a question no model is ever asked.

Three representations, because "distance" means different things to the data
and to the model (identical to `measure_split_distance.py`, imported from it):

    raw    the scaled window flattened. Dominated by level and scale drift.
    revin  after per-window instance normalisation — what the backbone actually
           sees (`model.py:63-65`). **This is the shift that can hurt.**
    stats  interpretable per-window summaries (level, spread, trend, ACF,
           spectral bands). Low-dimensional, so the classifier test stays honest.

Four distances: MMD^2 (RBF), energy, sliced Wasserstein, and a classifier AUC.

One bandwidth for all nine comparisons
--------------------------------------
`measure_split_distance.py` picks the RBF bandwidth per pair by the median
heuristic, which is right when you read one number at a time. Here nine numbers
are *ranked against each other*, and a per-pair bandwidth would rescale each
comparison by its own spread — the ranking would then partly reflect bandwidth,
not distance. So gamma is fixed once per representation from the pooled windows
of every block. Pass --per_pair_gamma for the original behaviour.

The null you should compare against
-----------------------------------
Never zero. Adjacent train blocks are the distance produced by time simply
passing, without any of the drift the ablation is about; it is printed and drawn
as a dashed line. Consecutive windows also overlap by seq_len-1 steps, which
inflates every absolute value — the null inherits that too, so comparisons stay
fair even though the magnitudes do not mean much on their own.

Usage
-----
    python ablation_gap.py --data ETTh1 --dataset_path ../local_data --channel 6
    python ablation_gap.py --data electricity --dataset_path ../local_data \
        --channel 5 --seq_len 96 --pred_len 96 --repr raw revin stats \
        --out_dir ./ablation/electricity_ch5
"""

import sys
import os
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from ablation_data import load_scaled_series, AblationSplits
from measure_split_distance import (
    REPS, mmd2, energy_distance, sliced_wasserstein, c2st_auc, _pd2,
)

BLOCK_CMAP = plt.get_cmap('viridis')
TEST_COLOR = '#55A868'


# ---------------------------------------------------------------------------
# Distances
# ---------------------------------------------------------------------------

def shared_gamma(reps, seed=0, cap=400):
    """One RBF bandwidth for every comparison: 1 / median pairwise sq distance.

    Pooled over a capped, evenly spread subsample of every block so no single
    block sets the scale. See the module docstring for why this is not left to
    the per-pair median heuristic.
    """
    rng = np.random.default_rng(seed)
    per = max(2, cap // max(1, len(reps)))
    pooled = np.concatenate([
        R if len(R) <= per else R[rng.choice(len(R), per, replace=False)]
        for R in reps
    ])
    med = float(np.median(_pd2(pooled, pooled)))
    return 1.0 / max(med, 1e-12)


def distances(A, B, args, rng, gamma):
    out = {
        'mmd2': mmd2(A, B, gamma=gamma),
        'energy': energy_distance(A, B),
        'swd': sliced_wasserstein(A, B, args.n_proj, rng),
    }
    if not args.no_c2st:
        out['auc'] = c2st_auc(A, B, args.seed)
    return out


def _sub(X, n, rng):
    return X if len(X) <= n else X[rng.choice(len(X), n, replace=False)]


def bootstrap(A, B, args, gamma, tag=''):
    """Mean and std of every distance over `repeats` independent subsamples."""
    acc = {}
    for r in range(args.repeats):
        rng = np.random.default_rng(args.seed + 1000 * r + len(tag))
        for k, v in distances(_sub(A, args.n_samples, rng),
                              _sub(B, args.n_samples, rng), args, rng, gamma).items():
            acc.setdefault(k, []).append(v)
    return {k: {'mean': float(np.mean(v)), 'std': float(np.std(v))}
            for k, v in acc.items()}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def measure(args):
    series = load_scaled_series(
        args.data, dataset_path=args.dataset_path, channel=args.channel,
        features=args.features, target=args.target, cache_dir=args.cache_dir,
        n_splits=args.n_splits)
    splits = AblationSplits(series, args.seq_len, args.label_len, args.pred_len,
                            context=args.context)

    print(f"{series['name']}  n={series['n']:,}  channel={series['cols'] if args.channel is not None else 'all'}"
          f"  enc_in={series['enc_in']}", flush=True)
    print(f'  block length : {series["blocks"][0][1] - series["blocks"][0][0]:,} steps'
          f'   test: {series["test"][1] - series["test"][0]:,} steps', flush=True)
    for row in splits.summary():
        print(f'    P{row["block"]:<5} [{row["start"]:>7},{row["end"]:>7})'
              f'  {row["windows"]:>7,} windows', flush=True)

    # Windows once per block; every representation and every distance reads
    # these same arrays, so the blocks are never resampled between measures.
    W = [d.window_array(on=args.on, pool=args.pool) for d in splits.blocks]
    W_test = splits.test.window_array(on=args.on, pool=args.pool)

    results = {}
    for rep_name in args.repr:
        fn = REPS[rep_name]
        R = [fn(w) for w in W]
        R_test = fn(W_test)
        gamma = None if args.per_pair_gamma else shared_gamma(R + [R_test], args.seed)

        per_block = []
        for i, Ri in enumerate(R):
            per_block.append(bootstrap(Ri, R_test, args, gamma, tag=f'{rep_name}{i}'))
            print(f'  [{rep_name}] P{i} vs test  '
                  + '  '.join(f'{k}={v["mean"]:.4f}±{v["std"]:.3f}'
                              for k, v in per_block[-1].items()), flush=True)

        # The training set, block by block. Holding out block k does not only
        # change the guiding set — it changes what is trained on, since the
        # other eight blocks become the training data. If block k sat close to
        # test, removing it pushes the *training* distribution away from test;
        # if it sat far, removing it pulls training closer. That is a second,
        # opposite-signed mechanism running underneath the guidance effect, and
        # measuring it is the only way to tell the two apart.
        #
        # Magnitude caveat: this pools eight blocks, so it is a far broader
        # distribution than a single block, and breadth alone shrinks MMD — a
        # wide distribution overlaps a narrow one almost by construction. Read
        # these numbers against each other across k, never against the
        # single-block gaps above.
        train_blocks = None
        if not args.no_train_gap:
            train_blocks = []
            for i in range(len(R)):
                pool = np.concatenate([R[j] for j in range(len(R)) if j != i])
                train_blocks.append(
                    bootstrap(pool, R_test, args, gamma, tag=f'{rep_name}tr{i}'))
                print(f'  [{rep_name}] train\\P{i} vs test  '
                      + '  '.join(f'{k}={v["mean"]:.4f}'
                                  for k, v in train_blocks[-1].items()), flush=True)

        # NULL: adjacent train blocks — drift-free elapsed time.
        adj = [bootstrap(R[i], R[i + 1], args, gamma, tag=f'adj{i}')
               for i in range(len(R) - 1)]
        null = {k: {'mean': float(np.mean([a[k]['mean'] for a in adj])),
                    'std': float(np.std([a[k]['mean'] for a in adj]))}
                for k in adj[0]}
        print(f'  [{rep_name}] NULL adjacent  '
              + '  '.join(f'{k}={v["mean"]:.4f}±{v["std"]:.3f}' for k, v in null.items()),
              flush=True)

        results[rep_name] = {
            'gamma': None if gamma is None else float(gamma),
            'blocks': per_block,
            'train_blocks': train_blocks,
            'null_adjacent': null,
        }

    out = {
        'config': {k: v for k, v in vars(args).items()},
        'dataset': series['name'],
        'channel': args.channel,
        'columns': series['cols'],
        'n': series['n'],
        'blocks': [list(s) for s in series['blocks']],
        'test': list(series['test']),
        'windows': splits.summary(),
        'distances': results,
    }
    return out, series


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_timeline(out, series, args, path, rep, metric):
    """The whole channel on one timeline, blocks shaded, gap-to-test underneath.

    Reading it: the top panel is what the model sees, block by block; the bottom
    panel is how far each block's window distribution sits from the test block's,
    on the same x axis, so a visible regime change and a jump in the distance line
    up in the eye. The dashed line is the adjacent-block null — a block below it
    is no further from test than two neighbouring blocks are from each other.
    """
    vals = series['values']
    n = series['n']
    ch = 0
    blocks, test = series['blocks'], series['test']
    d = out['distances'][rep]
    gap = [b[metric]['mean'] for b in d['blocks']]
    err = [b[metric]['std'] for b in d['blocks']]
    null = d['null_adjacent'][metric]['mean']

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(16, 7.2), sharex=True, height_ratios=[2.2, 1],
        layout='constrained', gridspec_kw=dict(hspace=0.06))

    x = np.arange(n)
    norm = plt.Normalize(min(gap), max(gap))
    ax.plot(x, vals[:, ch], lw=0.4, color='#222222', zorder=3)
    for i, (a, b) in enumerate(blocks):
        ax.axvspan(a, b, color=BLOCK_CMAP(norm(gap[i])), alpha=0.38, lw=0, zorder=1)
        ax.axvline(a, color='white', lw=1.0, zorder=2)
        ax.text((a + b) / 2, 0.975, f'P{i}', transform=ax.get_xaxis_transform(),
                ha='center', va='top', fontsize=9, fontweight='bold')
        ax.text((a + b) / 2, 0.905, f'{gap[i]:.3f}', transform=ax.get_xaxis_transform(),
                ha='center', va='top', fontsize=8, color='#333333')
    # Test is not on the colour scale — it is the reference every block is
    # measured against — so it gets a hatch instead of a shade.
    for a_ in (ax, ax2):
        a_.axvspan(*test, facecolor='#DDDDDD', edgecolor='#666666', hatch='///',
                   alpha=0.55, lw=0, zorder=1)
        a_.axvline(test[0], color='#333333', lw=1.4, zorder=2)
    ax.text(sum(test) / 2, 0.975, 'TEST', transform=ax.get_xaxis_transform(),
            ha='center', va='top', fontsize=9, fontweight='bold')

    col = series['cols'][ch]
    extra = f' (+{series["enc_in"] - 1} more channels)' if series['enc_in'] > 1 else ''
    ax.set_ylabel(f'{col} (scaled){extra}')
    ax.set_title(
        f'{series["name"]}  ch={col}   {args.n_splits} guiding blocks + test'
        f'   |   shading = {metric} to test on `{rep}` windows'
        f'   (seq_len={args.seq_len}, pred_len={args.pred_len}, on={args.on})')

    centers = [(a + b) / 2 for a, b in blocks]
    for i, (a, b) in enumerate(blocks):
        ax2.axvspan(a, b, color=BLOCK_CMAP(norm(gap[i])), alpha=0.25, lw=0, zorder=1)
    ax2.errorbar(centers, gap, yerr=err, marker='o', ms=6, lw=1.6,
                 color='#1a1a1a', capsize=3, zorder=3)
    ax2.axhline(null, ls='--', lw=1.3, color='#C44E52', zorder=2,
                label=f'NULL: adjacent blocks = {null:.4f}')
    ax2.set_ylabel(f'{metric}  ({rep})')
    ax2.set_xlabel('timestep')
    ax2.set_xlim(0, n)
    ax2.legend(loc='upper left', fontsize=9, framealpha=0.9)
    ax2.grid(alpha=0.25)

    sm = plt.cm.ScalarMappable(norm=norm, cmap=BLOCK_CMAP)
    cb = fig.colorbar(sm, ax=[ax, ax2], fraction=0.02, pad=0.01)
    cb.set_label(f'{metric} to test', fontsize=9)

    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f'  -> {path}', flush=True)


def _rescale(m, s, null, mode):
    """Put every representation's curve on a comparable scale.

    Absolute distances differ by three orders of magnitude between
    representations — `revin` lives at 1e-3 where `stats` lives at 1e0 — so on a
    shared axis the small one is a flat line at zero and its *shape*, which is
    the part the ablation actually reads, is invisible.

        null    divide by the adjacent-block null. Preserves the comparison that
                matters: 1.0 means "no further from test than two neighbouring
                blocks are from each other", so above 1 is drift and below 1 is
                not. The default.
        max     divide by the largest block value; every curve peaks at 1.
        minmax  stretch to [0, 1]. The most legible shape, but zero and the null
                both move, so only the ranking survives.
        none    absolute values, as measured.

    Returns the rescaled (mean, std, null).
    """
    m, s = np.asarray(m, float), np.asarray(s, float)
    if mode == 'none':
        return m, s, null

    def _safe(d):
        return d if np.isfinite(d) and abs(d) > 1e-12 else 1.0

    if mode == 'null':
        # A null at ~0 means the blocks are indistinguishable even from their
        # neighbours; fall back to the peak so the panel still draws.
        d = _safe(null) if abs(null) > 1e-12 else _safe(np.nanmax(np.abs(m)))
        return m / d, s / d, null / d
    if mode == 'max':
        d = _safe(np.nanmax(np.abs(m)))
        return m / d, s / d, null / d
    lo, hi = np.nanmin(m), np.nanmax(m)
    d = _safe(hi - lo)
    return (m - lo) / d, s / d, (null - lo) / d


_NORM_LABEL = {
    'null': 'distance to test  (\u00f7 adjacent-block null)',
    'max': 'distance to test  (\u00f7 max over blocks)',
    'minmax': 'distance to test  (min-max over blocks)',
    'none': 'distance to test',
}


def plot_gap_panels(out, args, path):
    """Every distance, every representation: one panel per metric, one line per repr."""
    reps = list(out['distances'])
    metrics = [m for m in ('mmd2', 'energy', 'swd', 'auc')
               if m in out['distances'][reps[0]]['blocks'][0]]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.8),
                             squeeze=False)
    ks = np.arange(args.n_splits)
    for ax, metric in zip(axes[0], metrics):
        # AUC is already on a fixed, interpretable scale ([0.5, 1]) and does not
        # collide across representations, so it is never rescaled.
        mode = 'none' if metric == 'auc' else args.gap_norm
        for j, rep in enumerate(reps):
            d = out['distances'][rep]
            m, s, null = _rescale(
                [b[metric]['mean'] for b in d['blocks']],
                [b[metric]['std'] for b in d['blocks']],
                d['null_adjacent'][metric]['mean'], mode)
            c = plt.get_cmap('tab10')(j)
            ax.errorbar(ks, m, yerr=s, marker='o', ms=5, lw=1.5, capsize=3,
                        color=c, label=rep)
            # Under `null` every representation's null lands on 1.0 by
            # construction, so three overlapping coloured lines would just be
            # one line wearing the last colour drawn. One grey line says it.
            if mode != 'null':
                ax.axhline(null, ls='--', lw=1.0, color=c, alpha=0.6)
        if mode == 'null':
            ax.axhline(1.0, ls='--', lw=1.2, color='#555555', alpha=0.8)
        ax.set_title(metric + ('' if mode == 'none' else f'   [{mode}]'))
        ax.set_xlabel('guiding block k')
        ax.set_xticks(ks)
        ax.grid(alpha=0.25)
        ax.set_ylabel(_NORM_LABEL[mode] if metric == 'auc' else '')
    axes[0][0].set_ylabel(_NORM_LABEL[args.gap_norm])
    axes[0][-1].legend(fontsize=8, title='repr\n(dashed = null)'
                       if args.gap_norm != 'null' else 'repr\n(grey = null at 1.0)')
    fig.suptitle(f'{out["dataset"]}  ch={out["columns"]}  — block-to-test distance'
                 f'  (higher = further from test)', y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}', flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(
        description='Distribution gap between each guiding block and the test block')
    p.add_argument('--data', type=str, nargs='+', default=['ETTh1'])
    p.add_argument('--dataset_path', type=str, default=None)
    p.add_argument('--cache_dir', type=str,
                   default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--channel', type=str, default=None,
                   help='Channel index or column name. Omit to keep every channel.')
    p.add_argument('--features', type=str, default='M', choices=['M', 'S'])
    p.add_argument('--target', type=str, default='OT')
    p.add_argument('--seq_len', type=int, default=96)
    p.add_argument('--label_len', type=int, default=48)
    p.add_argument('--pred_len', type=int, default=96)
    p.add_argument('--n_splits', type=int, default=9,
                   help='Guiding blocks in the train region. The series is cut into '
                        'n_splits+1 equal blocks; the last one is test.')
    p.add_argument('--context', action='store_true',
                   help="Let each block's first window reach seq_len steps into the "
                        'previous block (the dataset.py convention). Off by default '
                        'so guiding and training windows never share input steps.')
    p.add_argument('--on', type=str, default='xy', choices=['x', 'y', 'xy'],
                   help='Compare input windows, target windows, or both concatenated.')
    p.add_argument('--repr', type=str, nargs='+', default=['revin'],
                   choices=list(REPS),
                   help='Window representations to measure the distance on. Default '
                        'is `revin` alone — the only one that describes what the '
                        'model sees, since model.py instance-normalises every window '
                        'before the backbone. `raw` and `stats` both end up measuring '
                        'level drift (they rank the blocks ~identically, and ~90%% of '
                        'that ranking is explained by the difference in mean level), '
                        'which is exactly the component RevIN deletes. Add them back '
                        'when you want that contrast on the page.')
    p.add_argument('--pool', type=int, default=2000,
                   help='Windows kept per block before subsampling (evenly spread).')
    p.add_argument('--n_samples', type=int, default=500,
                   help='Windows per distance evaluation.')
    p.add_argument('--repeats', type=int, default=8,
                   help='Independent subsamples; the spread becomes the error bar.')
    p.add_argument('--n_proj', type=int, default=256, help='Slices for SWD.')
    p.add_argument('--no_c2st', action='store_true',
                   help='Skip the classifier two-sample test (the slow one).')
    p.add_argument('--per_pair_gamma', action='store_true',
                   help='Median-heuristic RBF bandwidth per pair instead of one '
                        'shared bandwidth. Makes the nine MMDs less comparable.')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--no_train_gap', action='store_true',
                   help='Skip the leave-one-block-out training-set distances. They '
                        'are what separates "this block guided badly" from "removing '
                        'this block from training hurt", so only skip them if you '
                        'are re-running for speed.')
    p.add_argument('--gap_norm', type=str, default='null',
                   choices=['null', 'max', 'minmax', 'none'],
                   help='How 02_gap.png puts the representations on one axis. They '
                        'differ by orders of magnitude — revin sits at 1e-3 where '
                        'stats sits at 1e0 — so unscaled, the small one is a flat '
                        'line at zero. `null` divides by the adjacent-block null, '
                        'which keeps 1.0 meaningful; `minmax` is the most legible '
                        'shape; `none` is the old absolute view. gap.json always '
                        'stores the absolute numbers either way.')
    p.add_argument('--plot_repr', type=str, default='revin',
                   help='Representation drawn on the timeline plot.')
    p.add_argument('--plot_metric', type=str, default='mmd2',
                   help='Distance drawn on the timeline plot.')
    p.add_argument('--out_dir', type=str, default=None,
                   help='Default: ./ablation/<data>_ch<channel>')
    return p.parse_args()


def main():
    args = build_args()
    if args.out_dir is None:
        ch = 'all' if args.channel is None else args.channel
        args.out_dir = os.path.join(MODEL_DIR, 'ablation',
                                    f'{args.data[0]}_ch{ch}')
    os.makedirs(args.out_dir, exist_ok=True)

    out, series = measure(args)

    gap_path = os.path.join(args.out_dir, 'gap.json')
    with open(gap_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\nGap saved -> {gap_path}', flush=True)

    rep = args.plot_repr if args.plot_repr in out['distances'] else args.repr[0]
    plot_timeline(out, series, args,
                  os.path.join(args.out_dir, '01_timeline.png'), rep, args.plot_metric)
    plot_gap_panels(out, args, os.path.join(args.out_dir, '02_gap.png'))


if __name__ == '__main__':
    main()
