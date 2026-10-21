#!/usr/bin/env python3
"""Build the coarse training set for one channel, and pad it with synthetic data.

The pipeline
------------
    1. Split the raw series by time: train / val / test.
    2. DOWNSAMPLE train+val by G = test_len / pred_len, so that seq_len coarse
       points cover (seq_len / pred_len) * test_len raw steps and the last seq_len
       of them predict pred_len points spanning exactly the test span.
       Test is left at raw resolution — it is the thing being compared against,
       not something to train on.
    3. SMOOTH the coarse series (width in coarse steps, not raw ones).
    4. Slide windows of seq_len + pred_len over it. These are the real samples.
    5. There are usually not many. Two synthetic sources fill the gap:
         kernelsynth  brand-new series drawn from GP priors over a bank of
                      periodic / linear / smooth / noise kernels. Teaches the
                      general shape vocabulary of time series and knows nothing
                      about this dataset.
         tsmixup      convex combinations of the real windows above. Stays inside
                      this dataset's idiom while filling in between the few real
                      examples.

Emits three CSVs into one folder, one sample per row, values only:

    real.csv         seq_len + pred_len columns, one real coarse window per row
    kernelsynth.csv  same shape, synthetic
    tsmixup.csv      same shape, mixtures of real
    meta.json        G, spans, counts, and every setting used

Downsample before smooth
------------------------
This order is deliberate but has a cost worth stating: aliasing introduced by
downsampling cannot be removed afterwards. A cycle shorter than 2G folds into a
spurious slow one during pooling, and smoothing the coarse series then treats
that artefact as signal. Mean pooling is a boxcar of width G, which suppresses
some of it (measured at G=4: a period-6 raw cycle survives at 0.43 amplitude),
so this is not nothing — but it is weaker than smoothing first. Smoothing after
is for cleaning up the coarse trajectory, not for anti-aliasing. `--presmooth`
adds a raw-resolution low-pass before pooling if you want both.

Usage
-----
    python build_samples.py --data ETTh1 --dataset_path ../local_data --channel 6 \
        --seq_len 384 --pred_len 96 --smooth_coarse 4 \
        --n_kernelsynth 5000 --n_tsmixup 5000 \
        --out_dir ./samples/ETTh1_c6
"""

import os
import sys
import json
import argparse
import functools
import numpy as np
import pandas as pd

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from pipeline_coarse import load_channel, SPLITS
from train_coarse import presmooth


# ---------------------------------------------------------------------------
# Real samples
# ---------------------------------------------------------------------------

def block_pool(x, factor, method='mean'):
    """1-D block pooling. Trailing partial block is dropped."""
    if factor <= 1:
        return x
    T = len(x) // factor
    B = x[:T * factor].reshape(T, factor)
    return {'mean': B.mean, 'median': lambda a: np.median(B, a),
            'max': B.max, 'min': B.min}[method](axis=1) \
        if method != 'median' else np.median(B, axis=1)


def real_windows(z, spans, args):
    """Coarse windows of seq_len + pred_len drawn from train+val."""
    L, H = args.seq_len, args.pred_len
    origin = spans[2][0]                      # start of test = end of val
    n_test = spans[2][1] - origin
    G = max(1, n_test // H)

    hist = z[:origin]                         # train + val, raw
    if args.presmooth and args.presmooth > 1:
        hist = presmooth(hist[:, None], args.presmooth, args.smooth_kernel,
                         args.smooth_causal)[:, 0]

    coarse = block_pool(hist, G, args.downsample_method)          # 2. downsample
    wc = args.smooth_coarse or 0
    wc = wc + 1 if wc > 1 and wc % 2 == 0 else wc     # odd only; see train_coarse
    if wc > 1:                                                    # 3. then smooth
        coarse = presmooth(coarse[:, None], wc, args.smooth_kernel,
                           args.smooth_causal)[:, 0]

    W = L + H
    if len(coarse) < W:
        raise SystemExit(
            f'train+val is {origin:,} raw steps = {len(coarse):,} coarse points at '
            f'G={G}, but one sample needs seq_len + pred_len = {W}. Raise '
            f'--pred_len (which lowers G) or lower --seq_len.')
    idx = np.arange(0, len(coarse) - W + 1, args.sample_stride)
    return np.stack([coarse[i:i + W] for i in idx]), G, coarse


def budget(z, spans, args):
    """How many real windows the geometry allows, and why.

    Worth computing up front because the count collapses far faster than it
    looks. Downsampling by G = test_len / pred_len leaves origin/G coarse points,
    and one sample eats seq_len + pred_len of them. Under an 80/10/10 split
    origin is about 9 x test_len, so the whole thing reduces to

        windows  ~=  8 * pred_len - seq_len + 1

    which is independent of the series length: a longer dataset does not help,
    because G grows with it. Halving pred_len roughly halves this and can take it
    straight to zero. The binding constraint is seq_len < 8 * pred_len.
    """
    L, H = args.seq_len, args.pred_len
    origin = spans[2][0]
    n_test = spans[2][1] - origin
    G = max(1, n_test // H)
    pts = origin // G
    need = L + H
    n1 = max(0, pts - need + 1)
    return dict(G=G, points=pts, need=need, at_stride_1=n1,
                at_stride=len(range(0, n1, args.sample_stride)) if n1 else 0,
                rule=8 * H - L + 1)


# ---------------------------------------------------------------------------
# KernelSynth  (adapted from amazon-science/chronos-forecasting
#               scripts/kernel-synth.py, Apache-2.0)
# ---------------------------------------------------------------------------

def kernel_bank(length):
    """The Chronos kernel bank, with periodicities restated in samples.

    The original fixes LENGTH=1024 and writes periodicity=P/LENGTH over
    X = linspace(0, 1); dividing by our own length instead keeps every P meaning
    "P samples" rather than silently rescaling every period with the window size.
    """
    from sklearn.gaussian_process.kernels import (
        RBF, ConstantKernel, DotProduct, ExpSineSquared, RationalQuadratic,
        WhiteKernel,
    )
    periods = [24, 48, 96, 24 * 7, 48 * 7, 96 * 7, 7, 14, 30, 60, 365, 365 * 2,
               4, 26, 52, 6, 12, 10]
    ks = [ExpSineSquared(periodicity=p / length) for p in periods]
    ks += [DotProduct(sigma_0=s) for s in (0.0, 1.0, 10.0)]
    ks += [RBF(length_scale=s) for s in (0.1, 1.0, 10.0)]
    ks += [RationalQuadratic(alpha=a) for a in (0.1, 1.0, 10.0)]
    ks += [WhiteKernel(noise_level=n) for n in (0.1, 1.0)]
    ks += [ConstantKernel()]
    return ks


def kernelsynth(n, length, max_kernels, seed, bank=None):
    """`n` series of `length` points, each from a GP prior over a random kernel.

    Each series composes up to `max_kernels` base kernels with random + and *,
    then draws one sample from that prior. Nothing about the real data enters —
    the point is a broad prior over shapes (trend, seasonality of many periods,
    smoothness, noise), not resemblance to this dataset.
    """
    bank = bank or kernel_bank(length)
    rng = np.random.default_rng(seed)
    X = np.linspace(0, 1, length)[:, None]
    out, tries = [], 0
    while len(out) < n and tries < 20 * n:
        tries += 1
        k = functools.reduce(
            lambda a, b: (a + b) if rng.random() < 0.5 else (a * b),
            rng.choice(bank, rng.integers(1, max_kernels + 1), replace=True))
        try:
            # numpy on macOS/Accelerate raises spurious divide/overflow/invalid
            # warnings from inside matmul even for finite input; the finiteness
            # check below is the real guard.
            with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
                cov = k(X)
                # `eigh` rather than the SVD sklearn's GaussianProcessRegressor
                # uses: same draw, far cheaper, and the reference script says so.
                s = rng.multivariate_normal(np.zeros(length), cov, method='eigh')
        except (np.linalg.LinAlgError, ValueError):
            continue
        if not np.all(np.isfinite(s)):
            continue
        out.append(s)
    if len(out) < n:
        print(f'  ! kernelsynth produced {len(out):,} of {n:,} requested; the rest '
              f'hit non-PSD covariances', flush=True)
    return np.asarray(out)


# ---------------------------------------------------------------------------
# TSMixup
# ---------------------------------------------------------------------------

def tsmixup(pool, n, max_k, alpha, seed, rescale=True):
    """Convex combinations of real windows (Chronos §4.2).

    k ~ U{1..max_k} windows are blended with Dirichlet(alpha) weights.

    `rescale` divides each component by its own mean absolute value first, which
    is what makes a mixture of differently-scaled series meaningful — without it
    the largest-amplitude component dominates and the result is that series with
    a little noise rather than a blend. Pass rescale=False when the pool has
    ALREADY been normalised at formation time: rescaling again would put the
    mixtures on a different scale from the real rows they are meant to resemble,
    which defeats the point of mixing the final training data rather than some
    intermediate form of it.

    Unlike kernelsynth these stay inside the dataset's own idiom — every
    component is a real window — so they fill in *between* the real samples
    rather than broadening the prior.
    """
    rng = np.random.default_rng(seed)
    N, L = pool.shape
    out = np.empty((n, L))
    ks = rng.integers(1, max_k + 1, size=n)
    for i, k in enumerate(ks):
        rows = pool[rng.choice(N, size=k, replace=False if k <= N else True)]
        if rescale:
            sc = np.abs(rows).mean(axis=1, keepdims=True)
            sc[sc < 1e-8] = 1.0
            rows = rows / sc
        w = rng.dirichlet(np.full(k, alpha))[:, None]
        out[i] = (w * rows).sum(axis=0)
    return out, ks


# ---------------------------------------------------------------------------

def write_csv(path, arr, prefix):
    """One sample per row, values only, with an id column — the wide layout."""
    cols = [f't{i}' for i in range(arr.shape[1])]
    df = pd.DataFrame(arr, columns=cols)
    df.insert(0, 'id', [f'{prefix}_{i}' for i in range(len(arr))])
    df.to_csv(path, index=False)
    return path


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=str, nargs='+', default=['ETTh1'])
    p.add_argument('--dataset_path', type=str, default=None)
    p.add_argument('--cache_dir', type=str, default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--channel', type=int, default=0)
    p.add_argument('--features', type=str, default='M')
    p.add_argument('--target', type=str, default='OT')
    p.add_argument('--seq_len', type=int, default=384)
    p.add_argument('--pred_len', type=int, default=96)
    p.add_argument('--train_range', type=float, nargs=2, default=None)
    p.add_argument('--val_range', type=float, nargs=2, default=None)
    p.add_argument('--test_range', type=float, nargs=2, default=None)
    p.add_argument('--train_on', type=str, default='train+val')

    p.add_argument('--downsample_method', type=str, default='mean',
                   choices=['mean', 'median', 'max', 'min'])
    p.add_argument('--smooth_coarse', type=int, default=0,
                   help='Low-pass applied AFTER downsampling, width in coarse '
                        'steps. Cleans up the coarse trajectory; cannot undo '
                        'aliasing, which is already folded in by then.')
    p.add_argument('--presmooth', type=int, default=0,
                   help='Optional low-pass BEFORE downsampling, width in raw '
                        'steps. This is the one that actually anti-aliases; 2*G '
                        'is the usual minimum.')
    p.add_argument('--smooth_kernel', type=str, default='hann',
                   choices=['hann', 'boxcar'])
    p.add_argument('--smooth_causal', action='store_true')
    p.add_argument('--sample_stride', type=int, default=1,
                   help='Coarse steps between consecutive real windows.')

    p.add_argument('--n_kernelsynth', type=int, default=5000)
    p.add_argument('--max_kernels', type=int, default=5)
    p.add_argument('--n_tsmixup', type=int, default=5000)
    p.add_argument('--mixup_max_k', type=int, default=3)
    p.add_argument('--mixup_alpha', type=float, default=1.5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out_dir', type=str, required=True)
    args = p.parse_args()

    z, spans, chan_name, _, scaler = load_channel(args)
    L, H = args.seq_len, args.pred_len
    W = L + H

    print(f'{args.data[0]}  channel {args.channel} ({chan_name})  {len(z):,} steps',
          flush=True)
    for lab, (a, b) in zip(SPLITS, spans):
        print(f'  {lab:5s} raw [{a:>7,}, {b:>7,})  {b - a:>7,} steps', flush=True)

    real, G, coarse = real_windows(z, spans, args)
    origin = spans[2][0]
    print(f'\ndownsample train+val by G = test_len / pred_len = '
          f'{spans[2][1] - origin:,} / {H} = {G}', flush=True)
    print(f'  {origin:,} raw steps -> {len(coarse):,} coarse points'
          f'  (one sample = {W} points = {W * G:,} raw steps)', flush=True)
    wc_eff = args.smooth_coarse or 0
    wc_eff = wc_eff + 1 if wc_eff > 1 and wc_eff % 2 == 0 else wc_eff
    print(f'  smoothing: presmooth {args.presmooth or 0} raw'
          f' / coarse {wc_eff}'
          f'  ({"causal" if args.smooth_causal else "centred"} {args.smooth_kernel})',
          flush=True)
    b = budget(z, spans, args)
    print(f'  {b["points"]:,} coarse points available, {b["need"]} per sample'
          f'  -> {b["at_stride_1"]:,} windows at stride 1,'
          f' {b["at_stride"]:,} at stride {args.sample_stride}', flush=True)
    print(f'  real samples : {len(real):,}', flush=True)

    if b['at_stride'] < 20:
        alt = next((h for h in range(H + 1, 8 * H + 1)
                    if (spans[2][0] // max(1, (spans[2][1] - spans[2][0]) // h))
                    - (L + h) + 1 >= 200), None)
        print(f'\n  ! only {b["at_stride"]:,} real samples. This is geometry, not a '
              f'bug: downsampling by G = test_len / pred_len = {b["G"]} leaves '
              f'{b["points"]:,} coarse points and one sample needs {b["need"]}.',
              flush=True)
        print(f'    Under an 80/10/10 split the whole thing collapses to '
              f'  windows ~= 8 * pred_len - seq_len + 1 = 8 * {H} - {L} + 1 = '
              f'{b["rule"]:,}', flush=True)
        print(f'    — independent of series length, since G grows with it. You need '
              f'seq_len < 8 * pred_len; here that is {L} < {8 * H}.', flush=True)
        if alt:
            print(f'    Fix: raise --pred_len to about {alt} (or lower --seq_len), '
                  f'and lower --sample_stride.', flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    paths = {'real': write_csv(os.path.join(args.out_dir, 'real.csv'), real, 'real')}

    if args.n_kernelsynth > 0:
        print(f'\nkernelsynth: {args.n_kernelsynth:,} series of {W} points ...',
              flush=True)
        ks = kernelsynth(args.n_kernelsynth, W, args.max_kernels, args.seed)
        paths['kernelsynth'] = write_csv(
            os.path.join(args.out_dir, 'kernelsynth.csv'), ks, 'ks')
        print(f'  {len(ks):,} written', flush=True)

    if args.n_tsmixup > 0:
        print(f'\ntsmixup: {args.n_tsmixup:,} mixtures of up to {args.mixup_max_k} '
              f'real windows, Dirichlet(alpha={args.mixup_alpha:g}) ...', flush=True)
        if len(real) < 2 * args.mixup_max_k:
            print(f'  ! the real pool is {len(real):,} window(s), below '
                  f'2 * --mixup_max_k = {2 * args.mixup_max_k}. Mixtures then draw '
                  f'the same windows over and over — at a pool of 1 every output '
                  f'is that one series rescaled, which is why its roughness and '
                  f'autocorrelation come out identical to real. Fix the sample '
                  f'count first; these rows add nothing until you do.', flush=True)
        mx, ks_used = tsmixup(real, args.n_tsmixup, args.mixup_max_k,
                              args.mixup_alpha, args.seed + 1)
        paths['tsmixup'] = write_csv(
            os.path.join(args.out_dir, 'tsmixup.csv'), mx, 'mix')
        print('  components per sample: '
              + ', '.join(f'k={k}: {int((ks_used == k).sum()):,}'
                          for k in range(1, args.mixup_max_k + 1)), flush=True)

    meta = {'dataset': args.data[0], 'channel': args.channel,
            'channel_name': chan_name, 'n': int(len(z)),
            'spans': {k: [int(a), int(b)] for k, (a, b) in zip(SPLITS, spans)},
            'G': int(G), 'seq_len': L, 'pred_len': H, 'sample_len': W,
            'coarse_points_train_val': int(len(coarse)),
            'counts': {k: int(sum(1 for _ in open(v)) - 1) for k, v in paths.items()},
            'settings': {k: getattr(args, k) for k in
                         ('downsample_method', 'presmooth', 'smooth_coarse',
                          'smooth_kernel', 'smooth_causal', 'sample_stride',
                          'max_kernels', 'mixup_max_k', 'mixup_alpha', 'seed')},
            'scaler': {'mean': float(scaler.mean_[args.channel]),
                       'std': float(np.sqrt(scaler.var_[args.channel]))}}
    with open(os.path.join(args.out_dir, 'meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=2)

    print(f'\n-> {args.out_dir}', flush=True)
    for k, v in paths.items():
        print(f'   {k:<12} {meta["counts"][k]:>7,} rows x {W} cols   {v}', flush=True)
    print(f'   meta.json')
    print(f'\nView them:  python visualize_samples.py --dir {args.out_dir}', flush=True)


if __name__ == '__main__':
    main()
