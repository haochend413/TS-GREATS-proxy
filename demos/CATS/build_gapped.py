#!/usr/bin/env python3
"""Build gapped training samples: history - gap (invisible) - target.

The geometry
------------
Raw data in, smoothed, then every sample is

    [ history: seq_len ][ gap: never shown ][ target: pred_len ]

so the model learns to forecast a window that starts `gap` steps after its input
ends. No downsampling anywhere — the resolution is the data's own.

Why the gap buys anything
-------------------------
The test span is covered chunk by chunk, and chunk k (covering test[kH, (k+1)H))
takes its history from the stretch ending at `origin + k*H - gap`. That history is
REAL data whenever `k*H <= gap`. So with

    gap  >=  test_len - pred_len

every chunk of the test span is produced from data that already exists, and
nothing is ever fed back into the model. That is the whole point: a free-running
rollout compounds its own errors, and this replaces the recursion with a fixed,
larger horizon. The price is exactly that horizon — the last chunk is predicting
`gap + pred_len` steps ahead — so this trades compounding error for distance.

`--gap 0` picks `test_len - pred_len`, the smallest gap that covers the span.
Anything smaller covers only `gap + pred_len` raw steps of test, and the script
says so rather than quietly truncating.

Output
------
One folder, one sample per row, `seq_len + pred_len` columns — the gap is not
stored because it is never shown to the model:

    real.csv         gapped windows from train+val
    tsmixup.csv      Dirichlet-weighted convex blends of those
    kernelsynth.csv  optional, off by default here (--n_kernelsynth)
    meta.json        gap, spans, counts, every setting

Usage
-----
    python build_gapped.py --data ETTh1 --dataset_path ../local_data --channel 6 \
        --seq_len 384 --pred_len 96 --gap 0 --smooth_window 12 --smooth_causal \
        --n_tsmixup 5000 --out_dir ./gapped/ETTh1_c6
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from pipeline_coarse import load_channel, SPLITS
from train_coarse import presmooth
from build_samples import kernelsynth, tsmixup, write_csv


# ---------------------------------------------------------------------------
# Preprocessing: despike, then smooth
# ---------------------------------------------------------------------------

def _rolling(x, w, fn, causal):
    """Local statistic over a window of `w`, edge-safe. Returns same length."""
    from numpy.lib.stride_tricks import sliding_window_view
    w = max(3, int(w) | 1)                       # odd, so it has a centre
    half = w // 2
    pad = (w - 1, 0) if causal else (half, half)
    xp = np.pad(x, pad, mode='edge')
    return fn(sliding_window_view(xp, w), axis=-1)


def despike(z, args):
    """Replace outliers before smoothing. Returns (series, mask_of_changed).

    Order matters: a spike smoothed first is not removed, only spread over the
    filter's width, so the artefact gets wider instead of going away. Despiking
    first keeps the correction local.

    hampel    rolling median +/- k * MAD. Local, so a trending series is not
              mistaken for a field of outliers — this is the one to use unless
              you know the series is stationary.
    zscore    global mean +/- k * std. Simple, but on a drifting series it flags
              whole excursions rather than spikes.
    quantile  outside the [q, 1-q] quantiles, globally. Distribution-free, and
              always removes a fixed fraction whether or not anything is wrong.
    """
    m = args.outlier_method
    if m == 'none' or not m:
        return z.copy(), np.zeros(len(z), bool)
    causal = args.smooth_causal
    k = args.outlier_threshold

    if m == 'hampel':
        med = _rolling(z, args.outlier_window, np.median, causal)
        mad = _rolling(np.abs(z - med), args.outlier_window, np.median, causal)
        # 1.4826 makes MAD an estimator of sigma for gaussian noise, so the
        # threshold means the same thing here as it does for zscore.
        sigma = 1.4826 * mad
        bad = np.abs(z - med) > k * np.maximum(sigma, 1e-12)
        repl, lo, hi = med, med - k * sigma, med + k * sigma
    elif m == 'zscore':
        mu, sd = z.mean(), z.std()
        bad = np.abs(z - mu) > k * sd
        repl, lo, hi = np.full_like(z, mu), mu - k * sd, mu + k * sd
    else:                                        # quantile
        q = min(max(args.outlier_quantile, 0.0), 0.5)
        lo_v, hi_v = np.quantile(z, [q, 1 - q])
        bad = (z < lo_v) | (z > hi_v)
        repl = np.clip(z, lo_v, hi_v)
        lo, hi = np.full_like(z, lo_v), np.full_like(z, hi_v)

    out = z.copy()
    if not bad.any():
        return out, bad
    if args.outlier_action == 'clip':
        out[bad] = np.clip(z, lo, hi)[bad]
    elif args.outlier_action == 'interp':
        idx = np.arange(len(z))
        good = ~bad
        out[bad] = np.interp(idx[bad], idx[good], z[good]) if good.any() else repl[bad]
    else:                                        # median / local replacement
        out[bad] = np.asarray(repl)[bad]
    return out, bad


def smooth(z, args):
    """Low-pass the series. Width is in raw steps for every method."""
    w = args.smooth_window or 0
    if w <= 1:
        return z.copy()
    m = getattr(args, 'smooth_method', None) or args.smooth_kernel
    causal = args.smooth_causal

    if m in ('hann', 'boxcar'):
        return presmooth(z[:, None], w, m, causal)[:, 0]
    if m == 'median':
        # Keeps steps sharp instead of ramping them, which a linear filter cannot
        # do; the cost is that it is not linear, so it does not compose with the
        # pooling identities the coarse pipeline relies on.
        return _rolling(z, w, np.median, causal)
    if m == 'ema':
        a = args.smooth_alpha if args.smooth_alpha is not None else 2.0 / (w + 1.0)
        out = np.empty_like(z)
        acc = z[0]
        for i, v in enumerate(z):                # causal by construction
            acc = a * v + (1 - a) * acc
            out[i] = acc
        return out
    if m == 'savgol':
        from scipy.signal import savgol_filter
        ww = max(3, int(w) | 1)
        po = min(args.savgol_order, ww - 1)
        out = savgol_filter(z, ww, po, mode='nearest')
        if causal:
            # savgol is inherently centred; shifting by half a window is the
            # cheapest way to stop it reading the future, at the cost of a lag.
            out = np.concatenate([np.full(ww // 2, out[0]), out[:-(ww // 2)]])
        return out
    raise SystemExit(f'unknown --smooth_method {m!r}')


def preprocess(z, args):
    """despike -> smooth. The only transform between raw data and samples.

    Shared with generate_gapped.py so the history a forecast is launched from is
    built exactly the way training built it; every parameter is recorded in
    meta.json for that reason.
    """
    d, bad = despike(z, args)
    return smooth(d, args), bad


def smoothed(z, args):
    """Back-compat alias: the preprocessed series only."""
    return preprocess(z, args)[0]


def geometry(spans, args):
    """Gap, chunk count, and how much of the test span real history can cover."""
    L, H = args.seq_len, args.pred_len
    origin, end = spans[2][0], spans[2][1]
    n_test = end - origin
    gap = args.gap if args.gap > 0 else max(0, n_test - H)
    stride = args.gen_stride or H
    # Chunk k starts at origin + k*stride and needs history ending gap steps
    # earlier; real data requires k*stride <= gap.
    n_chunks = min(int(gap // stride) + 1, max(1, -(-(n_test - H) // stride) + 1))
    covered = min(n_test, (n_chunks - 1) * stride + H)
    # A final chunk flush with the end of test closes the tail the stride leaves,
    # and needs only n_test - H <= gap — the same condition --gap 0 solves for.
    if covered < n_test and n_test - H <= gap:
        n_chunks += 1
        covered = n_test
    return dict(gap=int(gap), stride=int(stride), n_test=int(n_test),
                origin=int(origin), n_chunks=int(n_chunks), covered=int(covered),
                span=L + gap + H)


def anchor_scale(x, args):
    """(c, s) for one history window: where it currently is, and how big it is.

    The target is stored as (y - c) / s, so the model is asked "relative to where
    I am now, what is the broad future shape?" rather than "what absolute value
    exists a month from now". c is taken from the *tail* of the history by
    default, since the most recent stretch is the best available statement of the
    current level; s uses MAD rather than std so a single spike in the history
    does not shrink every target that follows it.

    Measured caveat, worth stating because it is specific to the gap: at gap
    1,646 on ETTh1 c6 the history level correlates only 0.40 with the target
    level, and var(y - c) / var(y) = 2.07 — subtracting an anchor that weakly
    predicts the target ADDS variance. Anchoring is a clear win below a gap of
    ~700 (var ratio 0.63 at 768, 0.18 at 192) and a loss above it. --anchor none
    turns it off.
    """
    a = getattr(args, 'anchor', 'median_tail')
    w = max(1, getattr(args, 'anchor_window', 96))
    if a == 'none':
        c = 0.0
    elif a == 'mean':
        c = float(np.mean(x))
    elif a == 'median':
        c = float(np.median(x))
    elif a == 'last':
        c = float(x[-1])
    else:                                    # median_tail
        c = float(np.median(x[-w:]))

    sc = getattr(args, 'anchor_scale', 'mad')
    if sc == 'none':
        s_ = 1.0
    elif sc == 'std':
        s_ = float(np.std(x)) + 1e-8
    else:                                    # mad, scaled to estimate sigma
        s_ = 1.4826 * float(np.median(np.abs(x - np.median(x)))) + 1e-8
    return c, s_


def gapped_windows(s, spans, args, g):
    """Rows of [history | target], skipping the gap between them.

    Each row is stored ALREADY normalised by its own history: both halves are
    (v - c) / s with the same c and s. Formation-time rather than train-time,
    so that everything downstream — TSMixup especially — operates on the exact
    data the model will be shown.
    """
    L, H, gap = args.seq_len, args.pred_len, g['gap']
    origin = g['origin']
    span = L + gap + H
    if origin < span:
        raise SystemExit(
            f'one gapped sample spans seq_len + gap + pred_len = {L} + {gap} + {H} '
            f'= {span:,} raw steps, but train+val is only {origin:,}. Lower --gap '
            f'(covering less of the test span), --seq_len or --pred_len.')
    idx = np.arange(0, origin - span + 1, args.sample_stride)
    rows = np.empty((len(idx), L + H))
    cs = np.empty((len(idx), 2))
    for r, i in enumerate(idx):
        x = s[i:i + L]
        y = s[i + L + gap:i + L + gap + H]
        c, sc = anchor_scale(x, args)
        rows[r] = np.concatenate([(x - c) / sc, (y - c) / sc])
        cs[r] = (c, sc)
    return rows, idx, cs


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
    p.add_argument('--gap', type=int, default=0,
                   help='Invisible steps between history and target. 0 (default) '
                        'uses test_len - pred_len, the smallest gap that lets real '
                        'history cover the whole test span.')
    p.add_argument('--gen_stride', type=int, default=0,
                   help='Raw steps between test chunks at generation time; '
                        '0 means pred_len (non-overlapping tiling). Only affects '
                        'the reported coverage here.')
    p.add_argument('--train_range', type=float, nargs=2, default=None)
    p.add_argument('--val_range', type=float, nargs=2, default=None)
    p.add_argument('--test_range', type=float, nargs=2, default=None)
    p.add_argument('--train_on', type=str, default='train+val')
    g = p.add_argument_group('outlier removal (applied BEFORE smoothing)')
    g.add_argument('--outlier_method', default='none',
                   choices=['none', 'hampel', 'zscore', 'quantile'],
                   help='hampel is local (rolling median +/- k*MAD) and is the '
                        'safe default for a drifting series; zscore and quantile '
                        'are global.')
    g.add_argument('--outlier_window', type=int, default=25,
                   help='Rolling width for hampel, in raw steps.')
    g.add_argument('--outlier_threshold', type=float, default=3.0,
                   help='k, in robust sigmas (MAD is scaled by 1.4826 so this '
                        'means the same as it would for a z-score).')
    g.add_argument('--outlier_quantile', type=float, default=0.001,
                   help='For --outlier_method quantile: clip outside [q, 1-q].')
    g.add_argument('--outlier_action', default='median',
                   choices=['median', 'clip', 'interp'],
                   help='median replaces with the local estimate, clip pulls to '
                        'the threshold, interp bridges linearly from the '
                        'neighbours that survived.')
    p.add_argument('--smooth_window', type=int, default=0,
                   help='Low-pass width in raw steps, for every method. 0 = off.')
    p.add_argument('--smooth_method', default=None,
                   choices=['hann', 'boxcar', 'median', 'ema', 'savgol'],
                   help='hann (default) is the general-purpose linear low-pass; '
                        'median keeps steps sharp; ema is causal by construction '
                        'and cheap; savgol preserves peak height and curvature '
                        'better than any moving average at the same width.')
    p.add_argument('--smooth_alpha', type=float, default=None,
                   help='EMA coefficient; default 2/(window+1).')
    p.add_argument('--savgol_order', type=int, default=2,
                   help='Polynomial order for --smooth_method savgol.')
    p.add_argument('--smooth_kernel', type=str, default='hann',
                   choices=['hann', 'boxcar'],
                   help='Kernel for hann/boxcar; superseded by --smooth_method.')
    p.add_argument('--smooth_causal', action='store_true',
                   help='Trailing filter, so no point is smoothed using its own '
                        'future. Required if you want the generation-time history '
                        'to be built the same way training built it.')
    p.add_argument('--sample_stride', type=int, default=1)
    a = p.add_argument_group('relative target: store (v - c(x)) / s(x)')
    a.add_argument('--anchor', default='median_tail',
                   choices=['none', 'mean', 'median', 'median_tail', 'last'],
                   help='c(x), the level the sample is expressed relative to. '
                        'median_tail (default) uses the last --anchor_window '
                        'steps, the most recent statement of where the series is.')
    a.add_argument('--anchor_window', type=int, default=96,
                   help='Tail length for --anchor median_tail, in raw steps.')
    a.add_argument('--anchor_scale', default='mad', choices=['none', 'mad', 'std'],
                   help='s(x). mad is 1.4826*MAD, robust to a spike in the '
                        'history; std is the plain deviation.')
    p.add_argument('--n_tsmixup', type=int, default=5000)
    p.add_argument('--mixup_max_k', type=int, default=3)
    p.add_argument('--mixup_alpha', type=float, default=1.5)
    p.add_argument('--n_kernelsynth', type=int, default=0)
    p.add_argument('--max_kernels', type=int, default=5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out_dir', type=str, required=True)
    args = p.parse_args()

    z, spans, chan_name, _, scaler = load_channel(args)
    L, H = args.seq_len, args.pred_len
    s, bad = preprocess(z, args)
    g = geometry(spans, args)

    print(f'{args.data[0]}  channel {args.channel} ({chan_name})  {len(z):,} steps',
          flush=True)
    for lab, (a, b) in zip(SPLITS, spans):
        print(f'  {lab:5s} raw [{a:>7,}, {b:>7,})  {b - a:>7,} steps', flush=True)
    if args.outlier_method != 'none':
        print(f'\noutliers: {args.outlier_method} '
              f'(k={args.outlier_threshold:g}'
              + (f', window {args.outlier_window}' if args.outlier_method == 'hampel'
                 else '') + f') -> {args.outlier_action}', flush=True)
        print(f'  {bad.sum():,} of {len(z):,} points changed ({bad.mean():.3%})',
              flush=True)
        if bad.mean() > 0.05:
            print('  ! over 5% of the series was rewritten — that is a filter '
                  'reshaping the data, not outlier removal. Raise '
                  '--outlier_threshold or use a local method.', flush=True)
    else:
        print('\noutliers: none', flush=True)
    meth = args.smooth_method or args.smooth_kernel
    sm = ('none' if (args.smooth_window or 0) <= 1 else
          ('causal ' if args.smooth_causal else 'centred ')
          + f'{meth} {args.smooth_window}')
    print(f'smoothing: {sm}', flush=True)
    print(f'gap: {g["gap"]:,} steps'
          + ('  (auto = test_len - pred_len)' if args.gap <= 0 else ''), flush=True)
    print(f'  one sample spans seq_len + gap + pred_len = {L} + {g["gap"]} + {H} '
          f'= {g["span"]:,} raw steps', flush=True)
    print(f'  the last chunk forecasts {g["gap"] + H:,} steps ahead of its history',
          flush=True)
    print(f'  test coverage: {g["n_chunks"]} chunk(s) of {H} at stride {g["stride"]} '
          f'-> {g["covered"]:,} of {g["n_test"]:,} raw test steps', flush=True)
    if g['covered'] < g['n_test']:
        need = g['n_test'] - H
        print(f'  ! that leaves {g["n_test"] - g["covered"]:,} steps of test '
              f'unreachable from real history: chunk k needs k*stride <= gap. '
              f'--gap {need} covers all of it, at the cost of forecasting '
              f'{need + H:,} steps ahead of the last chunk\'s history.', flush=True)

    real, idx, cs = gapped_windows(s, spans, args, g)
    normed = args.anchor != 'none' or args.anchor_scale != 'none'
    print(f'\nreal samples : {len(real):,}  at stride {args.sample_stride}'
          f'  (rows are {L} + {H} = {L + H} columns; the gap is not stored)',
          flush=True)
    if normed:
        aw = f'(last {args.anchor_window})' if args.anchor == 'median_tail' else ''
        print(f'  stored as (v - c) / s   c = {args.anchor}{aw}   '
              f's = {args.anchor_scale}', flush=True)
        print(f'  c spans [{cs[:, 0].min():.3f}, {cs[:, 0].max():.3f}]   '
              f's spans [{cs[:, 1].min():.3f}, {cs[:, 1].max():.3f}]', flush=True)
        tl = real[:, L:].mean(1)
        print(f'  target level after normalising: mean {tl.mean():+.3f}  '
              f'std {tl.std():.3f}   (0 +/- 1 would be a perfectly stationary task)',
              flush=True)
    if len(real) < 2 * args.mixup_max_k:
        print(f'  ! only {len(real):,} real windows — mixtures will redraw the same '
              f'few and add little. Lower --gap or --seq_len.', flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    paths = {'real': write_csv(os.path.join(args.out_dir, 'real.csv'), real, 'real')}

    if args.n_tsmixup > 0:
        # rescale=False when the pool is already normalised: mixing the FINAL
        # training data is the point, and a second per-row rescale would put the
        # mixtures on a different scale from the rows they should resemble.
        mx, ks_used = tsmixup(real, args.n_tsmixup, args.mixup_max_k,
                              args.mixup_alpha, args.seed + 1,
                              rescale=not normed)
        paths['tsmixup'] = write_csv(
            os.path.join(args.out_dir, 'tsmixup.csv'), mx, 'mix')
        print(f'  tsmixup drew from the final training rows'
              + (' (no re-scaling, they are already normalised)' if normed
                 else ' (mean-scaled per component)'), flush=True)
        print(f'  spread  real {real.std():.4f}  vs mixup {mx.std():.4f}   '
              f'level  real {real.mean():+.4f}  vs mixup {mx.mean():+.4f}',
              flush=True)
        print(f'tsmixup      : {len(mx):,}  ('
              + ', '.join(f'k={k}: {int((ks_used == k).sum()):,}'
                          for k in range(1, args.mixup_max_k + 1)) + ')', flush=True)
    if args.n_kernelsynth > 0:
        ks = kernelsynth(args.n_kernelsynth, L + H, args.max_kernels, args.seed)
        paths['kernelsynth'] = write_csv(
            os.path.join(args.out_dir, 'kernelsynth.csv'), ks, 'ks')
        print(f'kernelsynth  : {len(ks):,}', flush=True)

    meta = {'kind': 'gapped', 'dataset': args.data[0], 'channel': args.channel,
            'channel_name': chan_name, 'n': int(len(z)),
            'spans': {k: [int(a), int(b)] for k, (a, b) in zip(SPLITS, spans)},
            'seq_len': L, 'pred_len': H, 'sample_len': L + H,
            'gap': g['gap'], 'gen_stride': g['stride'], 'n_chunks': g['n_chunks'],
            'covered': g['covered'], 'first_window_start': int(idx[0]),
            'last_window_start': int(idx[-1]),
            'counts': {k: int(sum(1 for _ in open(v)) - 1) for k, v in paths.items()},
            'settings': {k: getattr(args, k) for k in
                         ('smooth_window', 'smooth_kernel', 'smooth_method',
                          'smooth_alpha', 'savgol_order', 'smooth_causal',
                          'outlier_method', 'outlier_window', 'outlier_threshold',
                          'outlier_quantile', 'outlier_action',
                          'sample_stride', 'mixup_max_k', 'mixup_alpha',
                          'max_kernels', 'seed', 'train_on',
                          'anchor', 'anchor_window', 'anchor_scale')},
            'normalized': bool(normed),
            'outliers_changed': int(bad.sum()),
            'scaler': {'mean': float(scaler.mean_[args.channel]),
                       'std': float(np.sqrt(scaler.var_[args.channel]))}}
    with open(os.path.join(args.out_dir, 'meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=2)

    print(f'\n-> {args.out_dir}', flush=True)
    for k, v in paths.items():
        print(f'   {k:<12} {meta["counts"][k]:>7,} rows x {L + H} cols', flush=True)
    print('   meta.json', flush=True)
    print(f'\nNext:\n  python visualize_samples.py --dir {args.out_dir}\n'
          f'  python train_samples.py --dir {args.out_dir} --sources real tsmixup '
          f'--sample_norm none '
          f'--train_epochs 200 --checkpoints ./runs/gapped_{args.data[0]}_c{args.channel}\n'
          f'  python generate_gapped.py --dir {args.out_dir} '
          f'--checkpoints ./runs/gapped_{args.data[0]}_c{args.channel} --ckpt best_e200',
          flush=True)


if __name__ == '__main__':
    main()
