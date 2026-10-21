#!/usr/bin/env python3
"""Find the training windows most like the validation slice, and show where they are.

Given a train span and a val span, every candidate training window is scored by
how well it fits the *distribution* of the validation windows. The top-k are then
drawn on the full series — both their input span and the future they predict — so
you can see whether the data that resembles validation is concentrated in one era
or spread across training.

Why this and not just the aggregate distance
--------------------------------------------
`measure_split_distance.py` answers "how far apart are these two spans". This
answers "*which parts* of training carry the resemblance". Those are different
questions, and the second is the one that matters for targeted selection: if the
val-like training data all sits in one three-week stretch, then a selection method
that works is really just rediscovering that stretch, and a much simpler recency
or retrieval rule would do the same job. If instead it is spread throughout, the
resemblance is about window *shape* rather than position, which is a far more
interesting thing for a gradient-based method to be exploiting.

Scoring (all oriented so higher = more like validation)
-------------------------------------------------------
    kernel    mean RBF similarity to every validation window, median-heuristic
              bandwidth. This is exactly the cross-term each candidate
              contributes to MMD(train, val), so the ranking is consistent with
              the aggregate number the other script reports. Default.
    knn       negative mean distance to the k nearest validation windows. Better
              when validation is multi-modal — a candidate near one mode scores
              well even if far from the rest.
    centroid  negative distance to the validation mean. Cheapest, but blind to
              validation's spread; a window can sit near the centroid in a
              direction validation never occupies.

Representations are shared with `measure_split_distance.py`: `raw` (level and
scale dominate), `revin` (per-window normalised — what the model actually sees),
`stats` (level, spread, trend, autocorrelation, spectral bands).

Note `--repr revin` and the scale-blindness that comes with it: two windows with
identical shape but different amplitude are *the same window* under revin, which
is the right notion of similarity if you care what the backbone sees, and the
wrong one if you care about the raw series. Look at both.

Usage
-----
    python find_similar_slices.py --data electricity --dataset_path ../local_data \
        --univariate --channels 5 \
        --train_range 0 0.54 --val_range 0.54 0.64 --test_range 0.9 1.0

    python find_similar_slices.py --data ETTh1 --dataset_path ../local_data \
        --channels 6 --univariate --repr revin --score knn --top_k 30
"""

import sys
import os
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from data_provider.dataset import (
    _download_dataset, _WIDE_FORMAT_PREFIXES, resolve_split_borders,
    add_range_args, CACHE_DIR,
)
from measure_split_distance import REPS, _pd2

SPLIT_STYLE = {'train': '#4C72B0', 'val': '#DD8452', 'test': '#55A868'}
HIT_IN, HIT_FUT = '#C44E52', '#8172B3'          # input span, predicted future


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_series(args):
    """(values [n, C], channel names, x-axis)."""
    name = args.data[0]
    if any(name.lower().startswith(p) for p in _WIDE_FORMAT_PREFIXES):
        raise SystemExit(
            f'{name} is a wide-format file (one series per row) and has no shared '
            'time axis to draw. Use a long-format dataset.')
    df = _download_dataset(name, args.cache_dir, args.dataset_path)
    date_col = 'date' if 'date' in df.columns else df.columns[0]
    cols = [c for c in df.columns if c != date_col]
    if args.features == 'S':
        cols = [args.target] if args.target in df.columns else [cols[-1]]
    V = df[cols].to_numpy(dtype=np.float64)
    try:
        x = pd.to_datetime(df[date_col])
        x = None if x.isna().any() else x.to_numpy()
    except Exception:
        x = None
    return V, cols, x


def smooth_series(Z, w, method):
    """Smooth every channel before slicing, so matching sees the pattern not the noise.

    High-frequency jitter enters every distance term at full weight — most
    heavily d_trend and d_tail, which are built from first differences and so
    amplify it. Smoothing first often makes retrieval markedly cleaner, at the
    cost of blurring genuinely sharp events.

    method:
      mean    centred moving average — the usual choice.
      median  centred rolling median; ignores isolated spikes instead of
              smearing them across the window, which matters when the series has
              sensor glitches rather than gaussian noise.
      ewm     exponentially weighted, and the only *causal* option here — it uses
              no future values. Centred smoothing is fine for describing a
              historical slice, but if you ever repurpose this for online
              retrieval the centred variants would be peeking.

    Edges use a shrinking window (min_periods=1) rather than padding, so the
    series keeps its length and no artificial values are invented.
    """
    if not w or w <= 1:
        return Z
    df = pd.DataFrame(Z)
    if method == 'median':
        out = df.rolling(w, center=True, min_periods=1).median()
    elif method == 'ewm':
        out = df.ewm(span=w, adjust=False).mean()
    else:
        out = df.rolling(w, center=True, min_periods=1).mean()
    return out.to_numpy()


def candidates(Z, b1, b2, args, chan_ids, L, reserve_future=0):
    """Slices of length L inside [b1, b2) as (starts, channels, W[N, L, 1 or C]).

    `reserve_future` keeps that many steps free after each slice, so a marked
    training slice always has a genuine future *inside* the training span rather
    than one that spills across the border into validation.

    Under --univariate each (slice, channel) pair is its own candidate, exactly
    as UnivariateTSFMDataset treats windows, so the ranking is over the same kind
    of object the model trains on — just at whatever length you choose.
    """
    span = b2 - b1 - L - reserve_future + 1
    if span <= 0:
        return None, None, None
    starts = np.arange(b1, b1 + span, max(1, args.stride))
    if len(starts) > args.max_candidates:
        starts = starts[np.linspace(0, len(starts) - 1, args.max_candidates).astype(int)]

    if args.univariate:
        S, C, Wl = [], [], []
        for c in range(Z.shape[1]):
            for s in starts:
                S.append(s); C.append(chan_ids[c])
                Wl.append(Z[s:s + L, c:c + 1])
        return np.array(S), np.array(C), np.stack(Wl)
    W = np.stack([Z[s:s + L] for s in starts])
    return starts, np.full(len(starts), -1), W


# ---------------------------------------------------------------------------
# Scoring — every variant returns "higher = more like validation"
# ---------------------------------------------------------------------------

def rep_shape_mag(W, alpha=1.0, eps=1e-5):
    """Shape *and* magnitude, with an explicit balance between them.

    `revin` throws magnitude away — it divides each slice by its own std, so every
    slice lands on a sphere of radius sqrt(L) and only the angle (the shape)
    survives. `raw` keeps magnitude but is dominated by it: a one-sigma level
    offset swamps any amount of shape disagreement.

    This keeps both as separate blocks:

        [  z  |  alpha * w * (level, log scale)  ]

    where z is the revin shape and the magnitude features are standardised across
    the pooled candidate set, then scaled by `w = sqrt(dim(z) / dim(mag))` so that
    at alpha = 1 the two blocks carry *equal squared norm* — neither can drown the
    other by dimension count alone. alpha = 0 reduces exactly to revin; large
    alpha reduces to matching on level and scale alone.

    log is used for the scale so that a doubling counts the same whether it is
    2->4 or 200->400, which is the right notion for a multiplicative quantity.

    Because the standardisation is over the pooled set, this must be computed on
    train and val together — which is why `run` concatenates before representing.
    """
    N, L, C = W.shape
    m = W.mean(axis=1)                                    # [N, C] level
    s = np.sqrt(W.var(axis=1) + eps)                      # [N, C] scale
    z = ((W - m[:, None, :]) / s[:, None, :]).reshape(N, -1)

    mag = np.concatenate([m, np.log(s + eps)], axis=1)    # [N, 2C]
    sd = mag.std(0)
    mag = (mag - mag.mean(0)) / np.where(sd > 0, sd, 1.0)
    mag = mag * (alpha * np.sqrt(z.shape[1] / max(mag.shape[1], 1)))
    return np.concatenate([z, mag], axis=1)


def score(T, Vs, how, knn):
    if how == 'centroid':
        return -np.linalg.norm(T - Vs.mean(0), axis=1)
    D = _pd2(T, Vs)
    if how == 'knn':
        k = min(knn, D.shape[1])
        return -np.sqrt(np.sort(D, axis=1)[:, :k]).mean(axis=1)
    gamma = 1.0 / max(np.median(D), 1e-12)       # median heuristic, as in MMD
    return np.exp(-gamma * D).mean(axis=1)


def four_component_distance(tr_W, va_W, args):
    """Combined raw / shape / trend / tail distance from each train slice to val.

    The four components are defined in `retrieve_analogues.py`; here each train
    slice is compared against *every* validation slice and the results averaged,
    so the score measures fit to the validation distribution rather than to one
    arbitrary window of it.

    Unlike the embedding path, this is a genuine distance rather than a vector
    representation — the components are computed pairwise and standardised across
    candidates before combining, because d_raw and d_shape live on scales that
    differ by an order of magnitude and a plain weighted sum would be d_raw plus
    rounding noise.

    Returns d_total per train slice (lower = more like validation).
    """
    from retrieve_analogues import components, robust_scale

    C = tr_W.shape[2]
    omega = np.full(C, 1.0 / C)
    acc = {k: np.zeros(len(tr_W)) for k in ('raw', 'shape', 'trend', 'tail')}
    for j in range(len(va_W)):
        c = components(va_W[j], tr_W, args.tail_len)
        for k in acc:
            acc[k] += (c[k] * omega[None, :]).sum(axis=1)
    for k in acc:
        acc[k] /= max(1, len(va_W))

    lam = {'raw': args.lambda_raw, 'shape': args.lambda_shape,
           'trend': args.lambda_trend, 'tail': args.lambda_tail}
    tot = sum(lam.values())
    lam = {k: v / tot for k, v in lam.items()}
    scaled = {k: robust_scale(acc[k], args.scale) for k in acc}
    print('    components (mean over val slices): '
          + '  '.join(f'{k}={acc[k].mean():.3f}' for k in acc))
    return sum(lam[k] * scaled[k] for k in lam)


def pick_disjoint(starts, scores, k, min_gap):
    """Greedy top-k under a no-overlap constraint, best score first.

    A plain top-k is misleading whenever the stride is smaller than the slice:
    the highest-scoring slice and its neighbour one stride away share almost all
    their data, so "the top 20" can really be three distinct places padded out
    with near-duplicates. Suppressing anything within `min_gap` of an already
    chosen start makes each hit an independent piece of evidence.

    Returns positions into `starts`, ordered by score.
    """
    kept = []
    for i in np.argsort(-scores):
        if all(abs(starts[i] - starts[j]) >= min_gap for j in kept):
            kept.append(i)
            if len(kept) >= k:
                break
    return np.array(kept, dtype=int)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def draw(args, V, cols, xs, spans, sel_by_chan, scores_by_chan, chan_ids,
         V_smooth=None):
    n_ch = len(chan_ids)
    rows = n_ch * 2
    fig, axes = plt.subplots(rows, 1, figsize=(args.width, args.height * rows),
                             squeeze=False, sharex=True)
    axes = [a[0] for a in axes]
    last = len(xs) - 1

    for j, ci in enumerate(chan_ids):
        y = V[:, j]
        ax = axes[2 * j]
        # Raw series faded when smoothing is on, with the smoothed curve — what
        # the matcher actually compared — drawn over it.
        ax.plot(xs, y, lw=0.6, color='0.45',
                alpha=0.35 if V_smooth is not None else 0.9, zorder=2)
        if V_smooth is not None:
            ax.plot(xs, V_smooth[:, j], lw=1.1, color='0.15', zorder=2,
                    label=f'smoothed ({args.smooth_method} {args.smooth})')

        for k, (a, b) in spans.items():
            ax.axvspan(xs[min(a, last)], xs[min(b, last)], color=SPLIT_STYLE[k],
                       alpha=0.08, lw=0, zorder=0)
        for k in ('val', 'test'):
            ax.axvline(xs[min(spans[k][0], last)], color='0.35', ls='--', lw=1.0)

        # top-k hits: the matched slice and the future that follows it
        for s in sel_by_chan[ci]:
            ax.axvspan(xs[s], xs[min(s + args.slice_len, last)],
                       color=HIT_IN, alpha=0.45, lw=0, zorder=3)
            ax.axvspan(xs[min(s + args.slice_len, last)],
                       xs[min(s + args.slice_len + args.future_len, last)],
                       color=HIT_FUT, alpha=0.35, lw=0, zorder=3)
        ax.set_ylabel(cols[ci], fontsize=10)
        ax.grid(alpha=0.25)
        ax.set_xlim(xs[0], xs[last])
        ax.margins(x=0)
        if j == 0:
            from matplotlib.patches import Patch
            ax.legend(handles=[
                Patch(color=HIT_IN, alpha=.45, label=f'top-{args.top_k} matched slice'),
                Patch(color=HIT_FUT, alpha=.35, label='the future that follows it'),
                Patch(color=SPLIT_STYLE['val'], alpha=.3, label='val (the target)'),
            ], fontsize=8, loc='upper left', ncol=3)

        ax2 = axes[2 * j + 1]
        st, sc = scores_by_chan[ci]
        ax2.plot(xs[st], sc, lw=0.9, color='#4C72B0')
        if len(sel_by_chan[ci]):
            m = np.isin(st, sel_by_chan[ci])
            ax2.scatter(xs[st[m]], sc[m], s=18, color=HIT_IN, zorder=3)
        ax2.set_ylabel('similarity\nto val', fontsize=9)
        ax2.grid(alpha=0.25)
        ax2.set_xlim(xs[0], xs[last])
        ax2.margins(x=0)

    if isinstance(xs[0], np.datetime64):
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        fig.autofmt_xdate()
    axes[-1].set_xlabel('date' if isinstance(xs[0], np.datetime64) else 'timestep',
                        fontsize=10)
    fig.suptitle(
        f'{args.data[0]} — training windows most like the val slice '
        f'({args.repr}, {args.score}, top {args.top_k})',
        fontsize=12, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.98])

    out = args.out or os.path.join(
        args.out_dir,
        f'similar_{args.data[0]}_{"-".join(cols[c] for c in chan_ids)}'
        f'_{args.repr}_{args.score}.png')
    os.makedirs(os.path.dirname(os.path.abspath(out)) or '.', exist_ok=True)
    plt.savefig(out, dpi=args.dpi, bbox_inches='tight')
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run(args):
    V_all, all_cols, xdate = load_series(args)
    n = len(V_all)
    chan_ids = args.channels if args.channels else list(range(len(all_cols)))
    bad = [c for c in chan_ids if not 0 <= c < len(all_cols)]
    if bad:
        raise SystemExit(f'--channels {bad} out of range 0..{len(all_cols) - 1} '
                         f'({", ".join(all_cols)})')
    V = V_all[:, chan_ids]

    b1s, b2s = resolve_split_borders(n, args.seq_len, args.pred_len,
                                     args.train_range, args.val_range,
                                     args.test_range, name=args.data[0])
    spans = {k: (b1s[i] + (args.seq_len if i else 0), b2s[i])
             for i, k in enumerate(('train', 'val', 'test'))}

    # Series-level normalisation, before any slicing.
    #
    # Note this is a *no-op* under --repr revin: revin re-centres and re-scales
    # each slice by its own statistics, and a global affine map cancels exactly
    # out of that. It bites under --repr raw (fully) and --repr stats (partly —
    # level, spread and slope move; autocorrelation and spectral fractions are
    # already scale-free).
    if args.normalize == 'none':
        Z = V
    else:
        ref = V[b1s[0]:b2s[0]] if args.normalize == 'train' else V
        Z = (V - ref.mean(0)) / np.where(ref.std(0) > 0, ref.std(0), 1.0)

    print(f'{args.data[0]}: {n:,} steps, channels {[all_cols[c] for c in chan_ids]}')
    for k, (a, b) in spans.items():
        print(f'  {k:<5} [{a:>7,},{b:>7,})  {b - a:>8,} steps')

    # Slice length: half the validation span by default, so the comparison unit
    # is regime-scale rather than the model's 96-step input window.
    val_len = spans['val'][1] - spans['val'][0]
    if args.slice_len is None:
        args.slice_len = max(2, val_len // 2)
        auto_L = ' (auto: half the val span)'
    else:
        auto_L = ''
    if args.future_len is None:
        args.future_len = args.pred_len
    if args.stride is None:
        args.stride = max(1, args.slice_len // 8)
        auto_S = ' (auto: slice_len/8)'
    else:
        auto_S = ''
    if args.slice_len > val_len:
        raise SystemExit(
            f'--slice_len {args.slice_len} exceeds the val span ({val_len} steps); '
            'there would be no validation slice to compare against.')
    min_gap = args.min_gap if args.min_gap is not None else args.slice_len
    print(f'  slice_len={args.slice_len:,}{auto_L}   future_len={args.future_len:,}'
          f'   stride={args.stride:,}{auto_S}')
    print(f'  normalize={args.normalize}'
          + ('  (no effect under --repr revin)' if args.repr == 'revin' else '')
          + ('   selection: overlapping allowed' if args.allow_overlap
             else f'   selection: disjoint, min_gap={min_gap:,}'))

    if args.smooth and args.smooth > 1:
        if args.smooth >= args.slice_len // 2:
            print(f'  ! --smooth {args.smooth} is large relative to slice_len '
                  f'{args.slice_len}; slices may be flattened to near-constant, '
                  'which makes the shape and trend terms meaningless.')
        Zs = smooth_series(Z, args.smooth, args.smooth_method)
        print(f'  smoothing: {args.smooth_method}, window {args.smooth} '
              '(scoring only — the plot still shows the raw series)')
    else:
        Zs = Z

    # Train slices reserve room for their future; val slices need only themselves.
    tr_s, tr_c, tr_W = candidates(Zs, b1s[0], b2s[0], args, chan_ids,
                                  args.slice_len, reserve_future=args.future_len)
    va_s, va_c, va_W = candidates(Zs, b1s[1], b2s[1], args, chan_ids, args.slice_len)
    if tr_W is None or va_W is None:
        raise SystemExit(
            f'train or val span is too short for a {args.slice_len}-step slice'
            f'{" plus a " + str(args.future_len) + "-step future" if tr_W is None else ""}.')
    print(f'  candidates: {len(tr_W):,} train slices vs {len(va_W):,} val slices')

    if args.distance == 'four_comp':
        va_use = (va_W if len(va_W) <= args.val_sample else
                  va_W[np.linspace(0, len(va_W) - 1, args.val_sample).astype(int)])
        sc = -four_component_distance(tr_W, va_use, args)      # higher = closer
    else:
        # Represent train and val jointly. raw/revin/stats are per-slice so this
        # is equivalent to doing them separately; shape_mag needs it, because its
        # magnitude features are standardised over the pooled set and would
        # otherwise be centred differently on each side.
        if args.repr == 'shape_mag':
            allR = rep_shape_mag(np.concatenate([tr_W, va_W]), alpha=args.mag_weight)
        else:
            allR = REPS[args.repr](np.concatenate([tr_W, va_W]))
        Tr, Va = allR[:len(tr_W)], allR[len(tr_W):]
        if len(Va) > args.val_sample:
            Va = Va[np.linspace(0, len(Va) - 1, args.val_sample).astype(int)]
        sc = score(Tr, Va, args.score, args.knn)

    sel_by_chan, scores_by_chan, records = {}, {}, []
    # Under --univariate each channel is ranked separately, because each
    # (slice, channel) pair is its own candidate. Without it a slice spans every
    # channel at once, so there is a single ranking — drawn on all the panels,
    # but selected and recorded once.
    groups = ([(ci, tr_c == ci) for ci in chan_ids] if args.univariate
              else [(None, np.ones(len(tr_s), bool))])

    for gid, m in groups:
        s_i, sc_i = tr_s[m], sc[m]
        if args.allow_overlap:
            order = np.argsort(-sc_i)[:args.top_k]
        else:
            order = pick_disjoint(s_i, sc_i, args.top_k, min_gap)
        sel = np.sort(s_i[order])
        for ci in ([gid] if gid is not None else chan_ids):
            sel_by_chan[ci] = sel
            scores_by_chan[ci] = (s_i, sc_i)
        label = (f'channel {all_cols[gid]}' if gid is not None
                 else f'all {len(chan_ids)} channels jointly')
        short = ('' if len(sel) >= args.top_k else
                 f'  (only {len(sel)} fit without overlap)')
        print(f'\n  {label}: top {len(sel)} of {len(s_i):,} slices'
              f'   score range [{sc_i.min():.4f}, {sc_i.max():.4f}]{short}')
        print(f'    {"start":>8} {"slice span":>21} {"future span":>21} {"score":>9}')
        for s in s_i[order][:min(args.print_k, len(order))]:
            k_ = int(np.where(s_i == s)[0][0])
            print(f'    {s:>8,} [{s:>7,},{s + args.slice_len:>7,}) '
                  f'[{s + args.slice_len:>7,},'
                  f'{s + args.slice_len + args.future_len:>7,})'
                  f' {sc_i[k_]:>9.4f}')
            records.append({'channel': all_cols[gid] if gid is not None else 'all',
                            'start': int(s),
                            'slice_end': int(s + args.slice_len),
                            'future_end': int(s + args.slice_len + args.future_len),
                            'score': float(sc_i[k_])})
        # where do the hits live inside the train span?
        frac = (sel - spans['train'][0]) / max(1, spans['train'][1] - spans['train'][0])
        print(f'    position within train span: median {np.median(frac):.2f}, '
              f'IQR [{np.percentile(frac, 25):.2f}, {np.percentile(frac, 75):.2f}]'
              f'   (0 = oldest, 1 = just before val)')

    xs = xdate if xdate is not None else np.arange(n)
    V_sm = (smooth_series(V, args.smooth, args.smooth_method)
            if args.smooth and args.smooth > 1 else None)
    out = draw(args, V, all_cols, xs, spans, sel_by_chan, scores_by_chan,
               chan_ids, V_smooth=V_sm)
    print(f'\nPlot saved -> {out}')

    if args.json:
        with open(args.json, 'w') as f:
            json.dump({'config': vars(args), 'spans': {k: list(v) for k, v in spans.items()},
                       'selected': records}, f, indent=2, default=str)
        print(f'Selection saved -> {args.json}')


def build_args():
    p = argparse.ArgumentParser(
        description='Locate the training windows most similar to the validation slice',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=str, nargs=1, default=['ETTh1'])
    p.add_argument('--dataset_path', type=str, default=None)
    p.add_argument('--cache_dir', type=str, default=CACHE_DIR)
    p.add_argument('--features', type=str, default='M')
    p.add_argument('--target', type=str, default='OT')
    p.add_argument('--univariate', action='store_true',
                   help='Treat each (window, channel) pair as its own candidate, as '
                        'UnivariateTSFMDataset does, so the ranking is over the same '
                        'objects the model trains on.')
    p.add_argument('--channels', type=int, nargs='+', default=None,
                   help='Channel indices to use (default: all).')
    p.add_argument('--seq_len', type=int, default=96)
    p.add_argument('--label_len', type=int, default=48)
    p.add_argument('--pred_len', type=int, default=96)
    add_range_args(p)
    p.add_argument('--smooth', type=int, default=0,
                   help='Smoothing window in timesteps, applied to every channel '
                        'before slicing. 0 (default) is off. Noise enters every '
                        'distance term at full weight and is amplified by the '
                        'difference-based ones, so smoothing often sharpens '
                        'retrieval — at the cost of blurring genuinely sharp events. '
                        'Affects scoring only; the plot still shows the raw series '
                        'with the smoothed curve drawn over it.')
    p.add_argument('--smooth_method', type=str, default='mean',
                   choices=['mean', 'median', 'ewm'],
                   help='mean = centred moving average; median = centred rolling '
                        'median, which ignores isolated spikes rather than smearing '
                        'them; ewm = exponentially weighted and the only causal '
                        'option (uses no future values).')
    p.add_argument('--distance', type=str, default='embed',
                   choices=['embed', 'four_comp'],
                   help='embed (default) builds a vector per slice (--repr) and '
                        'compares with --score. four_comp uses the explicit '
                        'raw + shape + trend + tail distance instead, each term '
                        'standardised across candidates and mixed by the --lambda_* '
                        'weights; --repr and --score are then ignored.')
    p.add_argument('--tail_len', type=int, default=24,
                   help='R for --distance four_comp: how many trailing steps define '
                        'the boundary state.')
    p.add_argument('--lambda_raw', type=float, default=0.30,
                   help='four_comp weight: same numerical regime (level, amplitude).')
    p.add_argument('--lambda_shape', type=float, default=0.30,
                   help='four_comp weight: same pattern, level/scale removed.')
    p.add_argument('--lambda_trend', type=float, default=0.20,
                   help='four_comp weight: changing in the same way (first differences).')
    p.add_argument('--lambda_tail', type=float, default=0.20,
                   help='four_comp weight: entering the future from the same state.')
    p.add_argument('--scale', type=str, default='median_iqr',
                   choices=['median_iqr', 'zscore'],
                   help='How four_comp puts its components on a common scale across '
                        'candidates. median_iqr resists the long tails these '
                        'distance distributions usually have.')
    p.add_argument('--repr', type=str, default='shape_mag',
                   choices=list(REPS) + ['shape_mag'],
                   help='shape_mag (default) = revin shape plus explicit level and '
                        'log-scale, balanced by --mag_weight, so both shape and '
                        'magnitude count; revin = shape only, magnitude-blind; '
                        'raw = level and scale dominate everything; '
                        'stats = interpretable summaries.')
    p.add_argument('--mag_weight', type=float, default=1.0,
                   help='alpha for --repr shape_mag. 1.0 gives the magnitude block '
                        'the same squared norm as the shape block; 0 reduces to pure '
                        'shape (revin); large values match on level and scale alone.')
    p.add_argument('--score', type=str, default='kernel',
                   choices=['kernel', 'knn', 'centroid'],
                   help='kernel (default) = mean RBF similarity to the val set, i.e. '
                        "this window's contribution to the MMD cross-term; "
                        'knn = negative mean distance to the k nearest val windows; '
                        'centroid = negative distance to the val mean.')
    p.add_argument('--knn', type=int, default=10, help='k for --score knn.')
    p.add_argument('--normalize', type=str, default='train',
                   choices=['train', 'global', 'none'],
                   help='Series-level normalisation applied before slicing. '
                        'train (default) fits a StandardScaler on the train span '
                        'only, matching dataset.py, so val/test keep whatever offset '
                        'the train statistics give them; global fits on the whole '
                        'series, removing that offset; none compares raw values. '
                        'Has no effect under --repr revin, which re-normalises every '
                        'slice anyway.')
    p.add_argument('--top_k', type=int, default=20,
                   help='How many training slices to mark, per channel.')
    p.add_argument('--allow_overlap', action='store_true',
                   help='Take a plain top-k instead of suppressing overlaps. Only '
                        'useful for seeing how peaked the score is; with a stride '
                        'below slice_len the hits will be near-duplicates.')
    p.add_argument('--min_gap', type=int, default=None,
                   help='Minimum distance between selected slice starts. Default: '
                        '--slice_len, i.e. the slices themselves are disjoint. Use '
                        'slice_len+future_len to make the slice+future blocks '
                        'disjoint too.')
    p.add_argument('--print_k', type=int, default=10,
                   help='How many to list in the table.')
    p.add_argument('--slice_len', type=int, default=None,
                   help='Length of a comparison slice, in timesteps. Default: half '
                        'the validation span, which makes the unit regime-scale '
                        "rather than the model's seq_len input window. Small values "
                        'ask "which short windows look alike"; large ones ask "which '
                        'stretch of training was in a similar regime".')
    p.add_argument('--future_len', type=int, default=None,
                   help='Length of the future span drawn after each matched slice. '
                        'Default: --pred_len, i.e. what the model would forecast. '
                        'Set it equal to --slice_len for a regime-scale view of what '
                        'followed.')
    p.add_argument('--stride', type=int, default=None,
                   help='Candidate slice stride. Default: slice_len/8. 1 scores every '
                        'slice; larger is faster and avoids marking dozens of '
                        'near-identical overlapping slices as separate hits.')
    p.add_argument('--max_candidates', type=int, default=4000)
    p.add_argument('--val_sample', type=int, default=1500,
                   help='Cap on validation windows used to define the target set.')
    p.add_argument('--out', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='./plots')
    p.add_argument('--json', type=str, default=None,
                   help='Also write the selected windows here.')
    p.add_argument('--width', type=float, default=15.0)
    p.add_argument('--height', type=float, default=2.6)
    p.add_argument('--dpi', type=int, default=140)
    return p.parse_args()


if __name__ == '__main__':
    run(build_args())
