#!/usr/bin/env python3
"""Retrieve historical analogues of a validation context, and their futures.

Given a query context (the last L steps of the validation span, held back so its
true future is known) this finds the K most similar historical contexts in the
training span and shows what happened *next* in each. No per-window
normalisation is applied to the level: absolute magnitude is treated as
information, not nuisance.

The distance
------------
Four components, each answering a different question, computed per channel and
then aggregated with channel weights w_c:

    d_raw    are they in the same numerical regime?
             (1/L)||V - C||^2 on channel-wise standardised values. The
             standardisation uses TRAIN statistics only and is applied once to
             the whole series — never per window, which would delete exactly the
             level and amplitude this term exists to measure.

    d_shape  do they trace the same pattern?
             (1/L)||Z(V) - Z(C)||^2 where Z standardises each window on its own,
             removing level and amplitude and leaving rises, falls, curvature.

    d_trend  are they changing in the same way?
             (1/(L-1))||Z(dV) - Z(dC)||^2 on first differences — acceleration,
             turning points, abrupt moves.

    d_tail   are they entering the future from the same boundary state?
             the same on the last R steps only. Two windows can share a
             hill-shaped pattern while one ends rising and the other ends
             falling; their continuations then differ completely. This is the
             component that most directly targets the future you want.

Combining
---------
The four live on very different scales (d_raw can reach 100 while d_shape is
bounded near 4), so a raw weighted sum would be d_raw plus noise regardless of
the weights. Each component is therefore standardised **across candidates**
before combining — by default with median/IQR, which does not let a handful of
pathological candidates set the scale the way mean/std would.

    d_total = 0.30 d_raw + 0.30 d_shape + 0.20 d_trend + 0.20 d_tail   (default)

`--mode two_stage` instead keeps the M nearest by d_raw and reranks those by the
shape/trend/tail terms: "find windows in a similar value regime, then among them
find the most similar dynamics". It cannot retrieve a good analogue that sits at
a different level, which the weighted sum can. `--mode both` runs the two and
reports how much their answers overlap.

Retrieval hygiene
-----------------
  * Candidates need their whole context *and* future inside the training span,
    plus `--gap` steps of clearance, so no retrieved future can touch the query.
  * Selected endpoints are kept `--min_sep` apart (default L+H, so context and
    future blocks are entirely disjoint). Without it, neighbours one stride
    apart are the same historical event counted K times.
  * `--max_lag Q` allows each candidate to shift by up to Q steps, choosing the
    shift that minimises d_shape. Small lags absorb phase jitter; full DTW is
    deliberately not offered, since matching windows that evolve at different
    *rates* is unsound when the timing of the future is what you care about.

Outputs
-------
Retrieved neighbours with their per-component distances and softmax weights; a
retrieval-confidence score (low = the history holds no genuine analogue, so the
retrieved futures should not be trusted); and a figure showing where the
analogues sit, their contexts overlaid on the query, and their futures overlaid
on the query's true future — which is the honest test of whether any of this
retrieval is predictive.

Usage
-----
    python retrieve_analogues.py --data electricity --dataset_path ../local_data \
        --channels 5 --train_range 0 0.54 --val_range 0.54 0.64 --test_range 0.9 1.0

    python retrieve_analogues.py --data ETTh1 --dataset_path ../local_data \
        --channels 6 --mode both --context_len 168 --horizon 24 --top_k 8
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

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from data_provider.dataset import (
    _download_dataset, _WIDE_FORMAT_PREFIXES, resolve_split_borders,
    add_range_args, CACHE_DIR,
)

EPS = 1e-8
COMPONENTS = ('raw', 'shape', 'trend', 'tail')


# ---------------------------------------------------------------------------
# Distance components
# ---------------------------------------------------------------------------

def zwin(X):
    """Standardise each window independently, along the time axis. X: [N, T, C]."""
    m = X.mean(axis=1, keepdims=True)
    s = X.std(axis=1, keepdims=True)
    return (X - m) / (s + EPS)


def components(Q, Cand, tail_len):
    """Per-channel distances between one query and every candidate.

    Q: [L, C] query context (already channel-wise standardised)
    Cand: [Ns, L, C] candidate contexts, same standardisation

    Returns {name: [Ns, C]}. Everything is a mean over the compared axis, so the
    components are per-element and independent of L — comparable across settings.
    """
    Qb = Q[None]
    dQ, dC = np.diff(Qb, axis=1), np.diff(Cand, axis=1)
    r = max(2, min(tail_len, dQ.shape[1] + 1)) - 1        # tail differences
    return {
        # No per-window normalisation here: level and amplitude are the point.
        'raw':   ((Cand - Qb) ** 2).mean(axis=1),
        'shape': ((zwin(Cand) - zwin(Qb)) ** 2).mean(axis=1),
        'trend': ((zwin(dC) - zwin(dQ)) ** 2).mean(axis=1),
        'tail':  ((zwin(dC[:, -r:]) - zwin(dQ[:, -r:])) ** 2).mean(axis=1),
    }


def aggregate_channels(per_ch, omega):
    """[Ns, C] -> [Ns] using channel weights that sum to 1."""
    return (per_ch * omega[None, :]).sum(axis=1)


def robust_scale(d, how):
    """Put a component on a common scale across candidates.

    median/IQR by default: distance distributions are routinely long-tailed, and
    with mean/std a few pathological candidates set the scale so every ordinary
    candidate is squashed into a narrow band.
    """
    if how == 'zscore':
        return (d - d.mean()) / (d.std() + EPS)
    q1, q3 = np.percentile(d, [25, 75])
    return (d - np.median(d)) / (q3 - q1 + EPS)


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------

def build_candidates(Z, lo, hi, L, H, stride, gap, limit):
    """Context endpoints s with [s-L, s) context and [s, s+H) future inside [lo, hi).

    `gap` extra steps of clearance are required after the future, so nothing
    retrieved can sit adjacent to the query span.
    """
    first, last = lo + L, hi - H - gap
    if last <= first:
        return None, None, None
    ends = np.arange(first, last + 1, max(1, stride))
    if len(ends) > limit:
        ends = ends[np.linspace(0, len(ends) - 1, limit).astype(int)]
    ctx = np.stack([Z[e - L:e] for e in ends])
    fut = np.stack([Z[e:e + H] for e in ends])
    return ends, ctx, fut


def pick_separated(ends, d, k, min_sep):
    """Greedy nearest-first selection under a minimum endpoint separation."""
    kept = []
    for i in np.argsort(d):
        if all(abs(ends[i] - ends[j]) >= min_sep for j in kept):
            kept.append(i)
            if len(kept) >= k:
                break
    return np.array(kept, dtype=int)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def all_components(Q, ends, Z, L, H, args, omega):
    """Aggregated per-candidate components, optionally with a small lag search.

    The lag that minimises d_shape is chosen per candidate — phase jitter is a
    shape phenomenon — and every component is then recomputed at that lag so the
    four describe the same alignment.
    """
    ctx = np.stack([Z[e - L:e] for e in ends])
    if args.max_lag <= 0:
        raw = components(Q, ctx, args.tail_len)
        return {k: aggregate_channels(v, omega) for k, v in raw.items()}, np.zeros(len(ends), int)

    lags = np.arange(-args.max_lag, args.max_lag + 1)
    best_shape = np.full(len(ends), np.inf)
    best_lag = np.zeros(len(ends), int)
    for q in lags:
        e = ends + q
        ok = (e - L >= 0) & (e + H <= len(Z))
        if not ok.any():
            continue
        c = np.stack([Z[x - L:x] for x in e[ok]])
        s = aggregate_channels(components(Q, c, args.tail_len)['shape'], omega)
        better = np.zeros(len(ends), bool)
        better[ok] = s < best_shape[ok]
        best_shape[better] = s[better[ok]]
        best_lag[better] = q
    shifted = ends + best_lag
    ctx = np.stack([Z[e - L:e] for e in shifted])
    raw = components(Q, ctx, args.tail_len)
    return {k: aggregate_channels(v, omega) for k, v in raw.items()}, best_lag


def combine(comp, lam, how):
    scaled = {k: robust_scale(v, how) for k, v in comp.items()}
    return sum(lam[k] * scaled[k] for k in COMPONENTS), scaled


def two_stage(comp, lam, how, M):
    """Broad raw filter, then rerank the survivors on dynamics."""
    keep = np.argsort(comp['raw'])[:min(M, len(comp['raw']))]
    sub = {k: v[keep] for k, v in comp.items()}
    # Rescale within the surviving pool, not the original one: after the raw
    # filter the survivors occupy a much narrower range, and reusing the global
    # scale would leave every reranking difference indistinguishable.
    scaled = {k: robust_scale(sub[k], how) for k in COMPONENTS}
    dyn = ('shape', 'trend', 'tail')
    tot = sum(lam[k] for k in dyn)
    d = sum((lam[k] / tot) * scaled[k] for k in dyn)
    full = np.full(len(comp['raw']), np.inf)
    full[keep] = d
    return full, keep


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def draw(args, Zplot, cols, chan_ids, spans, q_start, L, H, sel_ends, weights,
         Z, out):
    ch = chan_ids[0] if len(chan_ids) == 1 else None
    fig, axes = plt.subplots(3, 1, figsize=(args.width, args.height * 3))
    n = len(Zplot)

    # --- where the analogues are -------------------------------------------
    ax = axes[0]
    y = Zplot[:, 0] if Zplot.shape[1] == 1 else Zplot.mean(axis=1)
    ax.plot(np.arange(n), y, lw=0.6, color='0.5', zorder=1)
    for k, (a, b) in spans.items():
        ax.axvspan(a, min(b, n - 1), alpha=0.07, lw=0,
                   color={'train': '#4C72B0', 'val': '#DD8452', 'test': '#55A868'}[k],
                   zorder=0)
    for e, w in zip(sel_ends, weights):
        ax.axvspan(e - L, e, color='#C44E52', alpha=0.25 + 0.5 * w, lw=0, zorder=2)
        ax.axvspan(e, e + H, color='#8172B3', alpha=0.25 + 0.5 * w, lw=0, zorder=2)
    ax.axvspan(q_start, q_start + L, color='#DD8452', alpha=0.75, lw=0, zorder=3)
    ax.axvspan(q_start + L, q_start + L + H, color='#937860', alpha=0.75, lw=0, zorder=3)
    ax.set_title('retrieved analogues (red = context, purple = its future); '
                 'orange = query, brown = query truth', fontsize=10)
    ax.set_xlim(0, n - 1)
    ax.grid(alpha=0.25)

    # --- contexts overlaid on the query ------------------------------------
    ax = axes[1]
    t = np.arange(-L, 0)
    for e, w in zip(sel_ends, weights):
        c = Z[e - L:e]
        ax.plot(t, c[:, 0] if c.shape[1] == 1 else c.mean(1), lw=0.9,
                alpha=0.35 + 0.5 * w, color='#C44E52')
    q = Z[q_start:q_start + L]
    ax.plot(t, q[:, 0] if q.shape[1] == 1 else q.mean(1), lw=2.2, color='k',
            label='query context')
    ax.set_title('retrieved contexts vs the query (channel-standardised units)',
                 fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.25)

    # --- futures, and the weighted analogue forecast -----------------------
    ax = axes[2]
    t = np.arange(H)
    futs = []
    for e, w in zip(sel_ends, weights):
        f = Z[e:e + H]
        f1 = f[:, 0] if f.shape[1] == 1 else f.mean(1)
        futs.append(f1)
        ax.plot(t, f1, lw=0.9, alpha=0.30 + 0.5 * w, color='#8172B3')
    blend = np.average(np.stack(futs), axis=0, weights=weights)
    ax.plot(t, blend, lw=2.4, color='#8172B3', label='weighted analogue forecast')
    truth = Z[q_start + L:q_start + L + H]
    ax.plot(t, truth[:, 0] if truth.shape[1] == 1 else truth.mean(1), lw=2.4,
            color='k', label='actual future of the query')
    ax.set_title('retrieved futures vs what actually happened', fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    ax.set_xlabel('steps after the context', fontsize=10)

    fig.suptitle(f'{args.data[0]} — {"channel " + cols[ch] if ch is not None else "%d channels" % len(chan_ids)}'
                 f'  L={L} H={H} K={len(sel_ends)} ({args.mode})',
                 fontsize=12, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    os.makedirs(os.path.dirname(os.path.abspath(out)) or '.', exist_ok=True)
    plt.savefig(out, dpi=args.dpi, bbox_inches='tight')
    plt.close(fig)
    # skill of the analogue blend against the trivial persistence baseline
    tr = truth[:, 0] if truth.shape[1] == 1 else truth.mean(1)
    last = (q[:, 0] if q.shape[1] == 1 else q.mean(1))[-1]
    return (float(np.mean((blend - tr) ** 2)),
            float(np.mean((last - tr) ** 2)))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run(args):
    name = args.data[0]
    if any(name.lower().startswith(p) for p in _WIDE_FORMAT_PREFIXES):
        raise SystemExit(f'{name} is wide-format (one series per row); this script '
                         'needs a single shared time axis.')
    df = _download_dataset(name, args.cache_dir, args.dataset_path)
    date_col = 'date' if 'date' in df.columns else df.columns[0]
    cols = [c for c in df.columns if c != date_col]
    V = df[cols].to_numpy(dtype=np.float64)
    n = len(V)

    chan_ids = args.channels if args.channels else list(range(len(cols)))
    bad = [c for c in chan_ids if not 0 <= c < len(cols)]
    if bad:
        raise SystemExit(f'--channels {bad} out of range 0..{len(cols) - 1}')
    V = V[:, chan_ids]

    b1s, b2s = resolve_split_borders(n, args.context_len, args.horizon,
                                     args.train_range, args.val_range,
                                     args.test_range, name=name)
    spans = {k: (b1s[i] + (args.context_len if i else 0), b2s[i])
             for i, k in enumerate(('train', 'val', 'test'))}

    # Channel-wise standardisation from TRAIN statistics, applied once to the
    # whole series. Never per window — that would erase the level and amplitude
    # d_raw exists to compare, and would leave every channel equally loud.
    tr = V[b1s[0]:b2s[0]]
    Z = (V - tr.mean(0)) / (tr.std(0) + EPS)

    L, H = args.context_len, args.horizon
    omega = np.full(len(chan_ids), 1.0 / len(chan_ids))
    if args.target_channel is not None:
        if args.target_channel not in chan_ids:
            raise SystemExit(f'--target_channel {args.target_channel} is not in --channels')
        j = chan_ids.index(args.target_channel)
        rest = (1.0 - args.target_weight) / max(1, len(chan_ids) - 1)
        omega = np.full(len(chan_ids), rest)
        omega[j] = args.target_weight if len(chan_ids) > 1 else 1.0

    # Query: the last context inside val for which the true future is also inside
    # val, so the retrieved futures can be checked against what really happened.
    q_start = spans['val'][1] - H - L
    if q_start < spans['val'][0]:
        raise SystemExit(
            f'val span is {spans["val"][1] - spans["val"][0]} steps, too short for a '
            f'{L}-step context plus a {H}-step future.')
    Q = Z[q_start:q_start + L]

    ends, _, _ = build_candidates(Z, b1s[0], b2s[0], L, H, args.stride,
                                  args.gap, args.max_candidates)
    if ends is None:
        raise SystemExit('train span too short for a context + future + gap.')

    print(f'{name}: {n:,} steps, channels {[cols[c] for c in chan_ids]}')
    for k, (a, b) in spans.items():
        print(f'  {k:<5} [{a:>7,},{b:>7,})  {b - a:>8,} steps')
    print(f'  query context [{q_start:,},{q_start + L:,})  true future '
          f'[{q_start + L:,},{q_start + L + H:,})')
    print(f'  L={L} H={H} tail_len={args.tail_len} stride={args.stride} '
          f'gap={args.gap} -> {len(ends):,} candidates')
    print(f'  channel weights: {np.round(omega, 3).tolist()}')

    comp, lags = all_components(Q, ends, Z, L, H, args, omega)
    lam = {'raw': args.lambda_raw, 'shape': args.lambda_shape,
           'trend': args.lambda_trend, 'tail': args.lambda_tail}
    tot = sum(lam.values())
    if abs(tot - 1.0) > 1e-6:
        print(f'  note: lambdas sum to {tot:.3f}, renormalising to 1')
        lam = {k: v / tot for k, v in lam.items()}

    modes = ['combined', 'two_stage'] if args.mode == 'both' else [args.mode]
    results = {}
    for mode in modes:
        if mode == 'combined':
            d, scaled = combine(comp, lam, args.scale)
        else:
            d, _ = two_stage(comp, lam, args.scale, args.prefilter)
        sel = pick_separated(ends, d, args.top_k, args.min_sep or (L + H))
        sel_ends = ends[sel]
        dj = d[sel]
        # softmax weights over the retrieved set
        w = np.exp(-(dj - dj.min()) / max(args.tau, 1e-12))
        w = w / w.sum()
        # confidence: low when even the best analogues are far away
        conf = float(np.exp(-np.mean(dj - d.min()) / max(args.tau_conf, 1e-12)))
        results[mode] = dict(sel=sel, ends=sel_ends, d=dj, w=w, conf=conf)

        print(f'\n  === {mode} ===   retrieval confidence {conf:.3f}'
              + ('   (low: history holds no close analogue — treat the retrieved '
                 'futures with suspicion)' if conf < 0.3 else ''))
        print(f'    {"end":>9} {"context span":>19} {"future span":>19} '
              f'{"d_tot":>8} {"raw":>7} {"shape":>7} {"trend":>7} {"tail":>7} '
              f'{"lag":>4} {"w":>6}')
        for rank, (i, e) in enumerate(zip(sel, sel_ends)):
            print(f'    {e:>9,} [{e - L:>7,},{e:>7,}) [{e:>7,},{e + H:>7,})'
                  f' {d[i]:>8.3f} {comp["raw"][i]:>7.3f} {comp["shape"][i]:>7.3f}'
                  f' {comp["trend"][i]:>7.3f} {comp["tail"][i]:>7.3f}'
                  f' {lags[i]:>4d} {w[rank]:>6.3f}')

    if args.mode == 'both':
        a, b = set(results['combined']['ends']), set(results['two_stage']['ends'])
        print(f'\n  combined vs two_stage: {len(a & b)}/{len(a)} shared endpoints'
              f'  (Jaccard {len(a & b) / max(1, len(a | b)):.2f})')

    prim = results[modes[0]]
    out = args.out or os.path.join(
        args.out_dir, f'analogues_{name}_'
        f'{"-".join(cols[c] for c in chan_ids)}_{modes[0]}.png')
    mse_blend, mse_persist = draw(args, Z[:, :], cols, chan_ids, spans, q_start,
                                  L, H, prim['ends'], prim['w'], Z, out)
    print(f'\n  analogue-blend forecast MSE {mse_blend:.4f}   '
          f'persistence baseline {mse_persist:.4f}   '
          f'{"BETTER" if mse_blend < mse_persist else "worse"} than persistence')
    print(f'Plot saved -> {out}')

    if args.json:
        with open(args.json, 'w') as f:
            json.dump({'config': vars(args),
                       'query': {'start': int(q_start), 'L': L, 'H': H},
                       'results': {m: {'ends': r['ends'].tolist(),
                                       'd': r['d'].tolist(), 'w': r['w'].tolist(),
                                       'confidence': r['conf']}
                                   for m, r in results.items()},
                       'forecast_mse': mse_blend,
                       'persistence_mse': mse_persist}, f, indent=2, default=str)
        print(f'Saved -> {args.json}')


def build_args():
    p = argparse.ArgumentParser(
        description='Retrieve historical analogues of a validation context',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=str, nargs=1, default=['ETTh1'])
    p.add_argument('--dataset_path', type=str, default=None)
    p.add_argument('--cache_dir', type=str, default=CACHE_DIR)
    p.add_argument('--channels', type=int, nargs='+', default=None,
                   help='Channel indices to use (default: all).')
    p.add_argument('--target_channel', type=int, default=None,
                   help='Weight one channel more heavily; the rest share the remainder.')
    p.add_argument('--target_weight', type=float, default=0.6)
    p.add_argument('--context_len', type=int, default=96, help='L.')
    p.add_argument('--horizon', type=int, default=96, help='H.')
    p.add_argument('--tail_len', type=int, default=24,
                   help='R — how many trailing steps define the boundary state.')
    add_range_args(p)
    # distance
    p.add_argument('--lambda_raw', type=float, default=0.30)
    p.add_argument('--lambda_shape', type=float, default=0.30)
    p.add_argument('--lambda_trend', type=float, default=0.20)
    p.add_argument('--lambda_tail', type=float, default=0.20)
    p.add_argument('--scale', type=str, default='median_iqr',
                   choices=['median_iqr', 'zscore'],
                   help='How each component is put on a common scale across '
                        'candidates before combining. median_iqr (default) is robust '
                        'to the long tails these distance distributions usually have.')
    p.add_argument('--mode', type=str, default='combined',
                   choices=['combined', 'two_stage', 'both'],
                   help='combined = weighted sum of all four; two_stage = raw '
                        'prefilter then rerank on dynamics; both = run each and '
                        'report their overlap.')
    p.add_argument('--prefilter', type=int, default=200,
                   help='M — candidates kept by the raw filter in two_stage.')
    p.add_argument('--max_lag', type=int, default=0,
                   help='Q — allow each candidate to shift by up to Q steps, taking '
                        'the shift that minimises d_shape. Absorbs phase jitter; '
                        'unrestricted DTW is deliberately not offered.')
    # retrieval
    p.add_argument('--top_k', type=int, default=8, help='K analogues to retrieve.')
    p.add_argument('--min_sep', type=int, default=None,
                   help='Minimum separation between retrieved endpoints. '
                        'Default L+H, so contexts and futures are all disjoint.')
    p.add_argument('--gap', type=int, default=0,
                   help='G — extra clearance required after a candidate future.')
    p.add_argument('--stride', type=int, default=1)
    p.add_argument('--max_candidates', type=int, default=20000)
    p.add_argument('--tau', type=float, default=1.0,
                   help='Softmax temperature for the neighbour weights. Small = the '
                        'nearest analogue dominates; large = a uniform blend.')
    p.add_argument('--tau_conf', type=float, default=1.0,
                   help='Temperature for the retrieval-confidence score.')
    # output
    p.add_argument('--out', type=str, default=None)
    p.add_argument('--out_dir', type=str, default='./plots')
    p.add_argument('--json', type=str, default=None)
    p.add_argument('--width', type=float, default=14.0)
    p.add_argument('--height', type=float, default=3.2)
    p.add_argument('--dpi', type=int, default=140)
    return p.parse_args()


if __name__ == '__main__':
    run(build_args())
