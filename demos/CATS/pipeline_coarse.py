#!/usr/bin/env python3
"""One channel of one dataset, end to end: coarse training -> generated test.

The pipeline this script visualises
-----------------------------------
    1. Fix ONE channel of ONE dataset and split it by time, oldest first:
           train [0, 0.8)   val [0.8, 0.9)   test [0.9, 1.0)
    2. Smooth + pool everything before the test span — train *and* val — and fit
       the model on that coarse view (`train_coarse.py --train_on train+val`;
       this script does not train).
    3. Produce the entire test span as ONE forecast, launched from the history
       immediately before it, and upscale it back to raw resolution.
    4. Rebuild a full-resolution test series: the forecast is the trend, and the
       detail the coarsening removed is borrowed from real history as a residual.
    5. Measure how far val is from the real test, and how far the rebuilt test is
       from it. The pair is the point — it says how much of the drift the model's
       trend actually accounted for.

Two backbones
-------------
Step 2 can be either model, and nothing else in the pipeline changes:

    --arch cats      the model in model.py, trained from scratch by
                     train_coarse.py. Deterministic — one window in, one line
                     out.
    --arch sundial   thuml/sundial-base-128m, fine-tuned by train_sundial.py.
                     Its head is a flow-matching sampler, so a forecast is
                     `--num_samples` different futures rather than one.

`--arch` is read from the run's config.json, so pointing --checkpoints at a
Sundial run is enough; passing it by hand is only for --zero_shot, which skips
the checkpoint and uses the published weights.

What the extra axis changes
---------------------------
Stages 4-6 build ONE constructed series, measure ONE distribution gap and export
ONE guide, so the ensemble has to collapse somewhere. It collapses in exactly one
place — `--gen_reduce` (median by default; see `reduce_samples`) — and the
figures below draw every member around it, so what was discarded stays visible.
Stage 3 additionally reports CRPS and the mean spread: MSE of the reduced path
says nothing about whether the model's own uncertainty was honest, and a run that
collapses to a single trajectory looks unchanged by MSE and much worse by CRPS.

To carry the ensemble further than that, run stage 6 several times with
`--gen_reduce sample --gen_sample_idx K`: each K writes a guide built from a
different plausible future, which is a fuller use of the model than any single
summary.

It produces five figures:

    01_series.png   the whole channel at raw resolution, split-shaded, with the
                    smoothed + pooled version of the same series beneath it. This
                    needs no model — run it first to see what the coarsening is
                    about to throw away.
    02_val.png      sample windows whose target falls in val: what the model sees
                    (coarse input, coarse truth, coarse prediction) and the same
                    window in raw units with the prediction expanded back over the
                    real data. Under --train_on train+val these are in-sample and
                    the figure says so.
    03_test.png     step 3 — the whole test span as a single forecast, in both the
                    coarse and the raw view.
    04_constructed  step 4 — the rebuilt test drawn over the whole series, and a
                    zoom showing real / trend / trend+residual together.
    05_gap.png      step 5 — the two-sample distances, under three window
                    representations, with both null references.

How step 3 sets its resolution
------------------------------
The test span is *defined* to be one forecast: its entire length is `pred_len`
coarse steps. That fixes the pooling factor,

    G = (test span in raw steps) / pred_len

which has nothing to do with the F the model was trained at. The input is then
the `seq_len * G` raw steps immediately preceding the test span, pooled to
`seq_len` points — on ETTh1 that reaches back through val and well into train,
which is why validation alone is not the history. One model call produces
`pred_len` coarse points; `upsample` expands them back over the test span.

If `seq_len * G` exceeds the length of train+val the script stops: there is not
enough history to launch the forecast, and the fix is a larger `--pred_len` (which
lowers G), a smaller `--seq_len`, or wider spans.

Because G is fixed by the data, `--downsample_factor` should be set to G at
training time — otherwise step 2 and step 3 are different tasks and the model is
shown a time scale it never saw. Stage 1 computes G and tells you what to use.
The smoothing width is rescaled by G/F for the same reason: `--smooth_window` is
stated in raw steps, but what it means is a low-pass relative to the pooling
factor.

Leakage, and why you want --smooth_causal
-----------------------------------------
The scaler is fit on exactly the spans the model was fitted on (train, or
train+val). Smoothing is applied over a stretch that *ends* at the forecast
origin, so the last coarse input value never sees a raw step at or after it, and
no test value enters the model at any point.

Training cannot do that: it smooths each split's array once and slices every
window out of it, so with the default centred filter the last input steps of a
training window average in raw steps belonging to that window's own target. The
result is that the model is trained on an input it can never be given at
generation time. Measured on ETTh1 at F=4, hann 8, that disagreement is 3.1e-2
on the final coarse input step (input std 0.41).

`train_coarse.py --smooth_causal` uses a trailing filter instead, which is
origin-independent; the view built here then reproduces the training view to
6.5e-8 (float32 noise). Train that way if you intend to generate.

Usage — three sessions
----------------------
    # 1. look at the data; prints G and the exact step-2 command. No model needed,
    #    so re-run it freely while choosing --pred_len and the smoothing.
    python pipeline_coarse.py --stage data --data ETTh1 --dataset_path ../local_data \
        --channel 6 --seq_len 96 --pred_len 96 --downsample_factor 18 \
        --smooth_window 36 --smooth_causal --train_on train+val \
        --checkpoints ./runs/ETTh1_c6 --out_dir ./pipe/ETTh1_c6

    # 2. train  (train_coarse.py — take the command printed by stage 1)

    # 3. val check + one-shot test generation
    python pipeline_coarse.py --stage all --checkpoints ./runs/ETTh1_c6 --ckpt best_e10 \
        --data ETTh1 --dataset_path ../local_data --out_dir ./pipe/ETTh1_c6

    # the same, on a Sundial run — --arch comes from its config.json
    python pipeline_coarse.py --stage all --checkpoints ./runs/ETTh1_c6_sundial \
        --ckpt best_e50 --num_samples 20 --gen_reduce median \
        --data ETTh1 --dataset_path ../local_data --out_dir ./pipe/ETTh1_c6_sundial

    # Sundial with no fine-tuning at all, for comparison
    python pipeline_coarse.py --stage all --arch sundial --zero_shot \
        --checkpoints ./runs/ETTh1_c6_sundial --num_samples 20 \
        --data ETTh1 --dataset_path ../local_data --out_dir ./pipe/ETTh1_c6_zs
"""

import sys
import os
import json
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from sklearn.preprocessing import StandardScaler
from data_provider.dataset import (
    _download_dataset, _as_span, resolve_split_borders,
    _WIDE_FORMAT_PREFIXES, TRAIN_FRAC, VAL_FRAC, CACHE_DIR,
)
from train_coarse import presmooth, pool, build_args as _coarse_args
from visualize_coarse import upsample, adopt_config
from sundial_backend import (
    load_sundial, check_geometry, sundial_forecast, reduce_samples, sample_band,
    crps,
)

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model = _cats_train.build_model
_Tee = _cats_train._Tee

SPLITS = ('train', 'val', 'test')
SHADE = {'train': '#e8f0fa', 'val': '#fdf3e0', 'test': '#fbe9e9'}


# ---------------------------------------------------------------------------
# Data: one channel, whole timeline, in the model's units
# ---------------------------------------------------------------------------

def resolve_spans(n, args):
    """The three target spans, and the same chronology check the provider makes.

    `resolve_split_borders` returns the *reading* borders, which reach seq_len
    back so each span's first window has context. For shading and for locating
    the val/test boundary we want the target spans themselves, so they are
    recomputed here under the identical rule; the call is kept for its
    validation of the train < val < test contract.
    """
    spans = [_as_span(r, n) for r in (args.train_range, args.val_range, args.test_range)]
    if all(s is None for s in spans):
        nt, nv = int(n * TRAIN_FRAC), int(n * VAL_FRAC)
        spans = [(0, nt), (nt, nt + nv), (nt + nv, n)]
    elif any(s is None for s in spans):
        raise SystemExit('give all three of --train_range/--val_range/--test_range, '
                         'or none — mixing a custom span with a default one splits '
                         'the series under two conventions.')
    # require_windows=False: this script only ever needs a span to hold a
    # *target*, since inputs are allowed to reach back into the previous span,
    # and step 3 deliberately runs at a factor large enough that no span could
    # hold a whole window. The chronology contract is still enforced, and the
    # narrower "does a window fit" question is asked where it actually matters,
    # in fig_val() and generate_test().
    try:
        resolve_split_borders(n, 0, 0, args.train_range, args.val_range,
                              args.test_range, name=args.data[0],
                              require_windows=False)
    except ValueError as e:
        raise SystemExit(str(e))
    return spans


def load_channel(args):
    """The chosen channel over the whole timeline, scaled as training scaled it."""
    name = args.data[0]
    if len(args.data) > 1:
        raise SystemExit(f'this pipeline is about one channel of one dataset, but '
                         f'--data names {len(args.data)}: {" ".join(args.data)}')
    if any(name.lower().startswith(p) for p in _WIDE_FORMAT_PREFIXES):
        raise SystemExit(f'{name} is a wide-format collection — every row is its own '
                         'short series, so there is no single long channel to run '
                         'this pipeline on. Use ETTh1/ETTm1/electricity/weather/etc.')

    df = _download_dataset(name, args.cache_dir, args.dataset_path)
    date_col = 'date' if 'date' in df.columns else df.columns[0]
    cols = [c for c in df.columns if c != date_col]
    if not 0 <= args.channel < len(cols):
        raise SystemExit(f'--channel {args.channel} is outside {name}, which has '
                         f'{len(cols)} channels: {", ".join(cols)}')

    values = df[cols].values.astype(np.float32)
    n = len(values)
    spans = resolve_spans(n, args)

    # Scaler fit on exactly the spans the model was fitted on, as TSFMDataset
    # fits it. Under --train_on train+val that is train+val, so the numbers here
    # match the run instead of being off by a rescaling. Fitting on all channels
    # and then selecting keeps this identical to the multichannel path.
    fit_end = spans[1][1] if getattr(args, 'train_on', 'train') == 'train+val' \
        else spans[0][1]
    scaler = StandardScaler().fit(values[spans[0][0]:fit_end])
    z = scaler.transform(values)[:, args.channel].astype(np.float64)

    try:
        stamps = np.asarray(df[date_col].values)
    except Exception:
        stamps = np.arange(n)
    return z, spans, cols[args.channel], stamps, scaler


def coarse_block(z, a, b, args, left_pad=True, factor=None, window=None):
    """Coarse steps covering raw [a, b), smoothed without reading past `b`.

    Under the default centred filter a value near the right edge would normally
    average in points after it. Cutting the array at `b` first makes the last
    output one-sided instead: whatever `b` is, nothing at or after it can
    influence the result. Under --smooth_causal that cut is already implied by
    the filter, and this block then reproduces training exactly.

    `left_pad` re-reads real history to the left so the *start* of the block does
    not pick up the opposite edge artefact. It is free — that stretch is the past
    — and for a causal filter it is also what puts the block in the same steady
    state training was in, since a trailing filter needs w-1 real steps to reach
    it.

    `factor` and `window` override the run's pooling factor and smoothing width.
    Step 3 needs that: there the factor is set by the length of the test span
    rather than by how the model was trained.
    """
    F = factor or train_factors(args)[0]
    causal = getattr(args, 'smooth_causal', False)
    order = getattr(args, 'coarse_order', 'smooth_first')

    if order == 'pool_first':
        # build_samples.py's order: optional raw low-pass, pool, then smooth the
        # coarse series. Whatever a run was built with has to be reproduced here
        # exactly, or the model is handed an input it never saw — which is the
        # same failure the smoothing rescale exists to prevent, one level up.
        w_raw = getattr(args, 'presmooth', 0) or 0
        w_c = int(round((getattr(args, 'smooth_coarse', 0) or 0)))
        w_c = w_c + 1 if w_c > 1 and w_c % 2 == 0 else w_c        # odd only
        need_pad = (max(w_raw, 1) - 1) + (max(w_c, 1) - 1) * F
        pad = (min(a, need_pad + F) // F) * F if left_pad else 0
        seg = z[a - pad:b, None]
        if w_raw > 1:
            seg = presmooth(seg, w_raw, args.smooth_kernel, causal)
        c = pool(torch.from_numpy(np.ascontiguousarray(seg)), F,
                 args.downsample_method).numpy()
        if w_c > 1:
            c = presmooth(c, w_c, args.smooth_kernel, causal)
        return c[pad // F:, 0] if pad else c[:, 0]

    # smooth_first (train_coarse.py): raw low-pass, pool, and then — if the run
    # used --smooth_coarse — the post-pool low-pass as well. Both have to be
    # replayed; applying only the first would hand the model an input it was
    # never trained on.
    w = (args.smooth_window or 0) if window is None else window
    w_c = getattr(args, 'smooth_coarse', 0) or 0
    w_c = w_c + 1 if w_c > 1 and w_c % 2 == 0 else w_c        # odd only
    # The pad is a whole number of blocks and is carried all the way through the
    # coarse filter, then trimmed in coarse space. Dropping it before pooling
    # would leave the coarse filter warming up inside the returned window rather
    # than on real history — worth 0.17 against an input std of 0.29, measured.
    # The two filters' warm-ups ADD: the raw one needs w-1 steps to reach steady
    # state, and only then does the coarse one get (w_c-1) usable blocks of
    # context. Taking the max instead of the sum left the pad short by ~70 raw
    # steps here, worth 5.3e-04 of residual error.
    need_pad = (max(w, 1) - 1) + (max(w_c, 1) - 1) * F
    pad = (min(a, need_pad + F) // F) * F if (left_pad and max(w, w_c) > 1) else 0
    seg = np.ascontiguousarray(z[a - pad:b, None])
    if w > 1:
        seg = presmooth(seg, w, args.smooth_kernel, causal)
    c = pool(torch.from_numpy(np.ascontiguousarray(seg)), F,
             args.downsample_method).numpy()
    if w_c > 1:
        c = presmooth(c, w_c, args.smooth_kernel, causal)
    return c[pad // F:, 0]


def train_factors(args):
    """The pooling factor(s) the model was trained at, as a list.

    train_coarse.py stores a bare int for a single-scale run and a list for a
    multi-scale one, so every reader here has to accept both.
    """
    f = args.downsample_factor
    return [int(f)] if isinstance(f, (int, float, np.integer)) else [int(x) for x in f]


def smooth_for(args, F):
    """The smoothing width that training used at pooling factor `F`.

    --smooth_scale is stated as a multiple of the factor and is left unresolved
    in a multi-scale config, precisely because each scale takes a different
    width; `smooth_window` there is 0 and reading it directly would silently pool
    unsmoothed data. So the width is recomputed here rather than looked up.
    """
    if getattr(args, 'smooth_scale', None) is not None:
        return int(round(args.smooth_scale * F))
    return args.smooth_window or 0


def view_factor(args, spans):
    """The factor to draw val windows at.

    A single-scale run is shown at the factor it was trained on, even when that
    disagrees with G — seeing the mismatch is the point. A multi-scale run has no
    single training factor, so it is shown at G, the one stage 3 actually uses.
    """
    fs = train_factors(args)
    return fs[0] if len(fs) == 1 else gen_geometry(spans, args)['G']


def gen_geometry(spans, args):
    """The resolution step 3 must run at, and the history it needs.

    The test span is treated as exactly one forecast: its whole length is
    `pred_len` coarse steps. That fixes the pooling factor — G = n_test /
    pred_len — independently of the F the model was trained at. The input is then
    the `seq_len * G` raw steps immediately before the test span, which reaches
    back through val and into train.

    The smoothing width is rescaled by G/F for the same reason: --smooth_window
    is stated in raw steps, but what it means is a low-pass relative to the
    pooling factor, and pooling at G with a filter sized for F would leave
    exactly the aliasing the flag exists to remove.
    """
    fs, L, H = train_factors(args), args.seq_len, args.pred_len
    origin, end = spans[2][0], spans[2][1]
    n_test = end - origin
    G = n_test // H
    if G < 1:
        raise SystemExit(
            f'the test span is {n_test:,} raw steps but --pred_len is {H}, so one '
            f'coarse step would be less than one raw step. Lower --pred_len.')
    covered, need = H * G, L * G
    w = args.smooth_window or 0
    if getattr(args, 'smooth_scale', None) is not None:
        # Stated as a ratio, so it resolves at G directly — and this is the only
        # form that is well defined for a multi-scale run, where there is no
        # single training factor to rescale from.
        w_gen = int(round(args.smooth_scale * G))
    elif w > 1 and len(fs) == 1:
        w_gen = int(round(w * G / fs[0]))
    else:
        w_gen = w
    return dict(G=G, origin=origin, end=end, n_test=n_test, covered=covered,
                need=need, w_gen=w_gen)


def forecast(model, ctx, args, device):
    """pred_len coarse steps from a seq_len-step context, as an ensemble [S, H].

    The shape is the same for both backbones so nothing downstream has to branch.
    CATS is deterministic and returns S=1; Sundial's head is a flow-matching
    sampler, so S independent draws share the conditioning and then fan out. The
    figures plot every member; `reduce_samples` is where the ensemble collapses
    to the single trajectory stages 4-6 need.
    """
    L, H = args.seq_len, args.pred_len
    ctx = np.ascontiguousarray(ctx[-L:])
    if getattr(args, 'arch', 'cats') == 'sundial':
        x = torch.from_numpy(ctx).float().view(1, L).to(device)
        s = sundial_forecast(model, x, H, max(1, int(args.num_samples)))
        return s[0].float().cpu().numpy()
    x = torch.from_numpy(ctx).float().view(1, L, 1).to(device)
    with torch.no_grad():
        return model(x)[0, -H:, 0].cpu().numpy()[None, :]


def n_samples(args):
    """How many futures a forecast will hold. CATS is deterministic, so 1."""
    if getattr(args, 'arch', 'cats') != 'sundial':
        return 1
    return max(1, int(getattr(args, 'num_samples', 1)))


def central(s, args):
    """The ensemble's single trajectory, per --gen_reduce."""
    return reduce_samples(s, getattr(args, 'gen_reduce', 'median'),
                          getattr(args, 'gen_sample_idx', 0))


def draw_fan(ax, t, s, mid, args, lw=1.6, label='prediction'):
    """Members, an interquantile band, and the central path — in that z-order.

    A single line for an ensemble forecast hides the only thing that
    distinguishes it from a point model. Members are drawn individually rather
    than as a band alone because the band is pointwise: it says where the
    marginal at each step lies, not which *trajectories* are plausible, and two
    ensembles with identical bands can be made of very different paths.
    """
    S = len(s)
    if S > 1:
        q = sample_band(s, args.band_lo, args.band_hi)
        if q is not None:
            ax.fill_between(t, q[0], q[1], color='crimson', alpha=0.16, lw=0,
                            label=f'{args.band_lo:.0%}-{args.band_hi:.0%} band',
                            zorder=2)
        step = max(1, S // args.max_members)
        drawn = len(s[::step])
        tag = (f'{S} sampled futures' if drawn == S
               else f'{drawn} of {S} sampled futures')
        for k, m in enumerate(s[::step]):
            ax.plot(t, m, color='crimson', lw=0.5, alpha=0.30, zorder=3,
                    label=(tag if k == 0 else None))
    ax.plot(t, mid, color='crimson', lw=lw, zorder=4,
            label=f'{label} — {args.gen_reduce}' if S > 1 else label)


# ---------------------------------------------------------------------------
# Figure 1 — the series, raw and coarse
# ---------------------------------------------------------------------------

def shade(ax, spans, n):
    for lab, (a, b) in zip(SPLITS, spans):
        ax.axvspan(a, b, color=SHADE[lab], zorder=0)
        ax.text((a + b) / 2, 0.97, lab, transform=ax.get_xaxis_transform(),
                ha='center', va='top', fontsize=9, color='0.35')
    for _, b in spans[:2]:
        ax.axvline(b, color='0.5', lw=0.9, ls='--', zorder=1)
    ax.set_xlim(0, n)
    ax.margins(x=0)


def fig_series(z, spans, args, chan_name, out, F=None):
    n = len(z)
    F = F or train_factors(args)[0]
    n_c = n // F
    w = smooth_for(args, F)
    c_full = coarse_block(z, 0, n_c * F, args, left_pad=False, factor=F, window=w)
    centres = np.arange(n_c) * F + (F - 1) / 2.0

    fig, axes = plt.subplots(2, 1, figsize=(16, 7), sharex=True)

    axes[0].plot(np.arange(n), z, color='0.25', lw=0.4)
    shade(axes[0], spans, n)
    axes[0].set_title(f'{args.data[0]}  channel {args.channel} ({chan_name})  '
                      f'— raw, {n:,} steps, train-scaled', fontsize=11)
    axes[0].grid(alpha=0.25)

    axes[1].plot(np.arange(n), z, color='0.8', lw=0.4, label='raw')
    sm = 'no smoothing' if w <= 1 else \
         ('causal ' if getattr(args, 'smooth_causal', False) else 'centred ') + \
         f'{args.smooth_kernel} {w}'
    axes[1].plot(centres, c_full, color='steelblue', lw=0.8,
                 label=f'smoothed ({sm}) + pooled F={F}')
    shade(axes[1], spans, n)
    axes[1].set_title(f'what the model is trained on — {n_c:,} coarse steps, '
                      f'{args.downsample_method} pooling', fontsize=11)
    axes[1].legend(fontsize=8, loc='upper right')
    axes[1].grid(alpha=0.25)
    axes[1].set_xlabel('raw timestep')

    kept = float(np.var(np.repeat(c_full, F)) / np.var(z[:n_c * F]))
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f'  -> {out}', flush=True)
    print(f'     coarse view keeps {100 * kept:.1f}% of the raw variance', flush=True)


# ---------------------------------------------------------------------------
# Figure 2 — val windows, coarse task and raw units
# ---------------------------------------------------------------------------

def fig_val(model, z, spans, args, device, out, n_show, F=None):
    F = F or train_factors(args)[0]
    L, H = args.seq_len, args.pred_len
    a, b = spans[1]
    # A val window is one whose *target* falls in val; its input may reach back
    # into train, exactly as the provider grants each split seq_len of context.
    # Requiring the input to sit inside val too would make val windows impossible
    # whenever the span is not much longer than seq_len * F.
    lo, hi = max(a, L * F), b - H * F
    if hi < lo:
        raise SystemExit(
            f'no val window fits: the target needs pred_len * F = {H} * {F} = '
            f'{H * F:,} raw steps inside the val span [{a:,}, {b:,}) ({b - a:,} '
            f'steps), and the input needs seq_len * F = {L * F:,} steps of history '
            f'before it. Lower F or seq_len/pred_len, or widen val with --val_range.')
    origins = np.unique(np.linspace(lo, hi, n_show).astype(int))

    n_show = len(origins)
    fig, axes = plt.subplots(n_show, 2, figsize=(15, 2.6 * n_show), squeeze=False)
    rows = []
    for r, o in enumerate(origins):
        kw = dict(factor=F, window=smooth_for(args, F))
        ctx = coarse_block(z, o - L * F, o, args, **kw)
        truth_c = coarse_block(z, o, o + H * F, args, **kw)
        pred_s = forecast(model, ctx, args, device)
        pred_c = central(pred_s, args)

        pred_r = upsample(pred_c[:, None], F, args.upsample)[:, 0]
        truth_r = upsample(truth_c[:, None], F, args.upsample)[:, 0]
        real_r = z[o:o + H * F]

        mse_c = float(np.mean((pred_c - truth_c) ** 2))
        mse_r = float(np.mean((pred_r - real_r) ** 2))
        mse_f = float(np.mean((truth_r - real_r) ** 2))
        crps_c = crps(pred_s, truth_c)
        rows.append((mse_c, mse_r, mse_f, crps_c))

        ax = axes[r][0]
        ax.plot(np.arange(L), ctx, color='steelblue', lw=1.4, label='coarse input')
        ax.plot(np.arange(L, L + H), truth_c, color='forestgreen', lw=1.4, ls='--',
                label='coarse truth')
        draw_fan(ax, np.arange(L, L + H), pred_s, pred_c, args, lw=1.5)
        ax.axvline(L, color='k', lw=0.8, ls=':')
        ax.set_title(f'val @ raw {o:,}   coarse MSE={mse_c:.4f}'
                     + (f'   CRPS={crps_c:.4f}' if len(pred_s) > 1 else ''),
                     fontsize=9)
        ax.grid(alpha=0.3)

        ax = axes[r][1]
        t_in = np.arange(o - L * F, o)
        t_fu = np.arange(o, o + H * F)
        ax.plot(t_in, z[o - L * F:o], color='0.8', lw=0.5, label='raw')
        ax.plot(t_in, upsample(ctx[:, None], F, args.upsample)[:, 0],
                color='steelblue', lw=1.0, label='coarse input')
        ax.plot(t_fu, real_r, color='0.55', lw=0.6, label='raw truth')
        ax.plot(t_fu, truth_r, color='forestgreen', lw=1.1, ls='--', label='coarse truth')
        draw_fan(ax, t_fu, upsample(pred_s.T, F, args.upsample).T, pred_r, args, lw=1.4)
        ax.axvline(o, color='k', lw=0.8, ls=':')
        ax.set_title(f'raw   MSE={mse_r:.4f}   floor={mse_f:.4f}   '
                     f'model adds {mse_r - mse_f:+.4f}', fontsize=9)
        ax.grid(alpha=0.3)
        if r == 0:
            axes[r][0].legend(fontsize=7)
            axes[r][1].legend(fontsize=7, ncol=2)

    c, rr, f, cp = (float(np.mean([x[k] for x in rows])) for k in range(4))
    insample = ' [IN-SAMPLE: --train_on train+val]' \
        if getattr(args, 'train_on', 'train') == 'train+val' else ''
    ens = f'   CRPS {cp:.4f}' if n_samples(args) > 1 else ''
    fig.suptitle(f'val — {n_show} windows   coarse {c:.4f}   raw {rr:.4f}   '
                 f'floor {f:.4f}{ens}{insample}', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f'  -> {out}', flush=True)
    return {'coarse_mse': c, 'raw_mse': rr, 'floor_mse': f, 'crps': cp,
            'windows': int(n_show)}


# ---------------------------------------------------------------------------
# Figure 3 — generate the test span from val history
# ---------------------------------------------------------------------------

def generate_test(model, z, spans, args, device):
    """One forecast covering the whole test span, launched from train+val history."""
    fs, L, H = train_factors(args), args.seq_len, args.pred_len
    g = gen_geometry(spans, args)
    G, origin, need, w_gen = g['G'], g['origin'], g['need'], g['w_gen']

    if need > origin:
        raise SystemExit(
            f'not enough history to launch the forecast.\n\n'
            f'The test span is {g["n_test"]:,} raw steps and --pred_len is {H}, so '
            f'one coarse step is G = {G} raw steps and the input must be '
            f'seq_len * G = {L} * {G} = {need:,} raw steps. Only {origin:,} exist '
            f'before the test span (train + val together).\n'
            f'Raise --pred_len (which lowers G), lower --seq_len, or widen '
            f'train+val with --train_range / --val_range.')

    kw = dict(factor=G, window=w_gen)
    hist = coarse_block(z, origin - need, origin, args, **kw)   # train+val tail
    truth_c = coarse_block(z, origin, origin + g['covered'], args, **kw)
    # Seeded here rather than once at start-up so the ensemble depends only on
    # the model and the history — not on whether stage 2 ran first and drew from
    # the same generator. That is what lets `--gen_sample_idx K` mean the same
    # future across invocations, which is the whole basis of the per-member
    # guide export.
    if getattr(args, 'gen_seed', -1) >= 0:
        torch.manual_seed(args.gen_seed)
    gen_s = forecast(model, hist, args, device)                 # a single call
    gen_c = central(gen_s, args)                                # [S, H] -> [H]

    real_r = z[origin:origin + g['covered']]
    gen_r = upsample(gen_c[:, None], G, args.upsample)[:, 0]
    truth_r = upsample(truth_c[:, None], G, args.upsample)[:, 0]
    m = {
        'gen_factor_G': int(G), 'train_factors': fs,
        'history_raw_steps': int(need),
        'history_starts_in': 'train' if origin - need < spans[0][1] else 'val',
        'coarse_steps': int(H), 'raw_steps_covered': int(g['covered']),
        'test_raw_steps': int(g['n_test']),
        'trimmed_tail': int(g['n_test'] - g['covered']),
        'smooth_window_gen': int(w_gen),
        'coarse_mse': float(np.mean((gen_c - truth_c) ** 2)),
        'raw_mse': float(np.mean((gen_r - real_r) ** 2)),
        'floor_mse': float(np.mean((truth_r - real_r) ** 2)),
        'mean_predictor_raw_mse': float(np.mean((real_r - hist.mean()) ** 2)),
    }
    if len(gen_s) > 1:
        # The three numbers that only exist once the forecast is an ensemble.
        # `member_coarse_mse` is the average member, always worse than the
        # summary — averaging cancels independent error, which is why a reduced
        # ensemble beats any one draw on MSE while being less like a real
        # trajectory. `crps` scores the whole predictive distribution, and
        # `spread` says how wide it is; a spread far below the summary's own RMSE
        # is an overconfident model, whatever its MSE.
        m.update({
            'arch': 'sundial', 'n_samples': int(len(gen_s)),
            'reduce': getattr(args, 'gen_reduce', 'median'),
            'member_coarse_mse': float(np.mean((gen_s - truth_c[None, :]) ** 2)),
            'crps': crps(gen_s, truth_c),
            'spread': float(gen_s.std(axis=0).mean()),
        })
    else:
        m['arch'] = getattr(args, 'arch', 'cats')
        m['n_samples'] = 1
    return gen_s, gen_c, truth_c, hist, m


def fig_test(z, spans, gen_s, gen_c, hist_c, truth_c, args, m, out):
    H = args.pred_len
    g = gen_geometry(spans, args)
    G, origin, need, covered = g['G'], g['origin'], g['need'], g['covered']

    fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)

    t_h = np.arange(origin - need, origin, G) + (G - 1) / 2.0
    t_g = np.arange(origin, origin + covered, G) + (G - 1) / 2.0

    ax = axes[0]
    for lab, (a, b) in zip(SPLITS, spans):
        ax.axvspan(a, b, color=SHADE[lab], zorder=0)
    ax.plot(t_h, hist_c, color='steelblue', lw=1.2,
            label=f'input: last {need:,} raw steps of train+val, pooled to {args.seq_len}')
    ax.plot(t_g, truth_c, color='forestgreen', lw=1.3, ls='--',
            label=f'test truth, pooled to {H}')
    draw_fan(ax, t_g, gen_s, gen_c, args, lw=1.6, label='generated (one forecast)')
    ax.axvline(origin, color='k', lw=1.0, ls=':')
    ens = (f'   CRPS={m["crps"]:.4f}   spread={m["spread"]:.3f}'
           if m.get('n_samples', 1) > 1 else '')
    ax.set_title(f'the whole test span as one forecast — coarse view at G={G} '
                 f'raw steps/point   MSE={m["coarse_mse"]:.4f}{ens}', fontsize=11)
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(alpha=0.25)

    ax = axes[1]
    t_hr = np.arange(origin - need, origin)
    t_gr = np.arange(origin, origin + covered)
    for lab, (a, b) in zip(SPLITS, spans):
        ax.axvspan(a, b, color=SHADE[lab], zorder=0)
    ax.plot(t_hr, z[origin - need:origin], color='0.7', lw=0.4, label='raw history')
    ax.plot(t_gr, z[origin:origin + covered], color='0.4', lw=0.6, label='actual test (raw)')
    ax.plot(t_gr, upsample(truth_c[:, None], G, args.upsample)[:, 0],
            color='forestgreen', lw=1.1, ls='--', label='test truth, upscaled')
    draw_fan(ax, t_gr, upsample(gen_s.T, G, args.upsample).T,
             upsample(gen_c[:, None], G, args.upsample)[:, 0], args, lw=1.5,
             label='generated, upscaled')
    ax.axvline(origin, color='k', lw=1.0, ls=':')
    ax.set_title(f'the same, upscaled back onto the real data   '
                 f'raw MSE={m["raw_mse"]:.4f}   floor={m["floor_mse"]:.4f}   '
                 f'model adds {m["raw_mse"] - m["floor_mse"]:+.4f}   '
                 f'(flat-mean baseline {m["mean_predictor_raw_mse"]:.4f})', fontsize=11)
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(alpha=0.25)
    ax.set_xlabel('raw timestep')
    ax.set_xlim(origin - need, origin + covered)
    ax.margins(x=0)

    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f'  -> {out}', flush=True)


# ---------------------------------------------------------------------------
# Figure 4 — reassemble a full-resolution test from trend + residual
# ---------------------------------------------------------------------------

def residual_of(z, a, b, args, factor, window):
    """What smoothing + pooling threw away over raw [a, b).

    The coarse model predicts a trend and nothing else — by construction it
    cannot produce the within-block detail, which is why `floor` is nonzero. This
    recovers that detail from a stretch of real data as
    `z - upsample(pool(smooth(z)))`, so trend + residual reconstructs the
    original exactly on the span it was taken from.
    """
    n = ((b - a) // factor) * factor
    c = coarse_block(z, a, a + n, args, factor=factor, window=window)
    return z[a:a + n] - upsample(c[:, None], factor, args.upsample)[:, 0]


def construct_test(z, spans, gen_c, args):
    """Predicted trend + real residual, at full raw resolution.

    The trend is the model's forecast; the residual is borrowed from history,
    since nobody can predict it. What this answers is: if the trend is right and
    the detail merely has the right *character*, does the result look and behave
    like the real test data? That is a different and easier question than
    forecasting, and the point of asking it is that stage 5 can then measure how
    much of the val-to-test distribution gap the trend alone accounts for.
    """
    g = gen_geometry(spans, args)
    G, origin, covered = g['G'], g['origin'], g['covered']
    trend = upsample(gen_c[:, None], G, args.upsample)[:, 0]

    src = {'val': spans[1], 'train+val': (spans[0][0], origin),
           'test': (origin, origin + covered)}[args.residual_source]
    res_pool = residual_of(z, src[0], src[1], args, G, g['w_gen'])

    if args.residual_mode == 'tail' and len(res_pool) >= covered:
        res = res_pool[-covered:]
        how = f'last {covered:,} steps of {args.residual_source}'
    else:
        # Block bootstrap: draw contiguous runs so short-range structure survives
        # the resampling. Falls back here automatically when the source is too
        # short to supply a contiguous stretch.
        blk = args.residual_block or G
        rng = np.random.default_rng(args.residual_seed)
        n_blk = int(np.ceil(covered / blk))
        starts = rng.integers(0, max(1, len(res_pool) - blk), size=n_blk)
        res = np.concatenate([res_pool[s:s + blk] for s in starts])[:covered]
        how = (f'{n_blk} bootstrap blocks of {blk} from {args.residual_source}'
               + (' (tail too short)' if args.residual_mode == 'tail' else ''))
        if len(res) < covered:                      # pool shorter than one block
            res = np.resize(res, covered)

    res = res * args.residual_scale
    real = z[origin:origin + covered]
    m = {
        'residual_source': args.residual_source, 'residual_how': how,
        'residual_scale': float(args.residual_scale),
        'oracle': args.residual_source == 'test',
        'trend_only_mse': float(np.mean((trend - real) ** 2)),
        'constructed_mse': float(np.mean((trend + res - real) ** 2)),
        'real_std': float(real.std()), 'constructed_std': float((trend + res).std()),
        'residual_std': float(res.std()),
        'real_residual_std': float(residual_of(
            z, origin, origin + covered, args, G, g['w_gen']).std()),
    }
    return trend + res, trend, res, m


def fig_construct(z, spans, built, trend, args, m, out, gen_s=None):
    """The rebuilt test span, with the trend it was built on.

    `gen_s` is the ensemble the trend was reduced from. Shading its band behind
    the lower panel is what stops this figure from over-claiming: only one
    trajectory becomes the constructed test, and the band says how much of the
    model's own belief was discarded when it was picked.
    """
    g = gen_geometry(spans, args)
    G, origin, covered = g['G'], g['origin'], g['covered']
    n = len(z)
    t = np.arange(origin, origin + covered)

    fig, axes = plt.subplots(2, 1, figsize=(16, 8))

    ax = axes[0]
    ax.plot(np.arange(n), z, color='0.25', lw=0.35, label='actual series')
    ax.plot(t, built, color='crimson', lw=0.5, label='constructed test')
    shade(ax, spans, n)
    ax.set_title(f'{args.data[0]} ch{args.channel} — constructed test in place, '
                 f'against the whole series', fontsize=11)
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(alpha=0.25)

    ax = axes[1]
    if gen_s is not None and len(gen_s) > 1:
        q = sample_band(gen_s, args.band_lo, args.band_hi)
        if q is not None:
            ax.fill_between(t, upsample(q[0][:, None], G, args.upsample)[:, 0],
                            upsample(q[1][:, None], G, args.upsample)[:, 0],
                            color='forestgreen', alpha=0.15, lw=0, zorder=0,
                            label=f'trend {args.band_lo:.0%}-{args.band_hi:.0%} '
                                  f'({len(gen_s)} futures, one was used)')
    ax.plot(t, z[origin:origin + covered], color='0.45', lw=0.6, label='real test')
    ax.plot(t, trend, color='forestgreen', lw=1.6, label='predicted trend (the model)')
    ax.plot(t, built, color='crimson', lw=0.7,
            label=f'trend + residual ({m["residual_source"]})')
    ax.set_title(f'test span   trend-only MSE={m["trend_only_mse"]:.4f}   '
                 f'+residual={m["constructed_mse"]:.4f}   '
                 f'std real {m["real_std"]:.3f} vs built {m["constructed_std"]:.3f}'
                 + ('   [ORACLE residual]' if m['oracle'] else ''), fontsize=11)
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(alpha=0.25)
    ax.set_xlabel('raw timestep')
    ax.set_xlim(origin, origin + covered)
    ax.margins(x=0)

    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f'  -> {out}', flush=True)


# ---------------------------------------------------------------------------
# Figure 5 — distribution gap
# ---------------------------------------------------------------------------

def _win(x, W, stride):
    """Sliding windows of a 1-D series -> [N, W, 1], the shape REPS expect."""
    idx = np.arange(0, len(x) - W + 1, stride)
    if len(idx) == 0:
        raise SystemExit(f'a {len(x):,}-step series holds no window of '
                         f'--gap_window {W}; lower it.')
    return np.stack([x[i:i + W] for i in idx])[:, :, None]


def measure_gap(z, spans, built, args, out, origin=None, covered=None):
    """Two-sample distances: val vs real test, and constructed test vs real test.

    The comparison stage 5 exists for is the pair. `val vs test` is the gap the
    forecast is trying to cross — how much the series has moved on. `constructed
    vs test` is what is left after the model's trend has been applied. If the
    second is much smaller, the trend captured the drift; if it is the same, the
    model added nothing distributional, whatever its MSE says.

    Two references bracket what "no gap" looks like, because a single one would
    mislead. `test|random` splits the test windows at random: same distribution,
    same sampling, so it is the null — but the windows overlap, so a window in
    one half is nearly duplicated in the other and it reads optimistically low.
    `test|halves` splits chronologically instead, which is honest about sampling
    but folds in whatever drift happens *within* the test span, so it reads high.
    A pair scoring inside that bracket is not distinguishable from the test data
    at this resolution.
    """
    from measure_split_distance import REPS, boot
    if origin is None or covered is None:
        g = gen_geometry(spans, args)
        origin, covered = g['origin'], g['covered']
    W, S = args.gap_window, args.gap_stride

    real = z[origin:origin + covered]
    val = z[spans[1][0]:spans[1][1]]
    half = len(real) // 2
    series = {'val': val, 'test': real, 'built': built,
              'test_a': real[:half], 'test_b': real[half:]}
    wins = {k: _win(v, W, S) for k, v in series.items()}
    perm = np.random.default_rng(args.gap_seed).permutation(len(wins['test']))
    wins['test_r1'] = wins['test'][perm[:len(perm) // 2]]
    wins['test_r2'] = wins['test'][perm[len(perm) // 2:]]

    cfg = argparse.Namespace(n_samples=args.gap_samples, repeats=args.gap_repeats,
                             seed=args.gap_seed, n_proj=200, no_c2st=False)
    pairs = [('val vs test', 'val', 'test'),
             ('built vs test', 'built', 'test')]
    if args.gap_refs:
        pairs += [('test|random (null)', 'test_r1', 'test_r2'),
                  ('test|halves (drift)', 'test_a', 'test_b')]

    print(f'     windows of {W} raw steps, stride {S}: '
          + ', '.join(f'{k}={len(v):,}' for k, v in wins.items() if k in
                      ('val', 'test', 'built')), flush=True)
    res = {}
    for rep_name, rep in REPS.items():
        R = {k: rep(v) for k, v in wins.items()}
        res[rep_name] = {}
        print(f'\n     [{rep_name}]      {"mmd2":>12} {"energy":>12} '
              f'{"swd":>12} {"c2st auc":>12}', flush=True)
        for label, a, b in pairs:
            d = boot(R[a], R[b], cfg, tag=label)
            res[rep_name][label] = {k: v[0] for k, v in d.items()}
            print(f'     {label:<22}' + ''.join(
                f'{d[k][0]:>9.4f}±{d[k][1]:<4.2f}' if k in d else f'{"-":>13}'
                for k in ('mmd2', 'energy', 'swd', 'auc')), flush=True)

    # The question this stage exists to answer, stated outright.
    print('\n     ---- is the constructed test closer to the real test than val is?'
          '  (lower = closer) ----', flush=True)
    verdict = {}
    for rep_name, r in res.items():
        v, b = r['val vs test'], r['built vs test']
        keys = [k for k in ('mmd2', 'energy', 'swd', 'auc') if k in v]
        # AUC is a separation score, not a distance: 0.5 is identical and both
        # 0.2 and 0.8 mean separable, so closeness is |auc - 0.5|.
        near = lambda d, k: abs(d[k] - 0.5) if k == 'auc' else d[k]
        wins = [k for k in keys if near(b, k) < near(v, k)]
        e_v, e_b = v['energy'], b['energy']
        verdict[rep_name] = {'metrics_closer': len(wins), 'metrics_total': len(keys),
                             'energy_val': e_v, 'energy_built': e_b,
                             'auc_val': v.get('auc'), 'auc_built': b.get('auc')}
        mark = 'YES' if len(wins) > len(keys) / 2 else ('no ' if wins == [] else '~  ')
        print(f'     {rep_name:<7} {mark}  closer on {len(wins)}/{len(keys)} metrics'
              f'   energy {e_v:.4f} -> {e_b:.4f}'
              + (f'  ({e_v / e_b:.1f}x closer)' if e_b > 0 and e_b < e_v else '')
              + (f'   c2st auc {v["auc"]:.3f} -> {b["auc"]:.3f}' if 'auc' in v else ''),
              flush=True)
    res['verdict'] = verdict

    if out:
        fig, axes = plt.subplots(1, len(REPS), figsize=(5 * len(REPS), 4))
        axes = np.atleast_1d(axes)
        for ax, (rep_name, r) in zip(axes, res.items()):
            keys = ['mmd2', 'energy', 'swd']
            x = np.arange(len(keys))
            for i, (label, _, _) in enumerate(pairs):
                ax.bar(x + i * 0.27 - 0.27, [r[label][k] for k in keys],
                       width=0.26, label=label)
            ax.set_xticks(x); ax.set_xticklabels(keys)
            ax.set_title(rep_name); ax.grid(alpha=0.25, axis='y')
            ax.set_yscale('symlog', linthresh=1e-3)
        axes[0].legend(fontsize=7)
        fig.suptitle('distribution gap to the real test span', fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(out, dpi=130)
        plt.close(fig)
        print(f'\n  -> {out}', flush=True)
    return res


# ---------------------------------------------------------------------------
# Stage 6 — export the constructed test as a GREATS guiding set
# ---------------------------------------------------------------------------

def export_guide(z, spans, built, stamps, scaler, args, out_dir, content):
    """Write a CSV whose *val* span is the constructed test, plus the command.

    GREATS draws its guiding batches from the val split of `--greats_data`, so
    the way to guide on generated data is to hand it a file where val *is* that
    data. The file is therefore [real history][constructed test], written back in
    the dataset's original units:

        rows [0, origin)            the real train+val history
        rows [origin, origin+cov)   the constructed test

    and the split ranges are set so val lands exactly on the second block. The
    history is not padding — the scaler is fit on the train span, so including
    it is what makes this file normalise identically to the source dataset
    instead of to its own first 80%.

    Original units rather than the pipeline's scaled space, because the provider
    will apply its own scaler on load; writing pre-scaled values would apply it
    twice.

    The last seq_len+pred_len steps are given to the test span, which nothing
    reads — the provider always builds all three splits, and the chronological
    contract needs somewhere for test to be. Note that block is the *tail of the
    guide content*, not real test data; this file holds no real test data unless
    you ask for content='real_test'.

    Contrast arms
    -------------
    The layout is identical for every arm and only the guide block changes, so
    the training pool, the scaler and the window count are held fixed and the
    guide is the single variable:

        constructed  the generated test — the thing being evaluated
        real_val     the real validation span, i.e. what plain GREATS guides on.
                     This is the control, and it cannot be obtained by pointing
                     --greats_data at electricity with these ranges: real val
                     lives inside [0, origin), and the chronology contract
                     forbids a val span overlapping train.
        real_test    the real test span — an oracle upper bound, and a leak in
                     any run you intend to report.

    All blocks are trimmed to the same length so the arms are directly
    comparable.
    """
    g = gen_geometry(spans, args)
    origin, covered = g['origin'], g['covered']
    need = args.greats_seq_len + args.greats_pred_len
    if covered <= need:
        raise SystemExit(
            f'the constructed test is {covered:,} steps but --greats_seq_len + '
            f'--greats_pred_len = {need:,} must be reserved for the (unused) test '
            f'span, leaving nothing to guide with. Lower those, or raise pred_len '
            f'so the test span covers more raw steps.')

    blocks = {'constructed': built,
              'real_val': z[spans[1][1] - covered:spans[1][1]],
              'real_test': z[origin:origin + covered]}
    if content not in blocks:
        raise SystemExit(f'unknown guide content {content!r}')
    block = blocks[content]
    if len(block) != covered:
        raise SystemExit(
            f'the {content} block is {len(block):,} steps but every arm must be '
            f'{covered:,} for the comparison to be like-for-like.')

    mu = float(scaler.mean_[args.channel])
    sd = float(np.sqrt(scaler.var_[args.channel]))
    series = np.concatenate([z[:origin], block]) * sd + mu

    # Written next to the source CSV, not into out_dir: train_greats resolves
    # --data and --greats_data through one --dataset_path, so the guide has to
    # live where the real dataset lives for the printed command to run as-is.
    name = f'guide_{args.data[0]}_c{args.channel}_{content}'
    dest = args.guide_dir or args.dataset_path
    if dest is None:
        raise SystemExit('--stage select needs somewhere to write the guide CSV: '
                         'pass --dataset_path (recommended, so it sits beside the '
                         'source dataset) or --guide_dir.')
    os.makedirs(dest, exist_ok=True)
    path = os.path.join(dest, f'{name}.csv')
    import pandas as pd
    dates = stamps[:len(series)] if len(stamps) >= len(series) \
        else np.arange(len(series))
    pd.DataFrame({'date': dates, str(args.channel): series}).to_csv(path, index=False)

    val_end = origin + covered - need
    m = {'path': path, 'name': name, 'content': content,
         'rows': int(len(series)),
         'train_range': [0, int(origin)],
         'val_range': [int(origin), int(val_end)],
         'test_range': [int(val_end), int(origin + covered)],
         'guide_windows': int(val_end - origin - args.greats_pred_len + 1)}

    r = (f'--train_range 0 {origin} --val_range {origin} {val_end} '
         f'--test_range {val_end} {origin + covered}')
    m['oracle'] = content == 'real_test'
    m['command'] = (
        f'python train_greats.py \\\n'
        f'    --data {args.data[0]} --greats_data {name} \\\n'
        f'    --dataset_path {dest} \\\n'
        f'    --univariate --channels {args.channel} --features M \\\n'
        f'    --seq_len {args.greats_seq_len} --label_len 0 '
        f'--pred_len {args.greats_pred_len} \\\n'
        f'    {r} \\\n'
        f'    --batch_size 32 --num_workers 0 --train_epochs 10 '
        f'--learning_rate 1e-4 \\\n'
        f'    --guiding_size 32 --guiding_random --selection_ratio 0.5 '
        f'--greats_start_step 100 \\\n'
        f'    --checkpoints ./runs/greats_{content}/{args.data[0]} --gpu 0')
    return m


# ---------------------------------------------------------------------------

def dump_arrays(path, z, spans, args, chan_name, stamps, scaler, store):
    """Every array the figures were drawn from, in one .npz.

    The PNGs answer "does this look right"; this answers "what exactly is it".
    Saved in the pipeline's own scaled space — the space every printed MSE is in
    — with the scaler's mean and std alongside, so `arr * sd + mu` recovers the
    dataset's original units (which is what the guide CSV holds).

    The coarse arrays carry their raw-timestep centres as a `*_t` companion, so
    a coarse series can be plotted against the raw one without re-deriving G.
    """
    g = gen_geometry(spans, args)
    G, origin, need, covered = g['G'], g['origin'], g['need'], g['covered']
    out = {
        'z': z.astype(np.float32),
        'train_span': np.array(spans[0]), 'val_span': np.array(spans[1]),
        'test_span': np.array(spans[2]),
        'G': G, 'origin': origin, 'need': need, 'covered': covered,
        'seq_len': args.seq_len, 'pred_len': args.pred_len,
        'scaler_mean': float(scaler.mean_[args.channel]),
        'scaler_std': float(np.sqrt(scaler.var_[args.channel])),
        'channel': args.channel, 'channel_name': chan_name,
        'dataset': args.data[0], 'arch': getattr(args, 'arch', 'cats'),
    }
    if 'hist_c' in store:
        out['hist_c'] = store['hist_c'].astype(np.float32)
        out['hist_c_t'] = np.arange(origin - need, origin, G) + (G - 1) / 2.0
    for k in ('truth_c', 'gen_c'):
        if k in store:
            out[k] = store[k].astype(np.float32)
    if 'gen_s' in store:                      # [S, pred_len] — the whole ensemble
        out['gen_s'] = store['gen_s'].astype(np.float32)
    if 'truth_c' in store:
        out['gen_c_t'] = np.arange(origin, origin + covered, G) + (G - 1) / 2.0
    for k in ('trend', 'residual', 'built'):  # raw resolution, over the test span
        if k in store:
            out[k] = store[k].astype(np.float32)
    if 'built' in store:
        out['built_t'] = np.arange(origin, origin + covered)
    try:
        out['stamps'] = np.asarray(stamps).astype('U')
    except Exception:
        pass
    np.savez_compressed(path, **out)
    print(f'  -> {path}  ({", ".join(sorted(k for k in out))})', flush=True)


def train_command(args):
    """The exact step-2 command implied by the settings in force.

    Both trainers take the same data flags, so the only thing --arch changes here
    is the script name and the two settings that are wrong for a 128M pretrained
    model at their `train_coarse.py` defaults — the learning rate and how often a
    half-gigabyte checkpoint gets written.
    """
    r = ''
    for k in ('train_range', 'val_range', 'test_range'):
        v = getattr(args, k)
        if v is not None:
            r += f' --{k} {v[0]} {v[1]}'
    sundial = getattr(args, 'arch', 'cats') == 'sundial'
    tail = ('    --batch_size 16 --train_epochs 50 --learning_rate 1e-5 '
            '--freeze_backbone \\\n    --eval_every_epoch --save_every 10 \\\n'
            if sundial else
            '    --batch_size 32 --train_epochs 10 --learning_rate 1e-4 '
            '--eval_every_epoch \\\n')
    return (f'python {"train_sundial.py" if sundial else "train_coarse.py"} \\\n'
            f'    --data {args.data[0]} --dataset_path {args.dataset_path} \\\n'
            f'    --univariate --channels {args.channel} --features M \\\n'
            f'    --seq_len {args.seq_len} --label_len 0 --pred_len {args.pred_len} \\\n'
            f'    --train_on {getattr(args, "train_on", "train+val")} \\\n'
            f'    --downsample_factor '
            f'{" ".join(str(x) for x in train_factors(args))} '
            f'--downsample_method {args.downsample_method} \\\n'
            + ('    --smooth_scale %g ' % args.smooth_scale
               if getattr(args, 'smooth_scale', None) is not None
               else f'    --smooth_window {args.smooth_window or 0} ') +
            f'--smooth_kernel {args.smooth_kernel}'
            f'{" --smooth_causal" if getattr(args, "smooth_causal", False) else ""}'
            f'{r} \\\n'
            + tail +
            f'    --checkpoints {args.checkpoints} --gpu 0')


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--stage', type=str, default='all',
                   choices=['data', 'val', 'test', 'construct', 'gap',
                            'select', 'all'],
                   help='data = figure 1 only, no model needed. construct and gap '
                        'each imply the test forecast they are built on.')
    p.add_argument('--channel', type=int, default=None,
                   help='Which channel. Defaults to the one in config.json.')
    p.add_argument('--upsample', type=str, default='step', choices=['step', 'linear'])
    p.add_argument('--n_val', type=int, default=4, help='val windows to draw')
    p.add_argument('--out_dir', type=str, default='./pipeline_plots')
    p.add_argument('--ckpt', type=str, default='best_e1')
    p.add_argument('--no_config', action='store_true')
    p.add_argument('--dump', action='store_true',
                   help='Also write arrays.npz — every series the figures were '
                        'drawn from, including the whole ensemble, so the run can '
                        'be inspected rather than only looked at.')
    p.add_argument('--log', action='store_true',
                   help='Mirror the console to log.txt in --out_dir. The stage-5 '
                        'table and the verdict are printed, not saved, so without '
                        'this they only exist in your scrollback.')

    g3 = p.add_argument_group('stage 3 — the ensemble (--arch sundial only)')
    g3.add_argument('--num_samples', type=int, default=20,
                    help='Futures drawn per forecast. Sundial\'s head is a '
                         'sampler, so this is free choice, not a property of the '
                         'run; 1 makes it behave like a point model. Ignored by '
                         '--arch cats, which is deterministic.')
    g3.add_argument('--gen_reduce', type=str, default='median',
                    choices=['median', 'mean', 'sample'],
                    help='Which single trajectory stages 4-6 build on. The '
                         'figures always show every member; this is only where '
                         'the ensemble has to collapse. See reduce_samples() in '
                         'sundial_backend.py for why median rather than mean.')
    g3.add_argument('--gen_sample_idx', type=int, default=0,
                    help='Which member --gen_reduce sample takes. Re-running the '
                         'export across several indices gives one guide file per '
                         'plausible future, which is the honest way to use the '
                         'ensemble downstream — and is only meaningful because '
                         '--gen_seed makes member K the same draw every time.')
    g3.add_argument('--gen_seed', type=int, default=0,
                    help='Seeds the RNG immediately before stage 3 draws its '
                         'ensemble, so the same run reproduces the same futures '
                         'no matter which stages preceded it. -1 leaves the RNG '
                         'alone, which is what you want for a spread-of-results '
                         'study rather than a reproducible single one.')
    g3.add_argument('--band_lo', type=float, default=0.1)
    g3.add_argument('--band_hi', type=float, default=0.9)
    g3.add_argument('--max_members', type=int, default=40,
                    help='Cap on members drawn individually; the band still uses '
                         'all of them.')
    g3.add_argument('--zero_shot', action='store_true',
                    help='Skip the checkpoint and use Sundial as published — the '
                         'arm that says how much of this trend it already knew.')

    g4 = p.add_argument_group('stage 4 — reconstruct a full-resolution test')
    g4.add_argument('--residual_source', type=str, default='val',
                    choices=['val', 'train+val', 'test'],
                    help='Where the detail the model cannot predict is borrowed '
                         'from. val (default) is the most recent real history. '
                         '"test" uses the test span\'s own residual — an oracle, '
                         'valid only for asking how much of the error is trend '
                         'rather than detail, and it makes stage 5 meaningless.')
    g4.add_argument('--residual_mode', type=str, default='tail',
                    choices=['tail', 'bootstrap'],
                    help='tail takes one contiguous stretch, preserving its real '
                         'autocorrelation; bootstrap resamples blocks, which is '
                         'the fallback when the source is too short.')
    g4.add_argument('--residual_block', type=int, default=0,
                    help='Bootstrap block length in raw steps; 0 means G.')
    g4.add_argument('--residual_scale', type=float, default=1.0,
                    help='Multiply the residual before adding it. 0 gives the bare '
                         'trend, which is what stage 3 already plots.')
    g4.add_argument('--residual_seed', type=int, default=42)
    g5 = p.add_argument_group('stage 5 — distribution gap')
    g5.add_argument('--gap_window', type=int, default=96,
                    help='Raw steps per window; windows are the points the '
                         'two-sample distances compare.')
    g5.add_argument('--gap_stride', type=int, default=1)
    g5.add_argument('--gap_samples', type=int, default=400)
    g5.add_argument('--gap_repeats', type=int, default=5)
    g5.add_argument('--gap_seed', type=int, default=0)
    g6 = p.add_argument_group('stage 6 — export the constructed test as a guide')
    g6.add_argument('--greats_seq_len', type=int, default=96,
                    help='seq_len the GREATS run will use — needed here only to '
                         'size the ranges in the printed command.')
    g6.add_argument('--greats_pred_len', type=int, default=96)
    g6.add_argument('--guide_content', type=str, nargs='+', default=['constructed'],
                    choices=['constructed', 'real_val', 'real_test'],
                    help='Which block to place in the guide file\'s val span. Give '
                         'several to write one file per arm, all sharing the same '
                         'layout, scaler and window count so the guide is the only '
                         'variable. constructed = the generated test; real_val = '
                         'what plain GREATS guides on, i.e. the control; real_test '
                         '= an oracle upper bound, and a leak in anything you '
                         'report. "constructed real_val" is the comparison you '
                         'usually want.')
    g6.add_argument('--guide_dir', type=str, default=None,
                    help='Where to write the guide CSV. Defaults to '
                         '--dataset_path so it sits beside the source dataset, '
                         'which is what makes the printed command runnable.')
    g5.add_argument('--gap_refs', action='store_true',
                    help='Also compare the test span against itself two ways: '
                         'random halves of its windows (the null — what "no '
                         'difference" scores at this sample size) and '
                         'chronological halves (which instead exposes drift '
                         '*within* the test span). Off by default; the question '
                         'the stage answers is val-vs-test against built-vs-test.')
    viz, remaining = p.parse_known_args()

    sys.argv = [sys.argv[0]] + remaining
    args = _coarse_args()
    for k in ('stage', 'channel', 'upsample', 'n_val', 'ckpt', 'dump', 'log',
              'num_samples', 'gen_reduce', 'gen_sample_idx', 'gen_seed',
              'band_lo', 'band_hi',
              'max_members', 'zero_shot',
              'residual_source', 'residual_mode', 'residual_block',
              'residual_scale', 'residual_seed',
              'gap_window', 'gap_stride', 'gap_samples', 'gap_repeats', 'gap_seed',
              'gap_refs', 'greats_seq_len', 'greats_pred_len', 'guide_dir',
              'guide_content'):
        setattr(args, k, getattr(viz, k))

    if not viz.no_config:
        adopted = adopt_config(args, remaining)
        if adopted is None:
            if viz.stage != 'data':
                print(f'  (no config.json in {args.checkpoints} — using flags only, '
                      f'which must match how the model was trained)', flush=True)
        elif adopted:
            print('  adopted from config.json: '
                  + ', '.join(f'{k}={v}' for k, v in sorted(adopted.items())), flush=True)

    if args.channel is None:
        chans = getattr(args, 'channels', None)
        if chans and len(chans) == 1:
            args.channel = int(chans[0])
        else:
            raise SystemExit(
                'this pipeline is about one channel: pass --channel K, or point '
                '--checkpoints at a run trained with "--univariate --channels K".')
    if getattr(args, 'channels', None) and list(args.channels) != [args.channel]:
        print(f'  ! the run was trained on channels {args.channels} but this is '
              f'plotting channel {args.channel}', flush=True)
    if viz.stage != 'data' and not getattr(args, 'univariate', False):
        print('  ! the run was not trained with --univariate, so its model expects '
              'all channels at once; this pipeline feeds it one.', flush=True)

    z, spans, chan_name, stamps, scaler = load_channel(args)
    n = len(z)
    fs = train_factors(args)
    F = fs[0]
    os.makedirs(viz.out_dir, exist_ok=True)
    tee = _Tee(os.path.join(viz.out_dir, 'log.txt')) if viz.log else None
    store = {}

    print(f'{args.data[0]}  channel {args.channel} ({chan_name})  {n:,} steps', flush=True)
    for lab, (a, b) in zip(SPLITS, spans):
        print(f'  {lab:5s} raw [{a:>7,}, {b:>7,})  {b - a:>7,} steps  '
              f'-> {(b - a) // F:>6,} coarse', flush=True)
    print(f'  window: {args.seq_len * F:,} raw steps in -> {args.pred_len * F:,} ahead '
          f'({args.seq_len} -> {args.pred_len} coarse)', flush=True)

    metrics = {'dataset': args.data[0], 'channel': args.channel,
               'channel_name': chan_name, 'n': n,
               'spans': {k: list(v) for k, v in zip(SPLITS, spans)},
               'train_factors': fs, 'downsample_method': args.downsample_method,
               'smooth_window': args.smooth_window, 'smooth_kernel': args.smooth_kernel,
               'smooth_causal': bool(getattr(args, 'smooth_causal', False))}

    if (args.smooth_window or 0) > 1 and not getattr(args, 'smooth_causal', False):
        print('  ! centred smoothing: the last input step of every training window '
              'averaged in raw steps from its own target, which cannot happen at '
              'generation time. Retrain with --smooth_causal to make step 3 see '
              'exactly what step 2 saw.', flush=True)

    g = gen_geometry(spans, args)
    metrics['generation'] = {k: int(v) for k, v in g.items()}
    print(f'\nstep 3 will treat the whole test span as one forecast of '
          f'{args.pred_len} coarse steps:', flush=True)
    print(f'  G      = {g["n_test"]:,} / {args.pred_len} = {g["G"]} raw steps per '
          f'coarse point', flush=True)
    print(f'  input  = seq_len * G = {args.seq_len} * {g["G"]} = {g["need"]:,} raw '
          f'steps, of the {g["origin"]:,} available before test', flush=True)
    if g['need'] > g['origin']:
        print(f'  ! that does not fit — raise --pred_len, lower --seq_len, or widen '
              f'train+val', flush=True)
    elif g['G'] not in fs:
        n_win = max(0, g['origin'] - (args.seq_len + args.pred_len) * g['G'] + 1)
        near = min(fs, key=lambda x: abs(np.log(x / g['G'])))
        print(f'  ! --downsample_factor is {" ".join(map(str, fs))}, which does not '
              f'include G={g["G"]}, so step 2 would train on a different time scale '
              f'than step 3 forecasts at (nearest trained scale {near}, '
              f'{g["G"] / near:.3g}x off). Add {g["G"]} to --downsample_factor — it '
              f'costs {(args.seq_len + args.pred_len) * g["G"]:,} raw steps per '
              f'window, leaving {n_win // (g["G"] or 1):,} windows at stride G.',
              flush=True)

    print('\n[1] series, raw and coarse', flush=True)
    fig_series(z, spans, args, chan_name, os.path.join(viz.out_dir, '01_series.png'),
               F=view_factor(args, spans))

    if viz.stage == 'data':
        print('\nNext, train on it:\n\n' + train_command(args) + '\n', flush=True)
        print(f'then re-run this with  --stage all --checkpoints {args.checkpoints} '
              f'--ckpt best_eN', flush=True)
        if viz.dump:
            dump_arrays(os.path.join(viz.out_dir, 'arrays.npz'), z, spans, args,
                        chan_name, stamps, scaler, store)
        if tee is not None:
            tee.close()
        return

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    arch = getattr(args, 'arch', 'cats')
    zero_shot = viz.zero_shot or str(viz.ckpt).lower() in ('none', 'zeroshot', '')
    if zero_shot and arch != 'sundial':
        raise SystemExit('--zero_shot only means anything for --arch sundial; the '
                         'CATS model has no pretrained weights to fall back on.')

    ck = None
    if not zero_shot:
        ck = os.path.join(args.checkpoints, f'{args.ckpt}.pth')
        if not os.path.isfile(ck):
            have = sorted(f[:-4] for f in os.listdir(args.checkpoints)
                          if f.endswith('.pth'))
            raise SystemExit(f'no checkpoint {ck}\navailable: '
                             f'{", ".join(have) or "none"}')

    if arch == 'sundial':
        model = load_sundial(args.sundial_model, ckpt=ck, device=device)
        check_geometry(model, args.seq_len, args.pred_len, training=False)
    else:
        model = build_model(args, 1).to(device)
        model.load_state_dict(torch.load(ck, map_location=device))
    model.eval()
    print(f'  {arch}: {"pretrained weights only (zero-shot)" if ck is None else ck}'
          f'  on {device}', flush=True)
    if arch == 'sundial':
        print(f'  drawing {n_samples(args)} futures per forecast; stages 4-6 use '
              f'the {args.gen_reduce}'
              + (f' (member {args.gen_sample_idx})' if args.gen_reduce == 'sample'
                 else ''), flush=True)
    metrics['arch'] = arch
    metrics['checkpoint'] = 'zero-shot' if ck is None else os.path.basename(ck)
    metrics['n_samples'] = n_samples(args)

    if viz.stage in ('val', 'all'):
        print('\n[2] val windows', flush=True)
        metrics['val'] = v = fig_val(model, z, spans, args, device,
                                     os.path.join(viz.out_dir, '02_val.png'),
                                     viz.n_val, F=view_factor(args, spans))
        print(f'     coarse MSE {v["coarse_mse"]:.4f}', flush=True)
        print(f'     raw MSE    {v["raw_mse"]:.4f}   floor {v["floor_mse"]:.4f}   '
              f'model adds {v["raw_mse"] - v["floor_mse"]:+.4f}', flush=True)
        if n_samples(args) > 1:
            print(f'     CRPS       {v["crps"]:.4f}   (of the ensemble; the MSEs '
                  f'above are the {args.gen_reduce}\'s)', flush=True)

    if viz.stage in ('test', 'construct', 'gap', 'select', 'all'):
        print('\n[3] the whole test span as one forecast', flush=True)
        gen_s, gen_c, truth_c, hist_c, m = generate_test(model, z, spans, args,
                                                          device)
        fig_test(z, spans, gen_s, gen_c, hist_c, truth_c, args, m,
                 os.path.join(viz.out_dir, '03_test.png'))
        store.update(gen_s=gen_s, gen_c=gen_c, truth_c=truth_c, hist_c=hist_c)
        metrics['test'] = m
        G = m['gen_factor_G']
        print(f'     G = {m["test_raw_steps"]:,} test steps / {args.pred_len} pred_len '
              f'= {G} raw steps per coarse point', flush=True)
        print(f'     input  = {m["history_raw_steps"]:,} raw steps before test, pooled '
              f'to {args.seq_len} (starts in {m["history_starts_in"]})', flush=True)
        if m['trimmed_tail']:
            print(f'     {m["trimmed_tail"]} raw steps trimmed off the end of test '
                  f'({m["test_raw_steps"]:,} is not a multiple of {args.pred_len})',
                  flush=True)
        print(f'     coarse MSE {m["coarse_mse"]:.4f}', flush=True)
        print(f'     raw MSE    {m["raw_mse"]:.4f}   '
              f'floor {m["floor_mse"]:.4f}   model adds '
              f'{m["raw_mse"] - m["floor_mse"]:+.4f}', flush=True)
        print(f'     flat-mean baseline on the same span '
              f'{m["mean_predictor_raw_mse"]:.4f}', flush=True)
        if m.get('n_samples', 1) > 1:
            print(f'     ensemble   {m["n_samples"]} futures   CRPS '
                  f'{m["crps"]:.4f}   mean spread {m["spread"]:.4f}', flush=True)
            print(f'                the average member scores '
                  f'{m["member_coarse_mse"]:.4f} coarse against the '
                  f'{m["reduce"]}\'s {m["coarse_mse"]:.4f} — the gap is what '
                  f'reducing buys, and it is not forecasting skill', flush=True)
        if G not in fs:
            near = min(fs, key=lambda x: abs(np.log(x / G)))
            print(f'     ! the model was trained at {" ".join(map(str, fs))} but this '
                  f'forecast pools at G={G} — a {G / near:.3g}x different time scale '
                  f'from the nearest one it saw. Add {G} to --downsample_factor to '
                  f'make step 2 and step 3 the same task.', flush=True)

        if viz.stage in ('construct', 'gap', 'select', 'all'):
            print('\n[4] constructing a full-resolution test: trend + residual',
                  flush=True)
            built, trend, res, mc = construct_test(z, spans, gen_c, args)
            fig_construct(z, spans, built, trend, args, mc,
                          os.path.join(viz.out_dir, '04_constructed.png'),
                          gen_s=gen_s)
            store.update(built=built, trend=trend, residual=res)
            metrics['construct'] = mc
            print(f'     residual: {mc["residual_how"]}'
                  + ('   [ORACLE — uses the test span itself]' if mc['oracle'] else ''),
                  flush=True)
            print(f'     std   real {mc["real_std"]:.4f}   built '
                  f'{mc["constructed_std"]:.4f}   (residual {mc["residual_std"]:.4f} '
                  f'vs the test\'s own {mc["real_residual_std"]:.4f})', flush=True)
            print(f'     MSE   trend only {mc["trend_only_mse"]:.4f}   '
                  f'+residual {mc["constructed_mse"]:.4f}', flush=True)
            print('     (adding an unpredictable residual raises MSE — it buys '
                  'realism, not accuracy; stage 5 is where it pays off)', flush=True)

        if viz.stage in ('gap', 'all'):
            print('\n[5] distribution gap to the real test span', flush=True)
            if mc['oracle']:
                print('     ! --residual_source test makes "built vs test" '
                      'circular — the residual came from the thing being compared.',
                      flush=True)
            metrics['gap'] = measure_gap(z, spans, built, args,
                                         os.path.join(viz.out_dir, '05_gap.png'))

        if viz.stage in ('select', 'all'):
            print('\n[6] exporting GREATS guiding sets', flush=True)
            metrics['select'] = {}
            for content in args.guide_content:
                mg = export_guide(z, spans, built, stamps, scaler, args,
                                  viz.out_dir, content)
                metrics['select'][content] = mg
                note = ''
                if content == 'real_test':
                    note = '   [ORACLE — real test data]'
                elif content == 'constructed' and mc['oracle']:
                    note = ('   [ORACLE — built with --residual_source test, so it '
                            'contains real test detail]')
                print(f'     {content:<12} -> {mg["path"]}{note}', flush=True)
            first = metrics['select'][args.guide_content[0]]
            print(f'     {first["rows"]:,} rows each, original units;  '
                  f'train {first["train_range"]}  val {first["val_range"]}  '
                  f'test {first["test_range"]}  -> {first["guide_windows"]:,} '
                  f'guiding windows', flush=True)
            if len(args.guide_content) > 1:
                print('     (identical layout, scaler and window count across arms — '
                      'the guide block is the only difference)', flush=True)
            for content in args.guide_content:
                print(f'\n--- guide: {content} ---\n'
                      + metrics['select'][content]['command'], flush=True)
            print('', flush=True)

    mp = os.path.join(viz.out_dir, 'metrics.json')
    with open(mp, 'w') as fh:
        json.dump(metrics, fh, indent=2)
    print(f'\nmetrics -> {mp}', flush=True)

    if viz.dump:
        dump_arrays(os.path.join(viz.out_dir, 'arrays.npz'), z, spans, args,
                    chan_name, stamps, scaler, store)
    if tee is not None:
        print(f'  -> {os.path.join(viz.out_dir, "log.txt")}', flush=True)
        tee.close()


if __name__ == '__main__':
    main()
