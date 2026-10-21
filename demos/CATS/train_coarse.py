#!/usr/bin/env python3
"""Train on a coarsened view of the series: long windows pooled down to seq_len.

`train.py` feeds the model `seq_len` consecutive raw steps. This feeds it
`seq_len * F` raw steps pooled down to `seq_len` points, so the model sees the
same number of inputs covering F times as much history — trend and cycles at the
cost of fine detail.

    F=1   identical to train.py
    F=4   96 model steps covering 384 raw steps (16 days of hourly data)
    F=24  96 model steps covering 2304 raw steps (96 days)

The horizon is coarsened to match. Pooling the input while predicting raw-resolution
targets would make the task *harder*, not easier — the model would be asked for
detail it can no longer see. So `pred_len` points are predicted at the same
coarse resolution, covering `pred_len * F` raw steps ahead.

Pooling, and why it is not enough on its own
--------------------------------------------
    mean      block average — the default.
    median    robust to isolated spikes; a sensor glitch shifts a mean but not a
              median, which matters when the noise is glitches rather than gaussian.
    max/min   keeps extremes instead of typical behaviour — useful when peaks are
              the phenomenon (load spikes, congestion) rather than noise.
    decimate  take every F-th raw point, no filtering at all.

Block-mean pooling is often called anti-aliased downsampling, but it is only a
boxcar filter of width F: it nulls periods F, F/2, ... and leaks in between.
Measured at F=4, where the coarse Nyquist is a period of 8 raw steps:

    raw period    surviving amplitude after mean-pool
    12            0.84   (resolvable, kept — good)
    8             0.85   (resolvable, kept — good)
    6             0.43   NOT resolvable, yet it survives as a spurious slow wave
    5             0.25   likewise
    3             0.25   likewise

So a period-6 cycle reappears in the coarse series as a period-12 oscillation
that is not in the data, and the model will learn it. `--smooth_window` applies a
real low-pass first: a Hann window of 2F takes that 0.43 to 0.07, and 4F to
0.003. It is a trade, not a free fix — the same widths also pull the resolvable
period-12 content down to 0.57 and 0.18. Widen it until the aliases are gone,
not further.

Window stride
-------------
At raw stride 1 two neighbouring coarse windows differ by a quarter of one coarse
step when F=4 — near-duplicates that cost F times the compute for no extra
information. `--window_stride` therefore defaults to F, which advances by exactly
one coarse step and is the natural analogue of stride-1 at the original
resolution. Set it to 1 to recover every window.

Note the label_len prefix of seq_y is dropped here. It is unused by CATS — the
model takes only the input window and the loss reads the final pred_len — so
carrying it through the pooling would only complicate the shapes.

Usage
-----
    python train_coarse.py --data ETTh1 --dataset_path ../local_data \
        --seq_len 96 --pred_len 96 --downsample_factor 4 \
        --train_epochs 10 --checkpoints ./runs/coarse4/ETTh1

    # keep peaks instead of averages, and use every window
    ... --downsample_method max --window_stride 1
"""

import sys
import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import Dataset, DataLoader, Subset, ConcatDataset

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from data_provider import (
    multi_data_provider, univariate_data_provider, add_range_args, add_loader_args,
)

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model = _cats_train.build_model
_Tee = _cats_train._Tee


# ---------------------------------------------------------------------------
# Coarsening
# ---------------------------------------------------------------------------

def presmooth(Z: np.ndarray, w: int, kernel: str, causal: bool = False) -> np.ndarray:
    """Low-pass the raw series before pooling. [T, C] -> [T, C].

    Block-mean pooling is often described as anti-aliasing, but it is only a
    boxcar of width F: it has nulls at periods F, F/2, ... and leaks badly in
    between. Measured at F=4, a period-6 raw cycle — well below the coarse
    Nyquist of 8 and therefore unrepresentable — still survives pooling at 43%
    amplitude, reappearing as a slow oscillation that is not in the data.

    Smoothing first fixes it. A Hann window of 2F cuts that 0.43 to 0.07, and 4F
    to 0.003, at the cost of also attenuating the slow content you want to keep
    (a period-12 cycle drops to 0.57 and 0.18 respectively). That trade is the
    point of the flag: wider means cleaner but flatter.

    Centred vs causal
    -----------------
    The default filter is centred: a smoothed point averages the raw steps on
    both sides of it. Because the smoothing runs over the whole split array,
    which each window then slices, the last input step of a window is smoothed
    using raw steps that belong to that window's own target — measured, a hann
    window of 8 draws 28% of its weight from the 3 steps after the point, and a
    window of 16 draws 38% from the 7 after. That is small and confined to the
    end of the input, but it is the target bleeding into the input, and at
    generation time those steps do not exist, so train and inference disagree
    exactly where it matters most.

    `causal=True` uses a trailing window instead — every point averages only
    itself and the w-1 before it. Nothing ever sees its own future, at any
    forecast origin, so the same array can still be smoothed once and sliced by
    every window. The cost is a phase lag of roughly w/2 steps: the coarse series
    is a delayed version of the trend, not a centred one. Both are defensible;
    only the causal one lets a free-running rollout see exactly what training saw.
    """
    if w <= 1:
        return Z
    if isinstance(kernel, np.ndarray):
        k = kernel                                   # already normalised
    else:
        k = np.hanning(w + 2)[1:-1] if kernel == 'hann' else np.ones(w)
        k = k / k.sum()
    out = np.empty_like(Z, dtype=np.float64)
    if causal:
        # Replicate the first value to the left so the opening steps are not
        # dragged toward zero; nothing is ever read from the right.
        pad = np.repeat(Z[:1], w - 1, axis=0)
        P = np.concatenate([pad, Z], axis=0)
        for c in range(Z.shape[1]):
            out[:, c] = np.convolve(P[:, c], k, mode='valid')
        return out
    norm = np.convolve(np.ones(len(Z)), k, mode='same')      # edge correction
    for c in range(Z.shape[1]):
        out[:, c] = np.convolve(Z[:, c], k, mode='same') / norm
    return out


def coarse_equivalent_kernel(w_coarse, factor, kernel):
    """A raw-resolution kernel that pools to the same thing as smoothing after.

    Windows are pooled one at a time, so there is no shared coarse array to
    filter — and filtering per window would put an edge artefact at every window
    boundary and make neighbours disagree about the same coarse step.

    The noble identity gets around it. Mean pooling is a boxcar followed by
    decimation, and decimation commutes with filtering if the filter's taps are
    spaced `factor` apart. So smoothing the raw series with h's taps zero-stuffed
    to stride `factor`, then pooling, is *exactly* pooling then smoothing with h
    — verified to 1.1e-16. Note this is not the same as using h at raw width,
    which is a different (and much narrower) filter.
    """
    # Forced odd: a centred filter of even width has no sample-aligned centre,
    # and np.convolve('same') then places it half a step off the zero-stuffed
    # kernel, which is always odd-length. Measured, that half-step costs 0.16-0.56
    # against a clean 1.1e-16 at odd widths, so the parity is not cosmetic.
    w_coarse = w_coarse + 1 if w_coarse % 2 == 0 else w_coarse
    h = (np.hanning(w_coarse + 2)[1:-1] if kernel == 'hann' else np.ones(w_coarse))
    h = h / h.sum()
    g = np.zeros((len(h) - 1) * factor + 1)
    g[::factor] = h
    return g


def pool(W: torch.Tensor, factor: int, method: str) -> torch.Tensor:
    """[T*F, C] -> [T, C] by pooling non-overlapping blocks of F steps."""
    if factor <= 1:
        return W
    T = W.shape[0] // factor
    B = W[:T * factor].reshape(T, factor, -1)
    if method == 'median':
        return B.median(dim=1).values
    if method == 'max':
        return B.max(dim=1).values
    if method == 'min':
        return B.min(dim=1).values
    if method == 'decimate':
        return B[:, 0]
    return B.mean(dim=1)


class CoarseDataset(Dataset):
    """Wraps a dataset built at F-times the lengths and pools each window down.

    The base is constructed with seq_len*F and pred_len*F, so its windows already
    span the wider stretch of history and the wider horizon; this only reduces
    the resolution. Split borders, the train-fitted scaler and the leakage
    guarantees are therefore exactly the provider's, unchanged.
    """

    def __init__(self, base, factor, method, seq_len, pred_len):
        self.base = base
        self.factor = factor
        self.method = method
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = getattr(base, 'enc_in', 1)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y, xm, ym = self.base[i]
        x_c = pool(x, self.factor, self.method)
        # Keep only the true future; the label_len prefix is unused by CATS.
        y_c = pool(y[-self.pred_len * self.factor:], self.factor, self.method)
        # The marks come out of the provider at raw length, which differs per
        # factor — so under multi-scale training the default collate cannot stack
        # a batch that mixes scales. Averaging them over the same blocks makes
        # every scale return [seq_len, 4] / [pred_len, 4]. CATS reads neither, so
        # this only fixes the shape; mean is the honest summary of a block of
        # cyclic time features that never leaves that block.
        xm_c = pool(xm, self.factor, 'mean')
        ym_c = pool(ym[-self.pred_len * self.factor:], self.factor, 'mean')
        return x_c, y_c, xm_c, ym_c


def _smooth_leaves(ds, w, kernel, causal=False):
    """Smooth the series in place, at the TSFMDataset leaves.

    Done on the whole split array rather than per window: a window-local filter
    would produce edge artefacts at every window boundary, and neighbouring
    windows would disagree about the same timestep. Each split's array already
    contains only its own span plus the seq_len of context the provider grants
    it, so no data crosses a split boundary.

    Within a window it is a different question: with the default centred filter
    the last input steps are smoothed using raw steps from that window's own
    target. See presmooth() — --smooth_causal removes it.
    """
    from data_provider.dataset import TSFMDataset, WideFormatTSFMDataset
    if isinstance(ds, TSFMDataset):
        ds.data_x = presmooth(ds.data_x, w, kernel, causal).astype(np.float32)
        ds.data_y = presmooth(ds.data_y, w, kernel, causal).astype(np.float32)
        return 1
    if isinstance(ds, WideFormatTSFMDataset):
        print('  ! --smooth_window skipped for a wide-format dataset (per-series '
              'windows are already materialised, so there is no shared series to '
              'filter).', flush=True)
        return 0
    n = 0
    for attr in ('base', 'dataset'):
        if hasattr(ds, attr):
            n += _smooth_leaves(getattr(ds, attr), w, kernel, causal)
    if hasattr(ds, 'datasets'):
        for d in ds.datasets:
            n += _smooth_leaves(d, w, kernel, causal)
    return n


def split_spans(args, name=None):
    """(n, [train_span, val_span, test_span]) in raw timesteps, for one dataset.

    The provider computes these internally and only exposes the *reading*
    borders, which reach seq_len back for context. Callers that need to talk
    about the spans themselves — where the val/test boundary is, how long test
    is — recompute them here under the identical rule.
    """
    from data_provider.dataset import (
        _download_dataset, _as_span, TRAIN_FRAC, VAL_FRAC,
    )
    name = name or (args.data[0] if isinstance(args.data, (list, tuple)) else args.data)
    n = len(_download_dataset(name, getattr(args, 'cache_dir', None),
                              getattr(args, 'dataset_path', None)))
    spans = [_as_span(r, n) for r in (getattr(args, 'train_range', None),
                                      getattr(args, 'val_range', None),
                                      getattr(args, 'test_range', None))]
    if all(s is None for s in spans):
        nt, nv = int(n * TRAIN_FRAC), int(n * VAL_FRAC)
        spans = [(0, nt), (nt, nt + nv), (nt + nv, n)]
    elif any(s is None for s in spans):
        raise SystemExit('give all three of --train_range/--val_range/--test_range, '
                         'or none — mixing a custom span with a default one splits '
                         'the series under two conventions.')
    return n, spans


def factors_of(args):
    """--downsample_factor as a list, however it was given."""
    f = args.downsample_factor
    return [int(f)] if isinstance(f, (int, np.integer)) else [int(x) for x in f]


def _one_scale(args, flag, F):
    """The windows for a single pooling factor. [seq_len, C] in, [pred_len, C] out."""
    scaled = argparse.Namespace(**vars(args))
    scaled.downsample_factor = F
    scaled.seq_len = args.seq_len * F
    scaled.pred_len = args.pred_len * F
    scaled.label_len = 0

    if flag == 'train' and getattr(args, 'train_on', 'train') == 'train+val':
        # Fold val into the training span. The provider always builds all three
        # splits, so val and test are given degenerate placeholder spans and
        # require_windows is dropped for this call — only the train dataset is
        # taken from it, and the placeholders exist solely to satisfy the
        # chronological contract. The scaler is then fit on train+val, which is
        # the point: val is training data now, so it is legitimately in scope.
        n, spans = split_spans(args)
        a, b = spans[0][0], spans[1][1]
        scaled.train_range = (a, b)
        scaled.val_range = (b, b + 1)
        scaled.test_range = (b + 1, n)
        scaled.require_windows = False

    provider = (univariate_data_provider if getattr(args, 'univariate', False)
                else multi_data_provider)
    try:
        base, _ = provider(scaled, flag)
    except ValueError as e:
        # The provider's message is about seq_len+pred_len and cannot know those
        # were multiplied by F, so on its own it looks like a split problem.
        need = (args.seq_len + args.pred_len) * F
        raise SystemExit(
            f'{e}\n\n'
            f'That requirement comes from the pooling factor {F}: one window spans '
            f'(seq_len + pred_len) * F = ({args.seq_len} + {args.pred_len}) * '
            f'{F} = {need:,} raw steps, and the {flag} span is shorter. Drop {F} '
            f'from --downsample_factor, lower seq_len/pred_len, or widen the split '
            f'with --{flag}_range. The binding split is usually val or test, which '
            f'are only a tenth of the series each.')

    # --smooth_scale is stated as a multiple of the pooling factor, so under
    # multi-scale training each scale gets its own width — which is the point of
    # stating it that way, since a filter sized for one factor either aliases or
    # over-flattens at another. A literal --smooth_window is used as given for
    # every scale, which is what "smooth the raw series once, then pool it
    # several ways" means.
    w = args.smooth_window
    if getattr(args, 'smooth_scale', None) is not None:
        w = int(round(args.smooth_scale * F))
    causal = getattr(args, 'smooth_causal', False)
    if w and w > 1:
        _smooth_leaves(base, w, args.smooth_kernel, causal)

    # Then the post-pooling low-pass, expressed at raw resolution so it can be
    # applied to the whole split array rather than per window. Width is in
    # COARSE steps: --smooth_coarse 4 means 4 coarse points regardless of F.
    wc = getattr(args, 'smooth_coarse', 0) or 0
    if wc > 1:
        if args.downsample_method != 'mean':
            print(f'  ! --smooth_coarse assumes mean pooling for its exactness; '
                  f'with {args.downsample_method} it is an approximation.',
                  flush=True)
        g = coarse_equivalent_kernel(wc, F, args.smooth_kernel)
        if wc % 2 == 0 and flag == 'train':
            print(f'  --smooth_coarse {wc} -> {wc + 1} (odd widths only; see '
                  f'coarse_equivalent_kernel)', flush=True)
        _smooth_leaves(base, len(g), g, causal)

    stride = args.window_stride or F
    if stride > 1:
        idx = list(range(0, len(base), stride))
        base = Subset(base, idx)
        base.enc_in = getattr(base.dataset, 'enc_in', 1)

    ds = CoarseDataset(base, F, args.downsample_method, args.seq_len, args.pred_len)
    ds.smooth_window = w
    ds.factor = F
    return ds


def make_loader(args, flag):
    """One coarsened dataset per pooling factor, concatenated.

    Every scale produces windows of the same shape — seq_len in, pred_len out —
    because the raw span is what changes, not the model's view of it. So the
    model sees one task at several time scales rather than several tasks, and a
    single batch may mix them. That is what makes the model usable at a factor it
    was not specifically trained at, which is the whole difficulty stage 3 runs
    into when G is fixed by the data.
    """
    factors = factors_of(args)
    parts = [_one_scale(args, flag, F) for F in factors]
    ds = parts[0] if len(parts) == 1 else ConcatDataset(parts)
    if len(parts) > 1:
        ds.enc_in = getattr(parts[0], 'enc_in', 1)
        ds.parts = parts
    shuffle = (flag == 'train') and not args.no_shuffle
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                        num_workers=args.num_workers, drop_last=(flag == 'train'))
    return ds, loader


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------

def training_step(model, batch, device, args):
    x, y, _, _ = batch
    x = x.float().to(device)
    y = y.float().to(device)
    out = model(x)[:, -args.pred_len:, :]
    return nn.functional.mse_loss(out, y[:, -args.pred_len:, :])


@torch.no_grad()
def evaluate(model, loader, device, args):
    model.eval()
    se, ae, n = 0.0, 0.0, 0
    for x, y, _, _ in loader:
        x = x.float().to(device)
        y = y.float().to(device)[:, -args.pred_len:, :]
        out = model(x)[:, -args.pred_len:, :]
        se += float(((out - y) ** 2).sum())
        ae += float((out - y).abs().sum())
        n += y.numel()
    model.train()
    return se / max(n, 1), ae / max(n, 1)


def build_args(extra=None):
    """The parser every script that trains on this coarse view shares.

    `extra` is a hook that takes the parser and adds a trainer's own flags before
    it runs, so `train_sundial.py` can add fine-tuning options without a second
    parse — which would otherwise hide them from --help — and without a second
    copy of the twenty data flags that would then drift out of step with these.
    """
    p = argparse.ArgumentParser(
        description='CATS — train on a pooled, coarse-resolution view of the series',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    # Data (same as train.py)
    p.add_argument('--data', type=str, nargs='+', default=['ETTh1'])
    p.add_argument('--features', type=str, default='M')
    p.add_argument('--target', type=str, default='OT')
    p.add_argument('--seq_len', type=int, default=96,
                   help='Model input length in *coarse* steps.')
    p.add_argument('--label_len', type=int, default=48,
                   help='Unused by CATS; accepted so command lines stay portable.')
    p.add_argument('--pred_len', type=int, default=96,
                   help='Forecast length in *coarse* steps.')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--cache_dir', type=str, default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--dataset_path', type=str, default=None)
    p.add_argument('--univariate', action='store_true')
    p.add_argument('--channels', type=int, nargs='+', default=None)
    p.add_argument('--downsample', type=float, default=None)
    p.add_argument('--downsample_seed', type=int, default=42)
    p.add_argument('--random', action='store_true')
    add_range_args(p)
    add_loader_args(p)
    # --- coarsening ---
    p.add_argument('--train_on', type=str, default='train',
                   choices=['train', 'train+val'],
                   help='Which spans the model is fitted on. "train" (default) is '
                        'the usual setup, leaving val as a held-out tuning signal. '
                        '"train+val" folds the validation span in, so the model is '
                        'fitted on everything before the test span and the scaler '
                        'is fit on it too. Use it when val exists only as the '
                        'history a forecast is launched from, not as a selection '
                        'signal — with it, any val number you see is in-sample.')
    p.add_argument('--downsample_factor', type=int, nargs='+', default=[4],
                   help='F — raw steps per model step. The input covers seq_len*F '
                        'raw steps and the forecast reaches pred_len*F ahead. '
                        'F=1 reproduces train.py exactly. Pass 0 to derive it from '
                        'the data as F = (test span) / pred_len, which is the '
                        'factor at which the test span is exactly one forecast — '
                        'the setting pipeline_coarse.py generates at. Use 0 to keep '
                        'a command portable across datasets, since that ratio '
                        'changes with every series length.\n'
                        'Give SEVERAL values to train one model across several '
                        'time scales at once: each produces its own windows and '
                        'they are concatenated, so a batch may mix them. Every '
                        'scale yields the same seq_len -> pred_len shape, so this '
                        'teaches "continue this trajectory" independently of what '
                        'one point represents — which is what lets the model be '
                        'used at a factor it was not specifically trained at. '
                        'e.g. --downsample_factor 2 3 5 8 10')
    p.add_argument('--downsample_method', type=str, default='mean',
                   choices=['mean', 'median', 'max', 'min', 'decimate'],
                   help='mean (default) = block average, which anti-aliases for '
                        'free; median resists spikes; max/min keep extremes; '
                        'decimate takes every F-th point and ALIASES — cycles '
                        'faster than 2F steps fold back as spurious slow ones.')
    p.add_argument('--smooth_window', type=int, default=0,
                   help='Low-pass the raw series before pooling, width in raw steps. '
                        '0 (default) means pooling alone, which is only a boxcar of '
                        'width F and leaves real aliasing: measured at F=4, a '
                        'period-6 cycle survives pooling at 43%% amplitude as a '
                        'spurious slow wave. A hann window of 2*F cuts that to 7%%, '
                        '4*F to 0.3%% — while also flattening the slow content you '
                        'wanted, so it is a genuine trade rather than a free fix.')
    p.add_argument('--smooth_causal', action='store_true',
                   help='Use a trailing smoothing window instead of a centred '
                        'one. Centred (the default) lets the last input steps of '
                        'a window average in raw steps belonging to that window\'s '
                        'target — 28%% of the weight at width 8, 38%% at 16 — which '
                        'is target leaking into input and, worse, is impossible to '
                        'reproduce at generation time. Causal costs a ~w/2 phase '
                        'lag but makes training and free-running rollout see the '
                        'same signal. Recommended when you intend to generate.')
    p.add_argument('--smooth_coarse', type=int, default=0,
                   help='Low-pass applied AFTER pooling, width in COARSE steps. '
                        'Tidies the coarse trajectory; it cannot undo aliasing, '
                        'which pooling has already folded in — that is what the '
                        'raw-resolution --smooth_window / --smooth_scale are for. '
                        'Same knob build_samples.py exposes under the same name, '
                        'so the two paths can be matched.')
    p.add_argument('--smooth_scale', type=float, default=None,
                   help='Set --smooth_window to this multiple of F, resolved after '
                        'F itself is known. 2 is the usual choice (below ~2F the '
                        'pooling still aliases, above ~4F it flattens signal you '
                        'could have kept). Portable across datasets in a way a raw '
                        'step count is not; overrides --smooth_window.')
    p.add_argument('--smooth_kernel', type=str, default='hann',
                   choices=['hann', 'boxcar'],
                   help='hann (default) has far lower sidelobes than boxcar at the '
                        'same width, so it suppresses more of what cannot be '
                        'represented and less of what can.')
    p.add_argument('--window_stride', type=int, default=None,
                   help='Raw-step stride between windows. Default F, so successive '
                        'windows advance one coarse step. 1 keeps every window at '
                        'F times the cost for near-duplicate data.')
    # Training
    p.add_argument('--train_epochs', type=int, default=10)
    p.add_argument('--learning_rate', type=float, default=1e-4)
    p.add_argument('--patience', type=int, default=3)
    p.add_argument('--checkpoints', type=str, default=os.path.join(MODEL_DIR, 'checkpoints'))
    p.add_argument('--eval_every_epoch', action='store_true',
                   help='Score val and test after each epoch. val.py cannot read '
                        'this coarsened view, so this is how you see those numbers.')
    # Backbone. The default is the CATS model in model.py; `sundial` swaps in
    # thuml/sundial-base-128m, which is trained by train_sundial.py rather than
    # here and forecasts a distribution instead of a line. The flags live on this
    # parser — not on that script — so they reach config.json, which is how
    # pipeline_coarse.py finds out which model a run's checkpoints hold.
    p.add_argument('--arch', type=str, default='cats', choices=['cats', 'sundial'],
                   help='cats = model.py, trained here. sundial = the pretrained '
                        'foundation model; use train_sundial.py to fit it.')
    p.add_argument('--sundial_model', type=str, default='thuml/sundial-base-128m',
                   help='HuggingFace id (or local path) for --arch sundial.')
    p.add_argument('--sundial_pad', type=str, default='repeat',
                   choices=['repeat', 'noise', 'zero'],
                   help="Filler for the unscored tail of Sundial's 720-point "
                        'target when pred_len is shorter. Masked out of the loss '
                        'but still seen by the flow net — see sundial_backend.py.')

    # Model
    p.add_argument('--d_model', type=int, default=256)
    p.add_argument('--d_ff', type=int, default=256)
    p.add_argument('--n_heads', type=int, default=16)
    p.add_argument('--d_layers', type=int, default=3)
    p.add_argument('--patch_len', type=int, default=24)
    p.add_argument('--stride', type=int, default=24)
    p.add_argument('--dropout', type=float, default=0.2)
    p.add_argument('--QAM_start', type=float, default=0.1)
    p.add_argument('--QAM_end', type=float, default=0.2)
    p.add_argument('--query_independence', action='store_true')
    p.add_argument('--store_attn', action='store_true')
    p.add_argument('--padding_patch', type=str, default='end')
    p.add_argument('--gpu', type=int, default=0)
    if extra is not None:
        extra(p)
    return resolve_derived(p.parse_args())


def resolve_derived(args):
    """Fill in the settings that are functions of the data rather than choices.

    Both are resolved here, before anything is built, so config.json records the
    concrete integers — every later stage reads those and never has to re-derive
    anything or agree with this function.
    """
    fs = args.downsample_factor
    fs = [int(fs)] if isinstance(fs, int) else [int(x) for x in fs]
    if any(f <= 0 for f in fs):
        try:
            _, spans = split_spans(args)
        except Exception as e:
            raise SystemExit(f'--downsample_factor 0 needs to measure the test span '
                             f'of a single named dataset, and that failed: {e}')
        n_test = spans[2][1] - spans[2][0]
        G = max(1, n_test // args.pred_len)
        fs = [G if f <= 0 else f for f in fs]
        print(f'  --downsample_factor 0 -> {G} ({n_test:,} test steps / '
              f'{args.pred_len} pred_len)', flush=True)
    fs = sorted(set(fs))
    # Stored as a bare int when there is only one, so config.json and every
    # downstream reader keep the shape they had before multi-scale existed.
    args.downsample_factor = fs[0] if len(fs) == 1 else fs

    if args.smooth_scale is not None:
        if len(fs) == 1:
            args.smooth_window = int(round(args.smooth_scale * fs[0]))
            print(f'  --smooth_scale {args.smooth_scale:g} -> --smooth_window '
                  f'{args.smooth_window} ({args.smooth_scale:g} * F)', flush=True)
        else:
            # Left unresolved on purpose: with several factors each scale gets its
            # own width inside _one_scale(), which is the anti-aliasing-correct
            # reading and the reason to state the flag as a ratio at all.
            print('  --smooth_scale %g -> per-scale windows %s'
                  % (args.smooth_scale,
                     ' '.join(str(int(round(args.smooth_scale * f))) for f in fs)),
                  flush=True)
    elif len(fs) > 1 and (args.smooth_window or 0) > 1:
        print(f'  ! --smooth_window {args.smooth_window} is applied unchanged to '
              f'every scale {fs}. That is one low-pass for all of them, so the '
              f'small factors are over-smoothed and the large ones may still '
              f'alias. --smooth_scale 2 sizes it per scale instead.', flush=True)
    return args


def train(args):
    if getattr(args, 'arch', 'cats') != 'cats':
        raise SystemExit(
            f'--arch {args.arch} is not trained here. This script builds the CATS '
            f'model in model.py; run train_sundial.py instead, which takes the same '
            f'data flags.')
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    factors = factors_of(args)

    print('Loading training data ...', flush=True)
    train_ds, train_loader = make_loader(args, 'train')
    parts = getattr(train_ds, 'parts', [train_ds])
    print(f'  coarsening: {args.downsample_method} pooling, '
          f'{len(factors)} scale(s)', flush=True)
    print(f'  {"F":>5} {"stride":>7} {"input raw":>11} {"horizon raw":>12} '
          f'{"smooth":>7} {"windows":>9}', flush=True)
    for p_ in parts:
        Fi = p_.factor
        print(f'  {Fi:>5} {args.window_stride or Fi:>7} {args.seq_len * Fi:>11,} '
              f'{args.pred_len * Fi:>12,} {p_.smooth_window or 0:>7} '
              f'{len(p_):>9,}', flush=True)
    print(f'  train windows : {len(train_ds):,}  ({len(train_loader)} batches)'
          f'  -> {args.seq_len} model steps in, {args.pred_len} out', flush=True)

    loaders = {}
    if args.eval_every_epoch:
        want = ('test',) if args.train_on == 'train+val' else ('val', 'test')
        if args.train_on == 'train+val':
            print('  val is in-sample under --train_on train+val; only test is '
                  'scored each epoch', flush=True)
        for f in want:
            try:
                _, loaders[f] = make_loader(args, f)
            except SystemExit as e:
                print(f'  ! no {f} score this run: {str(e).splitlines()[0]}', flush=True)

    print('Building model ...', flush=True)
    model = build_model(args, train_ds.enc_in).to(device)
    print(f'  enc_in={train_ds.enc_in}  device={device}', flush=True)

    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = OneCycleLR(optimizer, max_lr=args.learning_rate,
                           steps_per_epoch=len(train_loader), epochs=args.train_epochs)

    os.makedirs(args.checkpoints, exist_ok=True)
    with open(os.path.join(args.checkpoints, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f'Config saved → {args.checkpoints}/config.json', flush=True)
    tee = _Tee(os.path.join(args.checkpoints, 'log.txt'))

    log_every = max(1, len(train_loader) // 100)
    records, global_step = [], 0
    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            losses = []
            for step, batch in enumerate(train_loader, 1):
                optimizer.zero_grad()
                loss = training_step(model, batch, device, args)
                loss.backward()
                optimizer.step()
                scheduler.step()
                losses.append(loss.item())
                global_step += 1
                records.append({'global_step': global_step, 'epoch': epoch,
                                'step': step, 'loss': loss.item(),
                                'lr': float(scheduler.get_last_lr()[0])})
                if step % log_every == 0 or step == len(train_loader):
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(losses):.4f}', flush=True)

            ckpt = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
            torch.save(model.state_dict(), ckpt)
            extra = ''
            if loaders:
                for f, ld in loaders.items():
                    mse, mae = evaluate(model, ld, device, args)
                    extra += f'  {f}_mse={mse:.4f} {f}_mae={mae:.4f}'
                    records.append({'global_step': global_step, 'epoch': epoch,
                                    f'{f}_mse': mse, f'{f}_mae': mae})
            print(f'Epoch {epoch}/{args.train_epochs}  train={np.mean(losses):.4f}'
                  f'{extra}  -> {ckpt}', flush=True)
        print('Done.', flush=True)
    finally:
        tee.close()

    with open(os.path.join(args.checkpoints, 'loss_log.json'), 'w') as f:
        json.dump({'config': vars(args), 'steps': records}, f, default=str)
    print(f'Loss log saved → {args.checkpoints}/loss_log.json', flush=True)
    return model


if __name__ == '__main__':
    train(build_args())
