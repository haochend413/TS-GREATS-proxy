#!/usr/bin/env python3
"""Leave-one-block-out split geometry for the guiding-set ablation.

The question
------------
Guided training (GREATS, SABA-GREATS, ...) scores each training window by how
much it helps a *guiding* set, so everything hinges on the guiding set being a
good stand-in for test. This module builds the geometry that lets us vary that
one thing and nothing else:

    |<--------------------- train region, 90% --------------------->|<- test ->|
    | P0 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8                    |    P9    |

Ten equal chronological blocks. P9 is test. For split k, block Pk becomes the
guiding set and the other eight blocks are the training set — so every run sees
the same amount of training data (8 blocks), the same test set, and a guiding
set that differs only in *where in the timeline it came from*, i.e. in how far
its distribution has drifted from test. Pair that with a measured distribution
gap per block (`ablation_gap.py`) and the ablation reads directly: does a
guiding set closer to test in distribution produce a better model on test?

Why a bespoke provider
----------------------
`data_provider/dataset.py` enforces the chronological contract train < val <
test, because for ordinary training a val block sitting inside train would be
leakage. Here it is the whole point: the guiding block is deliberately carved
out of the train region and the training set is deliberately non-contiguous.
So the blocks are built here directly and injected into the training scripts
through `patched_providers()`, which swaps the two provider functions the
scripts resolve at call time. Everything downstream — the guiding pool, the
SAGA validation pool, the scoring, the loss — is the unmodified original code.

Two conventions worth knowing
-----------------------------
Scaling. The StandardScaler is fit once on the **whole 90% train region**, not
on the eight blocks of a particular run. Otherwise each of the nine runs would
be measured in slightly different units and the test losses would not be
comparable — which is the only thing the ablation compares.

Window context. `dataset.py` lets a split's first window reach `seq_len` steps
into the previous split, so target coverage starts exactly at the border. Here
that would make the guiding block's earliest windows share input steps with the
training block before it, and the next training block's earliest windows read
the guiding block. Blocks are therefore strictly self-contained by default —
each window lies entirely inside its own block — at a cost of `seq_len` steps of
target coverage per block. `context=True` restores the `dataset.py` convention.
"""

import os
import sys
import contextlib

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from sklearn.preprocessing import StandardScaler

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from data_provider.dataset import _download_dataset, _time_features, CACHE_DIR


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def split_geometry(n: int, n_splits: int = 9):
    """Block borders for a series of length `n`.

    Returns (blocks, test) where `blocks` is a list of `n_splits` (start, end)
    spans covering the train region and `test` is the final span.

    The block length is `n // (n_splits + 1)`, so the train region is exactly
    `n_splits` blocks and test is one block plus the remainder (at most
    `n_splits` steps longer — under 0.4% of a block at the default). This is
    what makes "9 : 1, then train into 9 equal pieces the same length as test"
    exact rather than approximate.
    """
    if n_splits < 2:
        raise ValueError(f'n_splits must be >= 2, got {n_splits}')
    blk = n // (n_splits + 1)
    if blk <= 0:
        raise ValueError(f'series of length {n} is too short for {n_splits + 1} blocks')
    blocks = [(i * blk, (i + 1) * blk) for i in range(n_splits)]
    test = (n_splits * blk, n)
    return blocks, test


# ---------------------------------------------------------------------------
# Series loading
# ---------------------------------------------------------------------------

def load_scaled_series(data, dataset_path=None, channel=None, features='M',
                       target='OT', cache_dir=CACHE_DIR, n_splits=9, scale=True):
    """Load one dataset as a scaled [n, C] array plus its dates and geometry.

    `channel` selects a single column, by 0-based index or by name; leaving it
    None keeps every column (enc_in = C). The scaler is fit on the train region
    [0, n_splits * blk) — see the module docstring for why that is a fixed
    region rather than a per-run one.

    Returns a dict with keys: values (scaled), raw, dates, cols, blocks, test,
    n, enc_in, scaler.
    """
    name = data[0] if isinstance(data, (list, tuple)) else data
    df = _download_dataset(name, cache_dir, dataset_path)

    date_col = 'date' if 'date' in df.columns else df.columns[0]
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(df[date_col]))
    except Exception:
        dates = None

    if features == 'MS':
        raise SystemExit(
            "features='MS' predicts one target column from many inputs, which the "
            'ablation blocks do not model (data_y is data_x here). Use --features M, '
            'or --channel to pick the single column you mean.')

    cols = [c for c in df.columns if c != date_col]
    if features == 'S':
        cols = [target] if target in df.columns else [cols[-1]]
    if channel is not None:
        cols = [_resolve_channel(channel, cols)]

    raw = df[cols].values.astype(np.float64)
    n = len(raw)
    blocks, test = split_geometry(n, n_splits)

    if scale:
        scaler = StandardScaler()
        scaler.fit(raw[: blocks[-1][1]])
        values = scaler.transform(raw)
    else:
        scaler, values = None, raw.copy()

    return dict(values=values.astype(np.float32), raw=raw, dates=dates, cols=cols,
                blocks=blocks, test=test, n=n, enc_in=len(cols), scaler=scaler,
                name=name)


def _resolve_channel(channel, cols):
    """A channel given as an index or as a column name -> the column name."""
    if isinstance(channel, str) and not channel.lstrip('-').isdigit():
        if channel not in cols:
            raise SystemExit(f'--channel {channel!r} is not a column; have {cols}')
        return channel
    i = int(channel)
    if not 0 <= i < len(cols):
        raise SystemExit(f'--channel {i} out of range for {len(cols)} columns {cols}')
    return cols[i]


# ---------------------------------------------------------------------------
# Datasets over explicit spans
# ---------------------------------------------------------------------------

class SpanDataset(Dataset):
    """Sliding windows over one span of an already-scaled series.

    Deliberately mirrors `TSFMDataset.__getitem__` step for step — same
    label_len convention, same four-tuple, same dtypes — so the training scripts
    cannot tell the difference. What it does not do is resolve split borders:
    the span is handed in.
    """

    def __init__(self, values, stamps, span, seq_len, label_len, pred_len,
                 context=False):
        a, b = span
        b1 = max(0, a - seq_len) if context else a
        self.seq_len, self.label_len, self.pred_len = seq_len, label_len, pred_len
        self.data_x = values[b1:b]
        self.data_y = values[b1:b]
        self.data_stamp = stamps[b1:b]
        self.span = (a, b)
        self.read_from = b1
        self.enc_in = self.data_x.shape[1]
        self.C = self.enc_in
        self.N = len(self)

    def __len__(self):
        return max(0, len(self.data_x) - self.seq_len - self.pred_len + 1)

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
        return (
            torch.tensor(self.data_x[s_begin:s_end], dtype=torch.float32),
            torch.tensor(self.data_y[r_begin:r_end], dtype=torch.float32),
            torch.tensor(self.data_stamp[s_begin:s_end], dtype=torch.float32),
            torch.tensor(self.data_stamp[r_begin:r_end], dtype=torch.float32),
        )

    def window_array(self, on='xy', pool=None):
        """[N, T, C] stack of this span's windows, evenly spread if subsampled.

        Even spreading rather than a prefix: windows are ordered in time, so the
        first `pool` of them would describe one sub-era of the block instead of
        the block.
        """
        N = len(self)
        if N == 0:
            return None
        idx = np.arange(N) if pool is None or N <= pool else \
            np.linspace(0, N - 1, pool).astype(int)
        L = self.seq_len + self.pred_len
        if on == 'x':
            W = np.stack([self.data_x[i:i + self.seq_len] for i in idx])
        elif on == 'y':
            W = np.stack([self.data_x[i + self.seq_len:i + L] for i in idx])
        else:
            W = np.stack([self.data_x[i:i + L] for i in idx])
        return W.astype(np.float64)


def _stamps_for(series, n):
    dates = series['dates']
    if dates is None or len(dates) != n:
        return np.zeros((n, 4), dtype=np.float32)
    return _time_features(dates)


class AblationSplits:
    """The ten blocks as datasets, plus the train/guide/test view for a split.

    Built once per (dataset, channel, geometry); `for_split(k)` then returns the
    three datasets for run k without rebuilding anything.
    """

    def __init__(self, series, seq_len, label_len, pred_len, context=False):
        self.series = series
        self.seq_len, self.label_len, self.pred_len = seq_len, label_len, pred_len
        self.context = context
        self.enc_in = series['enc_in']

        stamps = _stamps_for(series, series['n'])
        mk = lambda span: SpanDataset(series['values'], stamps, span,
                                      seq_len, label_len, pred_len, context)
        self.blocks = [mk(s) for s in series['blocks']]
        self.test = mk(series['test'])
        self.n_splits = len(self.blocks)

        empty = [i for i, d in enumerate(self.blocks) if len(d) == 0]
        if empty or len(self.test) == 0:
            raise SystemExit(
                f"blocks {empty + (['test'] if len(self.test) == 0 else [])} yield zero "
                f"windows: block length is {series['blocks'][0][1] - series['blocks'][0][0]} "
                f"steps but a window needs seq_len+pred_len = {seq_len + pred_len}. "
                'Shorten the horizon, or use fewer --n_splits.')

    def for_split(self, k):
        """(train_ds, guide_ds, test_ds) with block k held out as the guiding set."""
        if not 0 <= k < self.n_splits:
            raise ValueError(f'split {k} out of range 0..{self.n_splits - 1}')
        rest = [d for i, d in enumerate(self.blocks) if i != k]
        train = ConcatDataset(rest)
        train.enc_in = self.enc_in
        return train, self.blocks[k], self.test

    def summary(self):
        rows = []
        for i, d in enumerate(self.blocks):
            rows.append(dict(block=i, start=d.span[0], end=d.span[1], windows=len(d)))
        rows.append(dict(block='test', start=self.test.span[0],
                         end=self.test.span[1], windows=len(self.test)))
        return rows


# ---------------------------------------------------------------------------
# Provider injection
# ---------------------------------------------------------------------------

def make_provider(splits: AblationSplits, k: int):
    """A drop-in replacement for `univariate_data_provider` / `multi_data_provider`.

    The training scripts call these with (args, flag) or (args, flag, data_attr)
    and expect (dataset, loader). The ablation geometry decides what each flag
    means, so `args.data` / `args.greats_data` are not consulted — the caller
    has already fixed the dataset by constructing `splits`.

    `channels_applied` is set so the legacy post-hoc `_channel_subset()` call in
    the training scripts stays a no-op; the channel was chosen when the series
    was loaded, and filtering again would index into the wrong axis.
    """
    train_ds, guide_ds, test_ds = splits.for_split(k)
    by_flag = {'train': train_ds, 'val': guide_ds, 'test': test_ds}

    def provider(args, flag, data_attr='data'):
        if flag not in by_flag:
            raise ValueError(f'flag must be train/val/test, got {flag!r}')
        ds = by_flag[flag]
        ds.enc_in = splits.enc_in
        ds.channels_applied = True
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=(flag == 'train') and not getattr(args, 'no_shuffle', False),
            num_workers=getattr(args, 'num_workers', 0),
            drop_last=(flag == 'train'),
        )
        return ds, loader

    return provider


# Provider names to swap. Every CATS training script keeps its own module-level
# `_data_provider` that branches on --univariate, and
# `train_greats_saba._build_val_pool` calls the two provider functions directly,
# so both names are replaced in every already-imported module that lives in this
# directory. Patching by scan rather than by a fixed list is what lets a new
# training variant join the ablation without editing this file — and it is why
# the training module must be imported *before* the context is entered.
_PROVIDER_NAMES = ('univariate_data_provider', 'multi_data_provider')


def _patch_candidates():
    """Already-imported modules from this directory that expose a provider name.

    Restricted to MODEL_DIR so the real `data_provider` package — the one the
    rest of the project uses — is never touched.
    """
    for mod in list(sys.modules.values()):
        f = getattr(mod, '__file__', None)
        if not f or os.path.dirname(os.path.abspath(f)) != MODEL_DIR:
            continue
        for attr in _PROVIDER_NAMES:
            if hasattr(mod, attr):
                yield mod, attr


@contextlib.contextmanager
def patched_providers(splits: AblationSplits, k: int):
    """Point the training scripts' data providers at split k, then restore them.

    Restoring matters: the runner trains all nine splits in one process, so a
    leaked patch would silently give run k+1 run k's guiding block.
    """
    provider = make_provider(splits, k)
    saved = []
    for mod, attr in _patch_candidates():
        saved.append((mod, attr, getattr(mod, attr)))
        setattr(mod, attr, provider)
    if not saved:
        raise RuntimeError(
            'no data provider was patched. The training module has to be imported '
            'before entering this context — patching works by rebinding the name in '
            "the module's own globals, and there is nothing to rebind until then.")
    try:
        yield provider
    finally:
        for mod, attr, orig in saved:
            setattr(mod, attr, orig)
