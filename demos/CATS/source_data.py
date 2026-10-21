#!/usr/bin/env python3
"""Split geometry for the *training-source* ablation.

The question
------------
`ablation_data.py` fixes the training corpus and varies which block guided it.
This module asks the opposite question: hold the validation and test blocks
fixed, and vary **what you train on**.

    val   = { name: (dataset, channel, block), ... }   e.g. every block of ETTh1:OT
    test  = (dataset, channel, block)                  e.g. (ETTh1, OT, 9)
    train = { name: (dataset, channel), ... }          e.g. {(ETTh1,1), (ETTh2,3)}

Both `train` and `val` are sets, and the study is their cross product: every
training source is tried against every validation set, on the one fixed test
block. That covers the two studies people actually run — one train, many vals
("which block is the best validator for this corpus?") and many trains, one val
("which corpus transfers best?") — as the two degenerate shapes of the same
sweep, so they share a results file, a gap file and a set of figures.

Every series is cut into `n_blocks` equal chronological blocks — the same
geometry `ablation_data.split_geometry` builds, so a block index here means what
it means there — and val and test each name one of them:

    ETTh1:OT   | P0 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P9 |
                                                       VAL        TEST

One run per training source. Each run trains the same model, for the same number
of steps, on the same number of windows, and is early-stopped on the same val
block and reported on the same test block. The only thing that varies is where
the training windows came from — which `source_gap.py` turns into a distance, so
the ablation reads: does a training corpus closer in distribution to the target
produce a better model on the target?

Five conventions worth knowing
------------------------------
Budget. Sources differ in length by an order of magnitude (electricity is 26k
steps, exchange_rate 7.5k), and "more data is better" would drown out the effect
being measured. Every arm is therefore subsampled to the *same* number of
windows — by default the largest budget every arm can supply. Windows are taken
evenly spread over the source, never as a prefix, so a subsampled arm still
describes its whole series rather than its first era.

Leakage. A training source drawn from the val or test *dataset* loses those
blocks, whatever channel it is: contemporaneous channels of one dataset share
the events the test block is made of, so training on them is training on the
answer. The in-domain arm is therefore the other eight blocks — exactly the
training set `ablation_data` builds — and the pools are non-contiguous, which is
why they are a list of spans rather than one.

Scaling. Each series is standardised by a StandardScaler fit on the blocks that
are neither a val block nor the test block — the region a model is allowed to
learn from. The exclusion is the *union* over every val in the study, not the val
of the run in progress, which is what makes the scaler independent of which val
is running: were it per-run, each val would measure the same fixed test block in
different units and the numbers being compared across vals would not be
comparable at all. Fixed per series and independent of which arm is running too.
Different
datasets get different scalers because traffic and electricity live in different
units, and the backbone instance-normalises every window anyway
(`model.py:63-65`), which is what makes them feedable to one network at all.

Leakage, with many vals. `--overlap truncate` drops the *union* of every val
block and the test block from any training source drawn from their dataset,
whatever channel it is — for the same reason the scaler uses the union: the
training pool has to be one fixed corpus across the sweep or the arms stop being
comparable. Declaring nine vals over a series therefore leaves that series with
almost nothing to train on, which is correct but easy to trip over; train on a
different dataset, narrow the val set, or say `--overlap allow`.

Window context. Blocks are strictly self-contained by default — each window lies
entirely inside its own block — so a training block never reads into the val or
test block that follows it. `context=True` restores `dataset.py`'s reach-back
convention.
"""

import os
import sys
import json
import re
import argparse
import contextlib
import collections

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Subset, DataLoader
from sklearn.preprocessing import StandardScaler

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from data_provider.dataset import _download_dataset, _time_features, CACHE_DIR
from ablation_data import SpanDataset, split_geometry, _resolve_channel, _patch_candidates


# ---------------------------------------------------------------------------
# Specs
# ---------------------------------------------------------------------------

Sel = collections.namedtuple('Sel', 'data channel start end weight')

# A block range is half-open, [start, end), in units of blocks — the same blocks
# `--n_blocks` cuts every series into. One selector type for train, val and test,
# because the three differ only in what is done with the windows they name.


def parse_span(text, what='span'):
    """'0:8' -> (0, 8) | '8' -> (8, 9) | ':8' -> (0, 8) | '8:' -> (8, None).

    End-exclusive, so `0:8` and `8:9` and `9:10` tile a 10-block series without
    overlapping — which is the property that makes a train/val/test triple
    checkable by intersection rather than by convention. `None` on either side
    means "to the edge of the series" and is resolved once the series is loaded.
    """
    if text is None or text == '':
        return (None, None)
    if isinstance(text, (list, tuple)):
        if len(text) != 2:
            raise SystemExit(f'{what} {text!r}: expected [start, end]')
        a, b = text
        return (None if a in (None, '') else int(a),
                None if b in (None, '') else int(b))
    if isinstance(text, int):
        return (int(text), int(text) + 1)
    text = str(text).strip()
    if ':' not in text:
        try:
            k = int(text)
        except ValueError:
            raise SystemExit(f'{what} {text!r}: expected START:END (end exclusive), '
                             'a single block index, or "" for the whole series')
        return (k, k + 1)
    a, _, b = text.partition(':')
    try:
        return (None if a.strip() == '' else int(a),
                None if b.strip() == '' else int(b))
    except ValueError:
        raise SystemExit(f'{what} {text!r}: START and END must be integers')


def parse_sel(text, what='selector'):
    """The one selector every part of a study is written with.

        ["ETTh1", "OT", "0:8"]      dataset, channel, block range [0,8)
        ["ETTh1", 6, "9:10"]        channel by index
        ["ETTh1", "OT", 9]          a single block — shorthand for "9:10"
        ["ETTh1", "OT"]             the whole series
        "ETTh1:OT:0:8"              the same thing on a command line
        "ETTh1:OT@0.5"              a weight, which only a mixture arm reads

    Returns Sel(data, channel, start, end, weight); start/end are None where the
    selector did not pin them, and are resolved against the series' block count.
    """
    weight = 1.0
    if isinstance(text, dict):
        if 'data' not in text or 'channel' not in text:
            raise SystemExit(f'{what} {text!r} needs both "data" and "channel"')
        a, b = parse_span(text.get('blocks', text.get('split', '')), what)
        return Sel(str(text['data']), str(text['channel']), a, b,
                   float(text.get('weight', 1.0)))
    if isinstance(text, (list, tuple)):
        if not 2 <= len(text) <= 4:
            raise SystemExit(f'{what} {text!r}: expected '
                             '[dataset, channel] or [dataset, channel, "start:end"]')
        span = text[2] if len(text) > 2 else ''
        if len(text) == 4:
            weight = float(text[3])
        a, b = parse_span(span, what)
        return Sel(str(text[0]), str(text[1]), a, b, weight)

    body, _, w = str(text).partition('@')
    if w:
        try:
            weight = float(w)
        except ValueError:
            raise SystemExit(f'{what} {text!r}: weight {w!r} is not a number')
    parts = body.split(':')
    if len(parts) < 2:
        raise SystemExit(
            f'{what} {text!r}: expected DATASET:CHANNEL[:START[:END]], e.g. '
            'ETTh1:OT:0:8. The channel is required — every source must be one '
            'channel wide or they would not share an input dimension.')
    data, channel = parts[0].strip(), parts[1].strip()
    if not data or not channel:
        raise SystemExit(f'{what} {text!r}: empty dataset or channel')
    if len(parts) == 2:
        a, b = None, None
    elif len(parts) == 3:
        a, b = parse_span(parts[2], what)
    elif len(parts) == 4:
        a, b = parse_span(':'.join(parts[2:]), what)
    else:
        raise SystemExit(f'{what} {text!r}: too many ":" fields')
    if weight <= 0:
        raise SystemExit(f'{what} {text!r}: weight must be > 0')
    return Sel(data, channel, a, b, weight)


def resolve_span(sel, n_blocks, what='selector'):
    """(start, end) clipped to a real series, with the open ends filled in."""
    a = 0 if sel.start is None else sel.start
    b = n_blocks if sel.end is None else sel.end
    if a < 0:
        a += n_blocks
    if b < 0:
        b += n_blocks
    if not (0 <= a < b <= n_blocks):
        raise SystemExit(
            f'{what} {sel.data}:{sel.channel} block range [{a},{b}) is not inside '
            f'[0,{n_blocks}) — the series is cut into {n_blocks} blocks '
            '(--n_blocks), start is inclusive and end is exclusive.')
    return a, b


def span_label(a, b):
    """'P8' for one block, 'P0-P7' for a range — how a selector is named on plots."""
    return f'P{a}' if b - a == 1 else f'P{a}-P{b - 1}'


def parse_arm(text):
    """One entry of the training set -> (name, [Sel, ...]).

    A plain selector is one arm named `dataset:channel` (plus its block range when
    it is not the whole series). Two extras when a study needs them: `NAME=`
    labels the arm, and `+` joins selectors into one mixture arm whose budget is
    split between them.
    """
    if isinstance(text, (list, tuple)) and text and \
            all(isinstance(x, (list, tuple, dict)) for x in text):
        sels = [parse_sel(x, 'train source') for x in text]
        return '+'.join(sel_name(s) for s in sels), sels
    if isinstance(text, (list, tuple, dict)):
        s = parse_sel(text, 'train source')
        return sel_name(s), [s]
    name, sep, spec = str(text).partition('=')
    if not sep:
        name, spec = text, text
    sels = [parse_sel(s, 'train source') for s in str(spec).split('+') if s.strip()]
    if not sels:
        raise SystemExit(f'train source {text!r} is empty')
    return name.strip(), sels


def sel_name(sel):
    """The default arm name for a selector: dataset:channel[:start:end]."""
    base = f'{sel.data}:{sel.channel}'
    if sel.start is None and sel.end is None:
        return base
    return f'{base}:{"" if sel.start is None else sel.start}:' \
           f'{"" if sel.end is None else sel.end}'


def parse_named_sel(text, what='selector'):
    """(name, Sel) — a selector that may carry its own label.

    `NAME=` in front of a string selector names it, exactly as it does for a
    training arm; anything else is named after what it selects.
    """
    if isinstance(text, str):
        name, sep, spec = text.partition('=')
        if sep and spec.strip():
            sel = parse_sel(spec, what)
            return name.strip() or sel_name(sel), sel
    sel = parse_sel(text, what)
    return sel_name(sel), sel


def parse_vals(spec, what='val'):
    """OrderedDict name -> Sel. One val, several, or a named mapping of them.

    Four shapes, because a study file and a command line write the same thing
    differently and both have to round-trip:

        ["ETTh1", "OT", "8:9"]                    one val  (a bare selector)
        [["ETTh1","OT","7:8"], ["ETTh1","OT",8]]  two, named after what they select
        ["ETTh1:OT:7:8", "late=ETTh1:OT:8:9"]     the same on a command line
        {"early": ["ETTh1","OT","7:8"], ...}      named explicitly

    The ambiguous case is a list, which is either *one* selector written as
    [dataset, channel, range] or a *list* of selectors. It is read as a list of
    selectors when its entries are themselves lists/dicts, or when its first
    entry is a string carrying a ":" — a bare dataset name never does, and a
    selector string always does, so the two shapes cannot collide.
    """
    if spec is None:
        return collections.OrderedDict()
    items = None
    if isinstance(spec, dict) and not ('data' in spec and 'channel' in spec):
        items = [(str(k), parse_sel(v, what)) for k, v in spec.items()]
    elif isinstance(spec, (list, tuple)) and len(spec) and (
            all(isinstance(x, (list, tuple, dict)) for x in spec)
            or (isinstance(spec[0], str) and (':' in spec[0] or '=' in spec[0]))):
        items = [parse_named_sel(x, what) for x in spec]
    if items is None:
        items = [parse_named_sel(spec, what)]

    out = collections.OrderedDict()
    for name, sel in items:
        # A val name is an identifier, not prose: it keys a results row, names a
        # checkpoint directory and a figure directory, and is passed back on a
        # command line as `--vals NAME`. Whitespace or "=" in it would break the
        # last of those silently, one shell word at a time.
        if name != name.strip() or any(c.isspace() for c in name) or '=' in name:
            raise SystemExit(
                f'{what} name {name!r}: no whitespace or "=". It is used as a '
                'directory name and passed back on a command line.')
        if name in out:
            raise SystemExit(
                f'two {what}s are both called {name!r}. They are keys — a run is '
                'recorded under its val name — so they have to be distinct: give '
                f'one of them a label, as "myname={sel_name(sel)}".')
        out[name] = sel
    if not out:
        raise SystemExit(f'no {what} given')
    return out


def load_study(config_path=None, train_specs=None, val_specs=None, test_spec=None):
    """(arms, vals, test Sel) — the study, from a file and/or the CLI.

    `arms` and `vals` are both OrderedDicts of name -> selector(s); the sweep is
    their cross product. The file is the primary input and the flags override it,
    so a saved study can be re-pointed at another target without editing it:

        {"val":   [["ETTh1","OT","7:8"], ["ETTh1","OT","8:9"]],
         "test":  ["ETTh1", "OT", "9:10"],
         "train": [["ETTh1", "OT", "0:7"], ["ETTh2", 3], ["electricity", 5]]}
    """
    arms = collections.OrderedDict()
    cfg = {}
    if config_path:
        with open(config_path) as f:
            cfg = json.load(f)
        if not isinstance(cfg, dict):
            raise SystemExit(f'{config_path}: expected a JSON object with "train", '
                             '"val" and "test" keys')
        train = cfg.get('train')
        if train is None:
            raise SystemExit(f'{config_path}: no "train" key. It holds the training '
                             'sources: [["ETTh1", "OT", "0:8"], ["ETTh2", 3], ...]')
        if not isinstance(train, (list, tuple)):
            raise SystemExit(f'{config_path}: "train" must be a list of '
                             '[dataset, channel, "start:end"] selectors')
        for entry in train:
            name, sels = parse_arm(entry)
            arms[name] = sels
    for spec in (train_specs or []):
        name, sels = parse_arm(spec)
        arms[name] = sels
    if not arms:
        raise SystemExit('no training sources: pass --train or --train_config')

    vals = parse_vals(val_specs, 'val') if val_specs else \
        (parse_vals(cfg['val'], 'val') if 'val' in cfg else
         collections.OrderedDict())
    test = parse_sel(test_spec, 'test') if test_spec else \
        (parse_sel(cfg['test'], 'test') if 'test' in cfg else None)
    if not vals or test is None:
        raise SystemExit(
            'val and test are both required, as [dataset, channel, "start:end"] — '
            'on the command line (--val ETTh1:OT:8:9 --test ETTh1:OT:9:10) or as '
            '"val"/"test" keys in --train_config. --val takes any number of them, '
            'and every training source is run against each.')
    return arms, vals, test


def slug(name):
    """A filesystem-safe version of an arm name, for checkpoint directories."""
    return re.sub(r'[^A-Za-z0-9._-]+', '-', name).strip('-') or 'arm'


# ---------------------------------------------------------------------------
# Series loading
# ---------------------------------------------------------------------------

def block_geometry(n, n_blocks=10):
    """`n_blocks` equal chronological spans, the last absorbing the remainder.

    Delegates to `ablation_data.split_geometry` so a block index means exactly
    what it means in the guiding-set ablation: block length is n // n_blocks, and
    the final block is that plus at most n_blocks-1 leftover steps.
    """
    if n_blocks < 3:
        raise SystemExit(f'--n_blocks must be >= 3, got {n_blocks}')
    blocks, last = split_geometry(n, n_blocks - 1)
    return list(blocks) + [last]


def load_series(data, channel, dataset_path=None, cache_dir=CACHE_DIR,
                n_blocks=10, exclude=(), scale=True):
    """One channel of one dataset, cut into blocks and standardised.

    `exclude` are the block indices this series is *evaluated* on — its val and
    test blocks. They are held out of the scaler fit, so nothing about the blocks
    being scored informs the units the losses are measured in, and they are what
    `usable_blocks` then refuses to train on.

    When `exclude` covers the whole series the scaler falls back to fitting on
    all of it, and `scaler_on_all` says so. That case is a study that evaluates
    on every block — "try each block of ETTh1 as the validation set, test on the
    last" — and it is not leakage, because a series with no unevaluated block has
    no training pool either: nothing is ever trained on it, and `SourceAblation`
    refuses the combination if that ever stops being true. The alternative would
    be to refuse the study outright, which is worse: the fallback is one scaler
    for one series, identical across every run, so it cannot move any comparison
    the study makes.
    """
    df = _download_dataset(data, cache_dir, dataset_path)
    date_col = 'date' if 'date' in df.columns else df.columns[0]
    try:
        dates = pd.DatetimeIndex(pd.to_datetime(df[date_col]))
    except Exception:
        dates = None

    cols = [c for c in df.columns if c != date_col]
    col = _resolve_channel(channel, cols)
    raw = df[[col]].values.astype(np.float64)
    n = len(raw)
    blocks = block_geometry(n, n_blocks)

    fit_idx = [i for i in range(len(blocks)) if i not in set(exclude)]
    on_all = not fit_idx
    if on_all:
        fit_idx = list(range(len(blocks)))
    if scale:
        fit_on = np.concatenate([raw[a:b] for a, b in (blocks[i] for i in fit_idx)])
        scaler = StandardScaler().fit(fit_on)
        values = scaler.transform(raw)
    else:
        scaler, values = None, raw.copy()

    stamps = (_time_features(dates) if dates is not None and len(dates) == n
              else np.zeros((n, 4), dtype=np.float32))
    return dict(name=data, channel=str(channel), col=col, n=n, blocks=blocks,
                excluded=sorted(set(exclude)), scaler_blocks=fit_idx,
                scaler_on_all=on_all, values=values.astype(np.float32),
                raw=raw, dates=dates, stamps=stamps, scaler=scaler)


# ---------------------------------------------------------------------------
# A training pool: the blocks of one source a run may train on
# ---------------------------------------------------------------------------

class MultiSpanDataset(Dataset):
    """Sliding windows over several spans of one series, indexed as one dataset.

    A training pool is non-contiguous whenever the source shares a dataset with
    val or test — those blocks are cut out of the middle — so a pool is a list of
    spans rather than one. Windows never cross a span border.
    """

    def __init__(self, spans):
        self.spans = [s for s in spans if len(s) > 0]
        self.cum = np.cumsum([len(s) for s in self.spans]) if self.spans else \
            np.array([], dtype=int)
        self.enc_in = self.spans[0].enc_in if self.spans else 1
        self.C = self.enc_in
        self.N = len(self)
        self.seq_len = self.spans[0].seq_len if self.spans else 0
        self.pred_len = self.spans[0].pred_len if self.spans else 0
        # `span` is the outer bound, for reporting; `block_spans` is the truth.
        self.span = (self.spans[0].span[0], self.spans[-1].span[1]) if self.spans \
            else (0, 0)

    def __len__(self):
        return int(self.cum[-1]) if len(self.cum) else 0

    def _locate(self, i):
        j = int(np.searchsorted(self.cum, i, side='right'))
        return self.spans[j], i - (int(self.cum[j - 1]) if j else 0)

    def __getitem__(self, i):
        span, k = self._locate(int(i))
        return span[k]

    @property
    def block_spans(self):
        return [s.span for s in self.spans]

    def window_array(self, on='xy', pool=None, indices=None):
        """[N, T, C] stack of these windows, evenly spread if subsampled.

        Same signature as `SpanDataset.window_array` so val, test and a training
        pool are all read the same way by `source_gap.py`.
        """
        idx = np.arange(len(self)) if indices is None else np.asarray(indices)
        if len(idx) == 0:
            return None
        if pool is not None and len(idx) > pool:
            idx = idx[(np.arange(pool) * len(idx) // pool).astype(int)]
        L = self.seq_len + self.pred_len
        out = []
        for i in idx:
            span, k = self._locate(int(i))
            if on == 'x':
                out.append(span.data_x[k:k + self.seq_len])
            elif on == 'y':
                out.append(span.data_x[k + self.seq_len:k + L])
            else:
                out.append(span.data_x[k:k + L])
        return np.stack(out).astype(np.float64)


# ---------------------------------------------------------------------------
# Budgeting
# ---------------------------------------------------------------------------

def pick_indices(n, k, mode='even', rng=None):
    """`k` window indices out of `n`, evenly spread (default) or at random.

    Even spreading matters: windows are ordered in time, so the first `k` of a
    source would describe one sub-era of it instead of the source.
    """
    if k >= n:
        return np.arange(n)
    if mode == 'random':
        rng = rng or np.random.default_rng(0)
        return np.sort(rng.choice(n, k, replace=False))
    # floor(i*n/k) rather than linspace: for k <= n consecutive values differ by
    # at least 1, so this returns exactly k distinct indices. linspace().astype
    # can collide near k == n and would hand back a short arm — which would break
    # the one invariant the whole ablation rests on, silently.
    return (np.arange(k) * n // k).astype(int)


def _split_budget(total, weights):
    """Split `total` windows across a mixture's sources by weight, exactly.

    Largest-remainder, so the parts sum to `total` and no source is rounded to
    zero windows while its weight says it should be in the arm.
    """
    w = np.asarray(weights, dtype=float)
    if total < len(w):
        raise SystemExit(
            f'budget of {total} windows cannot be split across {len(w)} sources — '
            'every source in a mixture must get at least one window. Raise '
            '--budget, or drop a source from the arm.')
    share = w / w.sum() * total
    parts = np.floor(share).astype(int)
    parts = np.maximum(parts, 1)
    while parts.sum() > total and parts.max() > 1:
        parts[np.argmax(parts)] -= 1
    for i in np.argsort(-(share - np.floor(share))):
        if parts.sum() >= total:
            break
        parts[i] += 1
    return parts.tolist()


# ---------------------------------------------------------------------------
# The bundle
# ---------------------------------------------------------------------------

class SourceAblation:
    """One fixed test block, a set of val blocks, one training pool per source.

    Built once; `for_run(arm, val)` then returns (train_ds, val_ds, test_ds) for
    a run without rebuilding anything. The sweep is arms x vals, so the same
    object serves a one-corpus/many-vals study and a many-corpora/one-val one.
    """

    def __init__(self, vals, test, arms, seq_len=96, label_len=48, pred_len=96,
                 n_blocks=10, dataset_path=None, cache_dir=CACHE_DIR,
                 budget='min', budget_mode='even', seed=0, overlap='truncate',
                 scale='self', context=False):
        self.seq_len, self.label_len, self.pred_len = seq_len, label_len, pred_len
        self.n_blocks, self.context, self.overlap = n_blocks, context, overlap
        self.budget_mode, self.seed = budget_mode, seed
        self.enc_in = 1
        self.vals = vals if isinstance(vals, collections.OrderedDict) else \
            (collections.OrderedDict(vals) if isinstance(vals, dict) else
             parse_vals(vals, 'val'))
        self.val_names = list(self.vals)
        # The first val is the *primary*: what a caller that has not asked for a
        # particular one gets, and what drives training in --val_mode score. Kept
        # as `self.val` / `self.val_ds` so single-val callers (run_select.py) and
        # every reader of an older results.json keep working unchanged.
        self.val = self.vals[self.val_names[0]]
        self.test = test
        self.val_blocks_by_name = collections.OrderedDict(
            (name, set(range(*resolve_span(sel, n_blocks, f'val {name}'))))
            for name, sel in self.vals.items())
        self.val_blocks = self.val_blocks_by_name[self.val_names[0]]
        self.test_blocks = set(range(*resolve_span(test, n_blocks, 'test')))
        # Only an overlap *on the same series* is leakage. Block 9 of ETTh2 and
        # block 9 of ETTh1 share an index and nothing else, and with a set of
        # vals that collision is the common case rather than the exotic one.
        for name, sel in self.vals.items():
            clash = self.val_blocks_by_name[name] & self.test_blocks
            if clash and (sel.data, str(sel.channel)) == (test.data, str(test.channel)):
                raise SystemExit(
                    f'val {name!r} and test overlap on blocks {sorted(clash)} of '
                    f'{sel.data}:{sel.channel} — the reported number would be '
                    'measured partly on the data used to pick the epoch.')

        self._series = {}     # (data, channel) -> series dict
        self._pools = {}      # arm-source key -> MultiSpanDataset
        self.scale = scale
        self.dataset_path, self.cache_dir = dataset_path, cache_dir

        # --- the evaluated ranges: what every source is scored against -------
        self.val_ds_by_name = collections.OrderedDict(
            (name, self._eval_dataset(sel, f'val {name}'))
            for name, sel in self.vals.items())
        self.val_ds = self.val_ds_by_name[self.val_names[0]]
        self.test_ds = self._eval_dataset(test, 'test')

        # --- one pool per source selector -----------------------------------
        self.arms = collections.OrderedDict(arms)
        self.skipped = {}
        for name, sels in list(self.arms.items()):
            for sel in sels:
                self._ensure_pool(sel)

        # --- budget: the same window count for every source -----------------
        avail = {name: sum(len(self._pools[_pool_key(s)]) for s in sels)
                 for name, sels in self.arms.items()}
        for k in [k for k, v in avail.items() if v == 0]:
            self.skipped[k] = 'no usable windows'
            del self.arms[k], avail[k]
        if not self.arms:
            held = {d: sorted(self._evaluated_blocks(d))
                    for d in {sel.data for sels in arms.values() for sel in sels}}
            raise SystemExit(
                'every training source ended up empty. Check the block ranges '
                f'against seq_len+pred_len = {seq_len + pred_len}, and check '
                '--overlap: a source drawn from a val or test dataset loses the '
                'union of every val block and the test block, which for this '
                f'study is {held}. With many vals over one series that can be the '
                'whole series — train on another dataset, narrow --val, or pass '
                '--overlap allow.')

        # The scaler fallback above is only safe while nothing trains on the
        # series it applied to. That is guaranteed by construction — a series
        # with no unevaluated block has no pool — but it is guaranteed by two
        # facts in two places, so it is checked rather than assumed.
        for name, sels in self.arms.items():
            for sel in sels:
                ser = self._series[(sel.data, str(sel.channel))]
                if ser['scaler_on_all'] and len(self._pools[_pool_key(sel)]):
                    raise SystemExit(
                        f'{sel.data}:{sel.channel} is evaluated on every one of '
                        f'its {self.n_blocks} blocks, so its scaler had to be fit '
                        'on all of them — but training source '
                        f'{name!r} still draws {len(self._pools[_pool_key(sel)])} '
                        'windows from it, which would put test statistics into '
                        'the training units. Use --overlap truncate (the '
                        'default), or leave a block out of --val.')

        if budget in ('min', None):
            self.budget, self.budget_from = min(avail.values()), min(avail, key=avail.get)
        elif budget == 'max':
            self.budget, self.budget_from = max(avail.values()), max(avail, key=avail.get)
        else:
            self.budget, self.budget_from = int(budget), 'explicit'
        if self.budget < 1:
            raise SystemExit(f'budget resolved to {self.budget} windows')

        # --- realise each source's training set -----------------------------
        rng = np.random.default_rng(seed)
        self.arm_info = collections.OrderedDict()
        self.arm_train = {}
        for name, sels in self.arms.items():
            parts = _split_budget(self.budget, [s.weight for s in sels])
            subsets, rows = [], []
            for sel, want in zip(sels, parts):
                pool = self._pools[_pool_key(sel)]
                ser = self._series[(sel.data, str(sel.channel))]
                idx = pick_indices(len(pool), want, budget_mode, rng)
                subsets.append(Subset(pool, idx.tolist()))
                rows.append(dict(data=sel.data, channel=sel.channel, column=ser['col'],
                                 weight=sel.weight, asked=list(pool.asked),
                                 blocks=pool.kept_blocks,
                                 dropped_blocks=pool.dropped_blocks,
                                 label=span_label(*pool.asked),
                                 n_available=len(pool), n_used=int(len(idx))))
            ds = subsets[0] if len(subsets) == 1 else _ConcatSubset(subsets)
            ds.enc_in = self.enc_in
            self.arm_train[name] = ds
            self.arm_info[name] = dict(name=name, sources=rows,
                                       n_train_windows=len(ds))
        self.arm_names = list(self.arms)

    # -- series and pools -------------------------------------------------

    def _evaluated_blocks(self, data):
        """Which blocks of `data` are evaluated on, and so may not be trained on.

        Channel-agnostic on purpose: another channel of the same dataset covers
        the same wall-clock period as the test range, so training on it is
        training on contemporaneous knowledge of the answer.

        The union over *every* val in the study, not the val of the run in
        progress. Both things this set feeds — the scaler fit and the training
        pool — have to be one fixed object across the sweep, or each val would
        measure the same test block in different units and against a different
        corpus, and the comparison across vals would be meaningless.
        """
        out = set()
        for name, sel in self.vals.items():
            if sel.data == data:
                out |= self.val_blocks_by_name[name]
        if self.test.data == data:
            out |= self.test_blocks
        return out

    def _series_for(self, data, channel):
        key = (data, str(channel))
        if key not in self._series:
            self._series[key] = load_series(
                data, channel, self.dataset_path, self.cache_dir,
                n_blocks=self.n_blocks, exclude=self._evaluated_blocks(data),
                scale=(self.scale != 'none'))
        return self._series[key]

    def _span_ds(self, ser, span):
        return SpanDataset(ser['values'], ser['stamps'], span, self.seq_len,
                           self.label_len, self.pred_len, self.context)

    def _multi(self, ser, block_ids):
        return MultiSpanDataset([self._span_ds(ser, ser['blocks'][i])
                                 for i in block_ids])

    def _eval_dataset(self, sel, what):
        ser = self._series_for(sel.data, sel.channel)
        a, b = resolve_span(sel, len(ser['blocks']), what)
        ds = self._multi(ser, range(a, b))
        if len(ds) == 0:
            raise SystemExit(
                f'the {what} range {span_label(a, b)} of {sel.data}:{sel.channel} '
                f'spans {ds.span[1] - ds.span[0]} steps but a window needs '
                f'seq_len+pred_len = {self.seq_len + self.pred_len}. Widen the '
                'range, use fewer --n_blocks, or shorten the horizon.')
        ds.asked = (a, b)
        ds.kept_blocks = list(range(a, b))
        return ds

    def _ensure_pool(self, sel):
        key = _pool_key(sel)
        if key in self._pools:
            return
        ser = self._series_for(sel.data, sel.channel)
        a, b = resolve_span(sel, len(ser['blocks']), 'train source')
        drop = set() if self.overlap == 'allow' else \
            (self._evaluated_blocks(sel.data) & set(range(a, b)))
        if drop and self.overlap == 'error':
            raise SystemExit(
                f'training source {sel.data}:{sel.channel} {span_label(a, b)} '
                f'covers blocks {sorted(drop)}, which some val or test is measured '
                "on (the union over every val in the study, not just one run's). "
                '--overlap truncate (the default) drops those blocks from its '
                'pool; --overlap allow trains on them anyway.')
        keep = [i for i in range(a, b) if i not in drop]
        pool = self._multi(ser, keep)
        pool.asked = (a, b)
        pool.kept_blocks = keep
        pool.dropped_blocks = sorted(drop)
        self._pools[key] = pool

    # -- the run view -----------------------------------------------------

    def for_run(self, name, val=None):
        """(train_ds, val_ds, test_ds) for one cell of the arms x vals sweep.

        `val=None` means the primary — the first one the study named.
        """
        if name not in self.arm_train:
            raise SystemExit(f'no training source {name!r}; have {self.arm_names}')
        if val is None:
            val = self.val_names[0]
        if val not in self.val_ds_by_name:
            raise SystemExit(f'no val {val!r}; have {self.val_names}')
        return self.arm_train[name], self.val_ds_by_name[val], self.test_ds

    def for_arm(self, name):
        """(train_ds, val_ds, test_ds) against the primary val."""
        return self.for_run(name, None)

    def windows(self, name, on='xy', pool=2000):
        """[N, T, 1] stack of the windows source `name` actually trains on.

        Reads the same subsampled indices the training set uses, so the distance
        `source_gap.py` measures is a distance between the corpora that were
        trained on, not between the full series they were drawn from.
        """
        parts_in = resolve_window_parts(self.arm_train[name])
        if not parts_in:
            return None
        per = max(1, pool // len(parts_in)) if pool else None
        parts = []
        for base, idx in parts_in:
            if len(idx) == 0:
                continue
            take = idx if per is None or len(idx) <= per else \
                idx[(np.arange(per) * len(idx) // per).astype(int)]
            W = base.window_array(on=on, indices=take)
            if W is not None:
                parts.append(W)
        return np.concatenate(parts, axis=0) if parts else None

    # -- reporting --------------------------------------------------------

    def _eval_meta(self, sel, ds, name=None):
        ser = self._series[(sel.data, str(sel.channel))]
        a, b = ds.asked
        return dict(name=name, data=sel.data, channel=sel.channel, column=ser['col'],
                    start=a, end=b, label=span_label(a, b), blocks=ds.kept_blocks,
                    n_blocks=self.n_blocks, n=ser['n'],
                    span=list(ds.span), block_spans=[list(x) for x in ds.block_spans],
                    n_windows=len(ds))

    def val_meta(self, name=None):
        name = self.val_names[0] if name is None else name
        return self._eval_meta(self.vals[name], self.val_ds_by_name[name], name)

    def meta(self):
        # `val` is the primary, kept alongside `vals` so a single-val study reads
        # exactly as it did before this file learned about sets of them.
        return dict(val=self.val_meta(),
                    vals=collections.OrderedDict(
                        (name, self.val_meta(name)) for name in self.val_names),
                    test=self._eval_meta(self.test, self.test_ds),
                    n_blocks=self.n_blocks)

    def summary(self):
        return [self.arm_info[n] for n in self.arm_names]

    def print_summary(self):
        m = self.meta()
        for name in self.val_names:
            b = m['vals'][name]
            tag = 'val' if len(self.val_names) == 1 else f'val {name}'
            print(f'{tag:<24} {b["data"]}:{b["channel"]}({b["column"]})  {b["label"]}'
                  f' of {b["n_blocks"]} blocks  span{tuple(b["span"])}  '
                  f'{b["n_windows"]:,} windows', flush=True)
        b = m['test']
        print(f'{"test":<24} {b["data"]}:{b["channel"]}({b["column"]})  {b["label"]}'
              f' of {b["n_blocks"]} blocks  span{tuple(b["span"])}  '
              f'{b["n_windows"]:,} windows', flush=True)
        print(f'budget {self.budget:,} windows per source  ({self.budget_from},'
              f' {self.budget_mode})   '
              f'{len(self.arm_names)} sources x {len(self.val_names)} vals',
              flush=True)
        for (data, ch), ser in self._series.items():
            if ser['scaler_on_all']:
                print(f'  NOTE  {data}:{ch} is evaluated on all '
                      f'{self.n_blocks} blocks, so its scaler is fit on the whole '
                      'series rather than on a held-out region. Nothing trains on '
                      'it, and the scaler is the same for every run, so no '
                      'comparison here is affected.', flush=True)
        for name in self.arm_names:
            info = self.arm_info[name]
            print(f'  {name:<26} {info["n_train_windows"]:>8,}w', flush=True)
            for s in info['sources']:
                drop = (f'  [P{",P".join(map(str, s["dropped_blocks"]))} held out]'
                        if s['dropped_blocks'] else '')
                w = f'  w={s["weight"]:g}' if len(info['sources']) > 1 else ''
                print(f'      {s["data"]}:{s["channel"]}({s["column"]})  {s["label"]}'
                      f'  {len(s["blocks"])} blocks  {s["n_used"]:,}/'
                      f'{s["n_available"]:,}{w}{drop}', flush=True)
        for name, why in self.skipped.items():
            print(f'  {name:<26} SKIPPED — {why}', flush=True)


def _pool_key(sel):
    """Pools are shared between arms only when the selector is identical."""
    return (sel.data, str(sel.channel), sel.start, sel.end)


def resolve_window_parts(ds, sel=None):
    """[(dataset that can build windows, absolute indices into it)] for `ds`.

    A training set is wrapped to whatever depth the study needs: a Subset of a
    span dataset for the budget, a _ConcatSubset when an arm mixes sources, and
    another Subset on top of either when `restricted_arm` narrows it to an
    offline-selected pool. Unwrapping exactly one level — which is what this
    used to do — breaks the moment two of those stack, with an
    `AttributeError` from whatever the second layer turned out to be.

    Recursive, so any nesting resolves: Subset composes its indices into the
    layer below, _ConcatSubset splits them across its parts by the cumulative
    offsets, and a dataset that can build windows itself terminates it.
    """
    if hasattr(ds, 'window_array'):
        n = len(ds)
        return [(ds, np.arange(n) if sel is None else np.asarray(sel))]
    if isinstance(ds, Subset):
        idx = np.asarray(ds.indices)
        return resolve_window_parts(ds.dataset,
                                    idx if sel is None else idx[np.asarray(sel)])
    if isinstance(ds, _ConcatSubset):
        cum = np.concatenate(([0], np.asarray(ds.cum)))
        sel = np.arange(len(ds)) if sel is None else np.asarray(sel)
        out = []
        for i, part in enumerate(ds.subsets):
            m = (sel >= cum[i]) & (sel < cum[i + 1])
            if m.any():
                out += resolve_window_parts(part, sel[m] - cum[i])
        return out
    raise TypeError(
        f'cannot build windows from {type(ds).__name__}: it is neither a '
        'Subset, a _ConcatSubset, nor a dataset exposing window_array()')


class _ConcatSubset(Dataset):
    """ConcatDataset over Subsets, keeping the parts reachable for `windows()`."""

    def __init__(self, subsets):
        self.subsets = subsets
        self.cum = np.cumsum([len(s) for s in subsets])
        self.enc_in = getattr(subsets[0].dataset, 'enc_in', 1)
        self.C = self.enc_in
        self.N = len(self)

    def __len__(self):
        return int(self.cum[-1])

    def __getitem__(self, i):
        i = int(i)
        j = int(np.searchsorted(self.cum, i, side='right'))
        return self.subsets[j][i - (int(self.cum[j - 1]) if j else 0)]


# ---------------------------------------------------------------------------
# Provider injection — identical mechanism to ablation_data
# ---------------------------------------------------------------------------

def make_provider(bundle: SourceAblation, arm: str, val: str = None):
    """A drop-in `univariate_data_provider` / `multi_data_provider`.

    'train' is the arm's pool, 'val' is the run's val block — which is what every
    guiding path in the guided methods reads, so GREATS selects foreign training
    windows against target-domain guidance — and 'test' is the fixed test block.
    `val=None` is the primary val, for a caller that does not sweep them.
    """
    train_ds, val_ds, test_ds = bundle.for_run(arm, val)
    by_flag = {'train': train_ds, 'val': val_ds, 'test': test_ds}

    def provider(args, flag, data_attr='data'):
        if flag not in by_flag:
            raise ValueError(f'flag must be train/val/test, got {flag!r}')
        ds = by_flag[flag]
        ds.enc_in = bundle.enc_in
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


@contextlib.contextmanager
def restricted_arm(bundle: SourceAblation, arm: str, positions):
    """Temporarily narrow one arm's training set to a chosen subset of itself.

    `make_provider` reads `bundle.arm_train[arm]` when it builds the loader, so
    swapping that entry for the duration of a run is what points an unmodified
    training script at a pre-selected subset — no training script has to learn
    what a subset is, and `--select_ratio 1.0` then means "train on all of what
    you were given", which is exactly the semantics an offline selection wants.

    `positions` index the arm's *training set* (0..len-1), which is what
    `source_subset.py` records. Restored on the way out for the same reason
    `patched_providers` restores: every cell of the sweep runs in one process,
    and a leaked narrowing would silently train the next arm on this one's
    subset.
    """
    ds = bundle.arm_train[arm]
    n = len(ds)
    pos = np.asarray(sorted({int(i) for i in positions}), dtype=int)
    if len(pos) == 0:
        raise SystemExit(f'{arm!r}: the subset is empty; re-run the `subset` stage')
    if pos.min() < 0 or pos.max() >= n:
        raise SystemExit(
            f'{arm!r}: the subset names window {pos.max()} of a {n}-window '
            'training set, so it was built against a different study (a '
            'different budget or block geometry). Re-run the `subset` stage '
            'against this one.')
    sub = Subset(ds, pos.tolist())
    sub.enc_in = getattr(ds, 'enc_in', bundle.enc_in)
    bundle.arm_train[arm] = sub
    try:
        yield sub
    finally:
        bundle.arm_train[arm] = ds


@contextlib.contextmanager
def patched_providers(bundle: SourceAblation, arm: str, val: str = None):
    """Point the training scripts' providers at one (arm, val), then restore them.

    Restoring matters: the runner trains every cell of the sweep in one process,
    so a leaked patch would silently give the next run this one's training pool
    or this one's val block.
    """
    provider = make_provider(bundle, arm, val)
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


# ---------------------------------------------------------------------------
# The study, as command-line flags
# ---------------------------------------------------------------------------
#
# Defined here rather than in either stage because source_gap.py and
# run_source.py must build *the same* study object from *the same* flags: if they
# disagree about the budget or the block geometry, the x and y axes of every
# figure describe different corpora and nothing downstream can tell.

def add_study_args(p):
    """The flags that define the study — shared verbatim by both stages."""
    p.add_argument('--val', dest='val_specs', type=str, nargs='+', default=None,
                   metavar='DATASET:CHANNEL:START:END',
                   help='What early stopping and model selection read, e.g. '
                        'ETTh1:OT:8:9. START and END are block indices over the '
                        'n_blocks equal chronological blocks of that series, start '
                        'inclusive and end exclusive; a single number means one '
                        'block. Takes any number of them, and every training '
                        'source is run against each: "--train A B --val v1 v2" is '
                        'four runs per method per seed. NAME= labels one. May also '
                        'be given as "val" in --train_config — a bare selector, a '
                        'list of them, or a {name: selector} object.')
    p.add_argument('--test', dest='test_spec', type=str, default=None,
                   metavar='DATASET:CHANNEL:START:END',
                   help='What the reported number is measured on, e.g. '
                        'ETTh1:OT:9:10. Same form as --val.')
    p.add_argument('--train', type=str, nargs='+', default=None,
                   metavar='DATASET:CHANNEL[:START:END]',
                   help='One training source per entry — one run each. The block '
                        'range is optional and defaults to the whole series. Two '
                        'extras when a study needs them: NAME= labels a source, and '
                        '"+" joins selectors into one mixture whose budget is split '
                        'between them ("@w" weights that split).')
    p.add_argument('--train_config', type=str, default=None,
                   help='JSON study: {"val": ["ETTh1","OT","8:9"], "test": '
                        '["ETTh1","OT","9:10"], "train": [["ETTh1","OT","0:8"], '
                        '["ETTh2",3], ...]}. --val/--test/--train override the file.')
    p.add_argument('--n_blocks', type=int, default=10,
                   help='Equal chronological blocks each series is cut into, which '
                        'is what a --val/--test SPLIT indexes. 10 matches the '
                        'guiding-set ablation, where block 9 is test.')
    p.add_argument('--dataset_path', type=str, default=None)
    p.add_argument('--cache_dir', type=str,
                   default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--seq_len', type=int, default=96)
    p.add_argument('--label_len', type=int, default=48)
    p.add_argument('--pred_len', type=int, default=96)
    p.add_argument('--budget', type=str, default='min',
                   help='Training windows per source: min (the largest budget '
                        'every source can supply — the default, and the only '
                        'setting under which the sources are strictly comparable), '
                        'max, or a number.')
    p.add_argument('--budget_mode', type=str, default='even',
                   choices=['even', 'random'],
                   help='How an over-supplied source is cut down to budget. `even` '
                        'spreads the kept windows over the whole source; `random` '
                        'samples them.')
    p.add_argument('--budget_seed', type=int, default=0)
    p.add_argument('--overlap', type=str, default='truncate',
                   choices=['truncate', 'allow', 'error'],
                   help='What to do with a training source drawn from the val or '
                        'test dataset. truncate (default) drops those two blocks '
                        'from its pool, whatever channel it is; allow trains on them '
                        '(leaks test into training); error refuses.')
    p.add_argument('--scale', type=str, default='self', choices=['self', 'none'],
                   help='`self` fits a StandardScaler per series on the blocks that '
                        'are not evaluated on. `none` feeds raw units, which across '
                        'datasets the model cannot balance.')
    p.add_argument('--context', action='store_true',
                   help="Let each block's first window reach seq_len steps into the "
                        'previous block (the dataset.py convention). Off by default '
                        'so a training block never reads into val or test.')
    return p


def build_bundle(args):
    """The study object both stages build from the same flags."""
    arms, vals, test = load_study(args.train_config, args.train,
                                  args.val_specs, args.test_spec)
    return SourceAblation(
        vals, test, arms, seq_len=args.seq_len, label_len=args.label_len,
        pred_len=args.pred_len, n_blocks=args.n_blocks,
        dataset_path=args.dataset_path, cache_dir=args.cache_dir,
        budget=args.budget, budget_mode=args.budget_mode, seed=args.budget_seed,
        overlap=args.overlap, scale=args.scale, context=args.context)


def val_slug(bundle, name):
    """A filesystem-safe tag for one val — its run directory and its figure dir.

    An auto-named val (the common case: nobody labelled it) is named after what
    it selects rather than after the selector string, so the directory reads
    `ETTh1_chOT_P7` rather than `ETTh1-OT-7-8`.
    """
    m = bundle.val_meta(name)
    auto = sel_name(bundle.vals[name]) == name
    return slug(f'{m["data"]}_ch{m["channel"]}_{m["label"]}' if auto else name)


def target_slug(vals, test, n_blocks=10):
    """A directory name that identifies the target, since that is what makes two
    studies incomparable: src_<test dataset>_ch<channel>_val<range>_test<range>.

    One setting, one directory. The name is a plain description of the target and
    nothing else — no digest, no run counter — so re-running the same train/val/
    test lands back in the folder that already holds its results and extends
    them, which is the whole point of the merge in `run_source.main`. It is built
    only from what the target *is*: the val block range, how many vals, and the
    test block. Reordering the vals, renaming them, or changing the training
    sources does not move the directory, because none of those change what is
    being measured.

    A set of vals collapses to its span and its count (`valP0-P8x9`), which two
    genuinely different val sets can in principle share — {P0,P1,P4} and
    {P0,P2,P4} both read `P0-P4x3`. That is left ambiguous on purpose rather than
    disambiguated with a hash: the hash cost every study a meaningless suffix and
    silently forked the directory whenever anything trivial changed, while the
    collision it guarded against is caught for real by the study-identity check
    in `run_source.main`, which compares the actual val set before merging.

    Takes selectors rather than a built study, and resolves the block ranges
    itself, so `SOURCE.sh` can name the output directory before anything is
    loaded and still be certain it is the directory the stages will write to.
    """
    def lab(sel, what='val'):
        return span_label(*resolve_span(sel, n_blocks, what))

    vm = list(vals.values())
    tl = lab(test, 'test')
    same_series = len({(x.data, str(x.channel)) for x in vm}) == 1

    if same_series:
        spans = [resolve_span(x, n_blocks, 'val') for x in vm]
        span = span_label(min(a for a, _ in spans), max(b for _, b in spans))
        # `x<n>` only when there is more than one, so a single-val study keeps
        # exactly the name it has always had.
        vtag = span + (f'x{len(vm)}' if len(vm) > 1 else '')
        v = vm[0]
        tag = f'{test.data}_ch{test.channel}_val{vtag}_test{tl}' \
            if (v.data, str(v.channel)) == (test.data, str(test.channel)) else \
            f'{test.data}_ch{test.channel}_{tl}_val_{v.data}_ch{v.channel}_{vtag}'
    else:
        tag = f'{test.data}_ch{test.channel}_test{tl}_{len(vm)}vals'
    return f'src_{slug(tag)}'


def study_slug(bundle):
    """`target_slug` for a study that has already been built."""
    return target_slug(bundle.vals, bundle.test, bundle.n_blocks)


def default_out_dir(args, bundle):
    return os.path.join(MODEL_DIR, 'ablation', study_slug(bundle))
