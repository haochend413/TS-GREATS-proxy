#!/usr/bin/env python3
"""Loader for the selection dumps written by `train_greats_savesamples.py` and
`train_greats_saga_savesamples.py`.

Both scripts write the same schema, so one loader reads either:

```json
{
  "meta":   {"script": ..., "n_train": ..., "batch_size": ..., "steps_logged": ...},
  "config": { ...vars(args)... },
  "index_map": {"fields": ["source", "channel", "window_start"],
                "rows": [["ETTh1", 0, 0], ...]},        # one row per dataset index
  "steps":  [{"global_step": 101, "epoch": 1, "step": 101, "active": true,
              "selected": [...], "abandoned": [...],
              "scores_selected": [...], "scores_abandoned": [...],
              "val_idx": [...]}]                        # val_idx: SAGA script only
}
```

Two ways to use it:

    from load_saved_samples import SavedSelection
    sel = SavedSelection('runs/greats/ETTh1/selection.json')

    sel.counts()                  # [n_train] how often each window was selected
    sel.provenance(12345)         # ('ETTh1', 3, 981) — source, channel, window start
    sel.frame()                   # flat list of per-step records for pandas
    ds = sel.dataset()            # rebuild the *exact* training dataset
    x, y, xm, ym = ds[12345]      # fetch the window itself

`dataset()` rebuilds from the saved config, so the indices line up only if the
data flags match — which they do by construction, since the config travels with
the dump. `--downsample`/`--random` are seeded, so the wrapper stack is
reproducible.

CLI summary:

    python load_saved_samples.py runs/greats/ETTh1/selection.json
    python load_saved_samples.py a.json b.json      # compare two dumps
"""

import sys
import os
import json
import bisect
import argparse
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Subset, ConcatDataset

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from data_provider.dataset import TSFMDataset, UnivariateTSFMDataset


# ---------------------------------------------------------------------------
# Window provenance — index -> (source, channel, window_start)
# ---------------------------------------------------------------------------

def resolve_window(dataset, idx: int):
    """Walk the wrapper stack to find where a training index actually came from.

    Handles Subset(--channels) ∘ Subset(--downsample) ∘ Subset(--random)
    ∘ ConcatDataset ∘ UnivariateTSFMDataset ∘ TSFMDataset, i.e. every stack
    `_data_provider` can build.

    For a TSFMDataset leaf the index *is* the window start (see its __getitem__),
    so the result is exact. Leaves with unresolvable geometry (e.g.
    WideFormatTSFMDataset, whose windows are concatenated across series) return
    a window_start of -1 rather than a wrong number.
    """
    ds   = dataset
    chan = -1
    while True:
        if isinstance(ds, Subset):
            idx = ds.indices[idx]
            ds  = ds.dataset
        elif isinstance(ds, UnivariateTSFMDataset):
            chan = idx % ds.C
            idx  = idx // ds.C
            ds   = ds.base
        elif isinstance(ds, ConcatDataset):
            i = bisect.bisect_right(ds.cumulative_sizes, idx)
            if i > 0:
                idx -= ds.cumulative_sizes[i - 1]
            ds = ds.datasets[i]
        elif hasattr(ds, 'base') and not isinstance(ds, TSFMDataset):
            ds = ds.base                      # _IndexedDataset and friends
        else:
            break

    name = getattr(ds, 'name', None) or type(ds).__name__
    if isinstance(ds, TSFMDataset):
        return name, int(chan), int(idx)
    return name, int(chan), -1


def build_index_map(dataset) -> dict:
    """{'fields': [...], 'rows': [[source, channel, window_start], ...]}."""
    rows = [list(resolve_window(dataset, i)) for i in range(len(dataset))]
    return {'fields': ['source', 'channel', 'window_start'], 'rows': rows}


# ---------------------------------------------------------------------------
# The loader
# ---------------------------------------------------------------------------

class SavedSelection:
    """One selection dump, with the dataset it came from."""

    def __init__(self, path: str):
        with open(path) as f:
            self.raw = json.load(f)
        self.path      = path
        self.meta      = self.raw.get('meta', {})
        self.config    = self.raw.get('config', {})
        self.steps     = self.raw.get('steps', [])
        self.index_map = self.raw.get('index_map')
        self.n_train   = int(self.meta.get('n_train', 0))
        self._dataset  = None

    # -- basics ------------------------------------------------------------

    def __len__(self):
        return len(self.steps)

    def active_steps(self):
        """Only the steps where the selection rule was actually applied."""
        return [s for s in self.steps if s.get('active')]

    def counts(self, which='selected') -> np.ndarray:
        """[n_train] how often each window was selected (or abandoned)."""
        out = np.zeros(max(self.n_train, 1), dtype=np.int64)
        for s in self.active_steps():
            idx = s.get(which, [])
            if idx:
                np.add.at(out, np.asarray(idx, dtype=np.int64), 1)
        return out

    def seen(self) -> np.ndarray:
        """[n_train] how often each window appeared in a batch at all."""
        return self.counts('selected') + self.counts('abandoned')

    def keep_rate(self) -> np.ndarray:
        """[n_train] selected / seen, NaN where never seen."""
        sel, seen = self.counts('selected'), self.seen()
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(seen > 0, sel / np.maximum(seen, 1), np.nan)

    # -- provenance --------------------------------------------------------

    def provenance(self, idx: int):
        """(source, channel, window_start) for a training index."""
        if self.index_map is None:
            return resolve_window(self.dataset(), idx)
        return tuple(self.index_map['rows'][idx])

    def provenance_array(self):
        """(sources [n], channels [n], starts [n]) as arrays."""
        if self.index_map is None:
            rows = [resolve_window(self.dataset(), i) for i in range(self.n_train)]
        else:
            rows = self.index_map['rows']
        src = np.array([r[0] for r in rows])
        ch  = np.array([r[1] for r in rows], dtype=np.int64)
        st  = np.array([r[2] for r in rows], dtype=np.int64)
        return src, ch, st

    # -- the data itself ---------------------------------------------------

    def dataset(self):
        """Rebuild the exact training dataset the run used."""
        if self._dataset is None:
            from train_greats import _data_provider
            args = argparse.Namespace(**self.config)
            ds, _ = _data_provider(args, 'train')
            if len(ds) != self.n_train:
                print(f'WARNING: rebuilt dataset has {len(ds):,} windows but the dump '
                      f'recorded {self.n_train:,} — indices may not line up.',
                      file=sys.stderr)
            self._dataset = ds
        return self._dataset

    def windows(self, indices):
        """Stack the actual (x, y) tensors for a list of training indices."""
        ds = self.dataset()
        xs, ys = [], []
        for i in indices:
            x, y, _, _ = ds[int(i)]
            xs.append(x)
            ys.append(y)
        return torch.stack(xs), torch.stack(ys)

    # -- flat view for analysis -------------------------------------------

    def frame(self):
        """Flat records: one row per (step, window), ready for pandas.

        Columns: global_step, epoch, kept (bool), index, score.
        """
        rows = []
        for s in self.active_steps():
            gs, ep = s['global_step'], s['epoch']
            for i, sc in zip(s.get('selected', []), s.get('scores_selected', [])):
                rows.append((gs, ep, True, i, sc))
            for i, sc in zip(s.get('abandoned', []), s.get('scores_abandoned', [])):
                rows.append((gs, ep, False, i, sc))
        return rows

    # -- summary -----------------------------------------------------------

    def summary(self) -> dict:
        act = self.active_steps()
        sel = self.counts('selected')
        seen = self.seen()
        n_sel = int(sel.sum())
        order = np.argsort(-sel)
        top10 = max(1, self.n_train // 10)
        scores = [x for s in act
                  for x in s.get('scores_selected', []) + s.get('scores_abandoned', [])]
        return {
            'path':            self.path,
            'script':          self.meta.get('script'),
            'steps_total':     len(self.steps),
            'steps_active':    len(act),
            'n_train':         self.n_train,
            'total_selections': n_sel,
            'windows_seen':    int((seen > 0).sum()),
            'windows_selected': int((sel > 0).sum()),
            'coverage_selected': float((sel > 0).sum() / max(1, self.n_train)),
            'mean_keep_rate':  float(np.nanmean(self.keep_rate())),
            'top10pct_share':  float(sel[order[:top10]].sum() / max(1, n_sel)),
            'max_count':       int(sel.max()) if self.n_train else 0,
            'score_mean':      float(np.mean(scores)) if scores else float('nan'),
            'score_frac_pos':  float(np.mean(np.asarray(scores) > 0)) if scores else float('nan'),
        }


def compare(a: 'SavedSelection', b: 'SavedSelection') -> dict:
    """Overlap between two dumps on the steps they share.

    Only meaningful if both runs saw the same batches (same seed / loader order);
    otherwise use the aggregate statistics instead. Jaccard is computed on the
    selected sets of matching global_step values.
    """
    by_a = {s['global_step']: s for s in a.active_steps()}
    by_b = {s['global_step']: s for s in b.active_steps()}
    shared = sorted(set(by_a) & set(by_b))
    jac, same_batch = [], 0
    for gs in shared:
        sa, sb = set(by_a[gs]['selected']), set(by_b[gs]['selected'])
        ba = set(by_a[gs]['selected']) | set(by_a[gs]['abandoned'])
        bb = set(by_b[gs]['selected']) | set(by_b[gs]['abandoned'])
        same_batch += int(ba == bb)
        union = sa | sb
        jac.append(len(sa & sb) / len(union) if union else 1.0)

    ca, cb = a.counts(), b.counts()
    n = min(len(ca), len(cb))
    corr = (float(np.corrcoef(ca[:n], cb[:n])[0, 1]) if n > 1 else float('nan'))
    return {
        'shared_steps':        len(shared),
        'identical_batches':   same_batch,
        'mean_jaccard':        float(np.mean(jac)) if jac else float('nan'),
        'min_jaccard':         float(np.min(jac)) if jac else float('nan'),
        'selection_count_corr': corr,
    }


def main():
    p = argparse.ArgumentParser(description='Summarise / compare selection dumps')
    p.add_argument('paths', nargs='+', help='one or two selection.json files')
    args = p.parse_args()

    sels = [SavedSelection(p_) for p_ in args.paths]
    for s in sels:
        print(f'\n=== {s.path} ===')
        for k, v in s.summary().items():
            print(f'  {k:20s} {v}')
        src, ch, st = s.provenance_array()
        cnt = s.counts()
        if len(src) and cnt.sum():
            by_src = Counter()
            for name, c in zip(src, cnt):
                by_src[name] += int(c)
            print('  selections by source:', dict(by_src))

    if len(sels) == 2:
        print('\n=== comparison ===')
        for k, v in compare(sels[0], sels[1]).items():
            print(f'  {k:22s} {v}')


if __name__ == '__main__':
    main()
