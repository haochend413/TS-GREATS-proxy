"""Sliding windows over explicit spans of an already-scaled series.

Three things live here, and they are the only place in the package that knows
what a "window" is:

    SpanDataset       windows inside one contiguous span
    MultiSpanDataset  several spans indexed as one dataset, for a training pool
                      that lost its middle blocks to val/test
    window_array      the same windows as a plain [N, T, C] array, which is what
                      every distance and every selector actually reads

A window is `[x ; y[-pred_len:]]` of shape `[seq_len + pred_len, C]` under
`on='xy'`, which is exactly what the training loop concatenates when it records
what it trained on — so a recorded corpus and a val block are the same kind of
array and can be compared directly.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, Subset


class SpanDataset(Dataset):
    """Windows over one span, returning the four-tuple the training loop wants.

    `context=True` lets the span's first window reach `seq_len` steps into what
    precedes it. Off by default, so a training block never reads into the val or
    test block that follows it.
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

    def __len__(self):
        return max(0, len(self.data_x) - self.seq_len - self.pred_len + 1)

    def __getitem__(self, index):
        s_begin = int(index)
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
        return (
            torch.tensor(self.data_x[s_begin:s_end], dtype=torch.float32),
            torch.tensor(self.data_y[r_begin:r_end], dtype=torch.float32),
            torch.tensor(self.data_stamp[s_begin:s_end], dtype=torch.float32),
            torch.tensor(self.data_stamp[r_begin:r_end], dtype=torch.float32),
        )

    def window_array(self, on='xy', pool=None, indices=None):
        """[N, T, C] stack of these windows, evenly spread if subsampled."""
        idx = np.arange(len(self)) if indices is None else np.asarray(indices)
        if len(idx) == 0:
            return None
        if pool is not None and len(idx) > pool:
            idx = idx[(np.arange(pool) * len(idx) // pool).astype(int)]
        L = self.seq_len + self.pred_len
        if on == 'x':
            W = np.stack([self.data_x[i:i + self.seq_len] for i in idx])
        elif on == 'y':
            W = np.stack([self.data_x[i + self.seq_len:i + L] for i in idx])
        else:
            W = np.stack([self.data_x[i:i + L] for i in idx])
        return W.astype(np.float64)


class WindowSubset(Subset):
    """A fixed window subset that retains the window-array interface."""

    def __init__(self, dataset, indices):
        super().__init__(dataset, np.asarray(indices, dtype=int).tolist())
        for key in ('enc_in', 'seq_len', 'pred_len', 'span', 'asked', 'kept_blocks'):
            setattr(self, key, getattr(dataset, key))
        self.n_available = len(dataset)

    def window_array(self, on='xy', pool=None, indices=None):
        selected = np.asarray(self.indices)
        if indices is not None:
            selected = selected[np.asarray(indices, dtype=int)]
        return self.dataset.window_array(on=on, pool=pool, indices=selected)


class MultiSpanDataset(Dataset):
    """Several spans of one series, indexed as one dataset.

    A training pool is non-contiguous whenever its source shares a dataset with
    val or test — those blocks are cut out of the middle — so a pool is a list of
    spans rather than one. Windows never cross a span border.
    """

    def __init__(self, spans):
        self.spans = [s for s in spans if len(s) > 0]
        self.cum = (np.cumsum([len(s) for s in self.spans]) if self.spans
                    else np.array([], dtype=int))
        self.enc_in = self.spans[0].enc_in if self.spans else 1
        self.seq_len = self.spans[0].seq_len if self.spans else 0
        self.pred_len = self.spans[0].pred_len if self.spans else 0
        self.span = ((self.spans[0].span[0], self.spans[-1].span[1])
                     if self.spans else (0, 0))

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
        """[N, T, C] stack, in the same convention `SpanDataset` uses."""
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


class ConcatSubset(Dataset):
    """Several Subsets end to end, with the parts kept reachable.

    `torch.utils.data.ConcatDataset` would do the indexing, but it hides the
    parts, and `resolve_window_parts` has to be able to walk back down to
    something that can build a window array.
    """

    def __init__(self, subsets):
        self.subsets = subsets
        self.cum = np.cumsum([len(s) for s in subsets])
        self.enc_in = getattr(subsets[0].dataset, 'enc_in', 1)

    def __len__(self):
        return int(self.cum[-1])

    def __getitem__(self, i):
        i = int(i)
        j = int(np.searchsorted(self.cum, i, side='right'))
        return self.subsets[j][i - (int(self.cum[j - 1]) if j else 0)]


def resolve_window_parts(ds, sel=None):
    """[(dataset that can build windows, absolute indices into it)] for `ds`.

    A training set is wrapped to whatever depth the experiment needs: a Subset of
    a span dataset for the budget, a ConcatSubset when the corpus mixes sources,
    and another Subset on top of either when an offline selector narrows it.
    Recursive, so any nesting resolves.
    """
    if hasattr(ds, 'window_array'):
        n = len(ds)
        return [(ds, np.arange(n) if sel is None else np.asarray(sel))]
    if isinstance(ds, Subset):
        idx = np.asarray(ds.indices)
        return resolve_window_parts(ds.dataset,
                                    idx if sel is None else idx[np.asarray(sel)])
    if isinstance(ds, ConcatSubset):
        cum = np.concatenate(([0], np.asarray(ds.cum)))
        sel = np.arange(len(ds)) if sel is None else np.asarray(sel)
        out = []
        for i, part in enumerate(ds.subsets):
            m = (sel >= cum[i]) & (sel < cum[i + 1])
            if m.any():
                out += resolve_window_parts(part, sel[m] - cum[i])
        return out
    raise TypeError(f'cannot build windows from {type(ds).__name__}')


def windows_of(ds, on='xy', pool=None, positions=None):
    """[N, T, C] for any training set, optionally restricted to `positions`.

    `positions` index `ds` itself (0..len-1), which is what every selector in
    this package names, so the array comes back in the order the positions were
    given and a caller can map row i of it straight back to `positions[i]`.
    """
    if positions is not None:
        pos = np.asarray(positions, dtype=int)
        parts = resolve_window_parts(ds, pos)
    else:
        parts = resolve_window_parts(ds)
    W = []
    for base, idx in parts:
        if len(idx) == 0:
            continue
        got = base.window_array(on=on, indices=idx)
        if got is not None:
            W.append(got)
    if not W:
        return None
    out = np.concatenate(W, axis=0)
    if pool is not None and len(out) > pool:
        out = out[(np.arange(pool) * len(out) // pool).astype(int)]
    return out


class IndexedDataset(Dataset):
    """`ds` with its own position appended to every item.

    This is what lets the training loop know *which* windows a batch holds
    without hashing their contents: the loader hands back the positions along
    with the tensors, so "what did the selector keep" is answered exactly, for
    every selector, with no reconstruction.
    """

    def __init__(self, ds):
        self.ds = ds
        self.enc_in = getattr(ds, 'enc_in', 1)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return tuple(self.ds[int(i)]) + (int(i),)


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
    # can collide near k == n and would silently hand back a short corpus.
    return (np.arange(k) * n // k).astype(int)


def split_budget(total, weights):
    """Split `total` windows across a mixture's sources by weight, exactly."""
    w = np.asarray(weights, dtype=float)
    if total < len(w):
        raise SystemExit(
            f'a budget of {total} windows cannot be split across {len(w)} sources '
            '— each needs at least one window.')
    share = w / w.sum() * total
    parts = np.maximum(np.floor(share).astype(int), 1)
    while parts.sum() > total and parts.max() > 1:
        parts[np.argmax(parts)] -= 1
    for i in np.argsort(-(share - np.floor(share))):
        if parts.sum() >= total:
            break
        parts[i] += 1
    return parts.tolist()
