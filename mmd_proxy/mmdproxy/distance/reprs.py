"""What a window looks like to a distance.

A [N, T, C] stack of windows becomes a [N, D] matrix of points, and every
two-sample distance in this package is computed on that matrix. Which map you
choose decides what "these two corpora are far apart" means:

    raw    the scaled window flattened. Across datasets this is largely a
           statement about each series' own standardisation, so read it last.
    revin  after per-window instance normalisation — what the model actually
           sees, since every model in `mmdproxy.models` normalises each window
           before its backbone. The default, and the only representation in
           which two different datasets can be close at all.
    stats  interpretable per-window summaries: level, spread, trend, three
           autocorrelations and three spectral bands. Low-dimensional, which is
           what keeps the classifier two-sample test honest.

Add one by writing a function [N, T, C] -> [N, D] and putting it in `REPRS`.
"""

import numpy as np


def rep_raw(W):
    return W.reshape(len(W), -1)


def rep_revin(W, eps=1e-5):
    """Per-window instance normalisation — what the backbone sees."""
    m = W.mean(axis=1, keepdims=True)
    s = np.sqrt(W.var(axis=1, keepdims=True) + eps)
    return ((W - m) / s).reshape(len(W), -1)


def rep_history(W, seq_len, on='xy', eps=1e-5):
    """Normalize the whole example with history-only, per-channel statistics."""
    W = np.asarray(W, dtype=np.float64)
    if W.ndim != 3 or not 0 < seq_len <= W.shape[1]:
        raise ValueError('history normalization requires [N,T,C] windows and a valid seq_len')
    history = W[:, :seq_len]
    mean = history.mean(axis=1, keepdims=True)
    std = np.sqrt(history.var(axis=1, keepdims=True) + eps)
    normalized = (W - mean) / std
    if on == 'x':
        normalized = normalized[:, :seq_len]
    elif on == 'y':
        normalized = normalized[:, seq_len:]
    elif on != 'xy':
        raise ValueError(f'unknown window portion {on!r}')
    return normalized.reshape(len(W), -1)


def rep_stats(W):
    """Per-(window, channel) summaries: level, spread, trend, ACF, spectral bands."""
    N, T, C = W.shape
    t_c = np.arange(T) - (T - 1) / 2.0
    feats = []
    for c in range(C):
        x = W[:, :, c]
        mu, sd = x.mean(1), x.std(1)
        xc = x - mu[:, None]
        slope = (xc * t_c).sum(1) / (t_c ** 2).sum()
        denom = (xc ** 2).sum(1) + 1e-12
        acf = [(xc[:, :-k] * xc[:, k:]).sum(1) / denom for k in (1, 2, 4)]
        P = np.abs(np.fft.rfft(xc, axis=1)) ** 2
        tot = P.sum(1) + 1e-12
        b = max(1, P.shape[1] // 3)
        bands = [P[:, :b].sum(1) / tot, P[:, b:2 * b].sum(1) / tot,
                 P[:, 2 * b:].sum(1) / tot]
        feats += [mu, sd, slope] + acf + bands
    return np.stack(feats, axis=1)


REPRS = {'raw': rep_raw, 'revin': rep_revin, 'stats': rep_stats}


def represent(W, name='revin'):
    if name not in REPRS:
        raise SystemExit(f'unknown repr {name!r}; have {sorted(REPRS)}')
    if W is None:
        return None
    return REPRS[name](np.asarray(W, dtype=np.float64))


def finite_rows(R):
    """(R without its non-finite rows, the kept row indices).

    Some real channels carry NaN padding, and one such row poisons every kernel
    it appears in. Dropping them has to return the surviving indices too, or the
    positions a selector then reports address the wrong windows.
    """
    ok = np.isfinite(R).all(axis=1)
    return R[ok], np.flatnonzero(ok)
