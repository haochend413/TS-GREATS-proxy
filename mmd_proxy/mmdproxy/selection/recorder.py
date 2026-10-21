"""What a run actually trained on, written down.

The distances in `gap.json` describe the *pool* — the corpus before any selector
touched it. The claim the whole approach rests on is that a selector's
resampling of that pool lands closer to the target than the pool did, and there
is no way to check that without knowing which windows it kept.

Knowing is exact here, not reconstructed. The training loader is wrapped in
`IndexedDataset`, so every batch arrives with its corpus positions attached and a
selection is recorded as the positions it kept. (Recovering them by hashing
window contents — which is what one has to do when the loop cannot be changed —
breaks on any corpus with genuinely duplicate windows, and binary-valued channels
have thousands of them.)

Two things are stored per epoch:

    kept        the corpus positions, so set overlap with an offline subset is a
                set operation and the corpus can be rebuilt exactly
    scores      the selector's per-window score where it reported one, averaged
                over the times a window was seen. This is what makes the proxy
                question answerable as a correlation rather than only as an
                overlap: a gradient score and a kernel attraction are two
                rankings of the same windows.
"""

import collections

import numpy as np


class SelectionRecord:
    """Per-epoch positions and scores for one run."""

    def __init__(self, n_pool, n_epochs):
        self.n_pool = int(n_pool)
        self.n_epochs = int(n_epochs)
        self.kept = collections.defaultdict(list)        # epoch -> [positions]
        self.offered = collections.defaultdict(int)      # epoch -> windows seen
        self._score_sum = {}                             # epoch -> [n_pool]
        self._score_cnt = {}
        self.steps = collections.Counter()

    def observe(self, epoch, positions, kept_mask=None, scores=None,
                offered_positions=None):
        """One step. `positions` are the corpus positions kept by the selector.

        `offered_positions` and `scores` describe the *whole* batch the selector
        was shown — a score is only interpretable against everything it ranked,
        so the losers are recorded too.
        """
        ep = int(epoch)
        self.kept[ep].extend(int(i) for i in positions)
        self.steps[ep] += 1
        if offered_positions is not None:
            self.offered[ep] += len(offered_positions)
            if scores is not None:
                if ep not in self._score_sum:
                    self._score_sum[ep] = np.zeros(self.n_pool, dtype=np.float64)
                    self._score_cnt[ep] = np.zeros(self.n_pool, dtype=np.int64)
                pos = np.asarray(offered_positions, dtype=int)
                s = np.asarray(scores, dtype=np.float64)
                ok = np.isfinite(s)
                np.add.at(self._score_sum[ep], pos[ok], s[ok])
                np.add.at(self._score_cnt[ep], pos[ok], 1)

    # -- reading back -----------------------------------------------------

    @property
    def epochs(self):
        return sorted(self.kept)

    def positions(self, epoch):
        """The corpus positions kept in one epoch, as a multiset (order kept)."""
        return np.asarray(self.kept.get(epoch, []), dtype=int)

    def unique_positions(self, epoch):
        return np.unique(self.positions(epoch))

    def scores(self, epoch):
        """[n_pool] mean score per window this epoch, NaN where never scored."""
        if epoch not in self._score_sum:
            return None
        cnt = self._score_cnt[epoch]
        out = np.full(self.n_pool, np.nan, dtype=np.float64)
        nz = cnt > 0
        out[nz] = self._score_sum[epoch][nz] / cnt[nz]
        return out

    def keep_counts(self, epoch):
        """[n_pool] how many times each window was kept this epoch."""
        out = np.zeros(self.n_pool, dtype=np.int64)
        pos = self.positions(epoch)
        if len(pos):
            np.add.at(out, pos, 1)
        return out

    def summary(self):
        return {
            'n_pool': self.n_pool,
            'epochs': self.epochs,
            'steps_per_epoch': {int(k): int(v) for k, v in sorted(self.steps.items())},
            'kept_per_epoch': {int(k): int(len(v)) for k, v in sorted(self.kept.items())},
            'offered_per_epoch': {int(k): int(v) for k, v in sorted(self.offered.items())},
            'unique_kept_per_epoch': {int(k): int(len(self.unique_positions(k)))
                                      for k in self.epochs},
            'scored': sorted(self._score_sum),
        }

    def save(self, path):
        """One .npz per run: positions and mean scores, per epoch."""
        arrays = {}
        for ep in self.epochs:
            arrays[f'kept{ep}'] = self.positions(ep).astype(np.int32)
            s = self.scores(ep)
            if s is not None:
                arrays[f'score{ep}'] = s.astype(np.float32)
        np.savez_compressed(path, epochs=np.array(self.epochs, dtype=int),
                            n_pool=np.array(self.n_pool), **arrays)
        return path


def load_record(path):
    """{epoch: {'kept': [...], 'score': [...] | None}} from a saved .npz."""
    z = np.load(path)
    epochs = [int(k) for k in z['epochs']]
    return {
        'n_pool': int(z['n_pool']),
        'epochs': epochs,
        'kept': {e: z[f'kept{e}'] for e in epochs if f'kept{e}' in z},
        'scores': {e: z[f'score{e}'] for e in epochs if f'score{e}' in z},
    }
