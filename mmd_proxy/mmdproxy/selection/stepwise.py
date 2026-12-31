"""Offline proxies that choose batch by batch, the way online selection does.

`mmd_val` and `wasserstein_val` pick half of the corpus with every window in
view. GREATS and OPUS never have that view: each step they are shown one random
batch and keep half of it. These arms put the same restriction on the offline
rule. The corpus is shuffled once and cut into batches of `select_batch`; from
each, the `ratio` closest to validation is kept, independently of the other
batches. The union is a fixed subset, trained on like any other offline arm.

Every batch must contribute its share, so a corpus region far from validation
cannot be dropped wholesale, only thinned.

`drop_flat_guide` leaves out validation windows whose input never changes. Such
a window normalises to all zeros, about equally far from every training window,
so it says nothing about shape yet still counts as a full vote.
"""
import numpy as np

from ..distance import finite_rows, herding_rank
from ..distance.wasserstein import select as wasserstein_select
from .base import PoolSelector


class StepwisePoolSelector(PoolSelector):
    reads_val = True

    def __init__(self, metric, ratio=0.5, seed=0, select_batch=32, partition_seed=0,
                 drop_flat_guide=False):
        if metric not in ('mmd', 'wasserstein'):
            raise ValueError(f'unknown stepwise metric {metric!r}')
        if type(select_batch) is not int or select_batch < 4:
            raise ValueError('select_batch must be an integer of at least 4')
        if not np.isfinite(ratio) or not 0 < ratio <= 1:
            raise ValueError('ratio must be in (0, 1]')
        self.name, self.metric = f'{metric}_val_stepwise', metric
        self.ratio, self.select_batch = float(ratio), select_batch
        # Not the training seed: like the other offline arms, one subset is
        # shared by every model and training seed.
        self.partition_seed = int(partition_seed)
        if type(drop_flat_guide) is not bool:
            raise ValueError('drop_flat_guide must be true or false')
        self.drop_flat_guide = drop_flat_guide
        self.guide_counts = None
        self._preset = None

    def preset(self, positions):
        self._preset = np.asarray(positions, dtype=int)
        return self

    def _target(self, ctx):
        if not self.drop_flat_guide:
            return ctx.target('val')
        pool = ctx.cfg.distance['pool']
        R, finite = finite_rows(ctx._represent('val', pool=pool))
        history = np.asarray(ctx.bundle.windows('val', on='x', pool=pool))[finite]
        moving = (np.ptp(history, axis=1) > 1e-6).any(axis=-1)
        self.guide_counts = {'n_guide': len(R), 'n_guide_flat': int((~moving).sum())}
        # A guide with nothing but flat windows has no better target to offer.
        return R[moving] if moving.any() else R

    def signature(self, ctx):
        """Everything the choice depends on besides the data."""
        return {'algorithm': 'stepwise-v1', 'metric': self.metric, 'ratio': self.ratio,
                'select_batch': self.select_batch, 'partition_seed': self.partition_seed,
                'repr': ctx.repr_name, 'on': ctx.cfg.distance['on'],
                'pool': ctx.cfg.distance['pool'],
                **({'drop_flat_guide': True} if self.drop_flat_guide else {}),
                **({'gamma': ctx.kernel()} if self.metric == 'mmd' else {})}

    def select_pool(self, ctx):
        if self._preset is not None:
            return self._preset, None
        R, keep = ctx.pool_repr()
        target = self._target(ctx)
        order = np.random.default_rng(self.partition_seed).permutation(len(R))
        chosen = []
        # The last batch is short when the corpus does not divide evenly. It
        # still gives up the same fraction, so the subset size matches mmd_val.
        for step, start in enumerate(range(0, len(R), self.select_batch)):
            rows = order[start:start + self.select_batch]
            k = int(round(self.ratio * len(rows)))
            if k < 1:
                continue
            if k == len(rows):
                picked = np.arange(k)
            elif self.metric == 'mmd' and k > 1:
                picked = herding_rank(R[rows], target, k, ctx.kernel())['positions']
            else:
                # A fresh validation sample per batch. One fixed sample would
                # match every batch to the same few validation windows.
                picked = wasserstein_select(R[rows], target, k/len(rows),
                                            target_seed=self.partition_seed + step)['positions']
            chosen.append(rows[picked])
        return np.sort(keep[np.concatenate(chosen)]), None

    def info(self):
        return dict(super().info(), ratio=self.ratio, metric=self.metric,
                    select_batch=self.select_batch, partition_seed=self.partition_seed,
                    **({'drop_flat_guide': True} if self.drop_flat_guide else {}),
                    **(self.guide_counts or {}))
