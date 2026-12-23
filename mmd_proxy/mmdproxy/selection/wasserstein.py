"""Validation-only Wasserstein selectors sharing the standard training loop."""
import numpy as np
import torch

from ..distance import finite_rows, represent
from ..distance.wasserstein import select
from .base import BatchSelector, PoolSelector


class WassersteinPoolSelector(PoolSelector):
    name, reads_val = 'wasserstein_val', True
    representation = None

    def __init__(self, ratio=0.5, seed=0, against='val', target_seed=0,
                 max_cost_mb=512):
        if against != 'val':
            raise ValueError('Wasserstein selection may target validation only')
        if not np.isfinite(ratio) or not 0 < ratio <= 1:
            raise ValueError('ratio must be in (0, 1]')
        self.ratio = ratio
        self.target_seed = int(target_seed)
        self.max_cost_mb = max_cost_mb
        self.result = None
        self._preset = None

    def preset(self, positions, result):
        self._preset = np.asarray(positions, dtype=int)
        self.result = result
        return self

    def select_pool(self, ctx):
        if self._preset is not None:
            return self._preset, None
        if self.representation is not None:
            ctx = ctx.with_representation(self.representation)
        R, keep = ctx.pool_repr()
        out = select(R, ctx.target('val'), self.ratio, self.target_seed,
                     self.max_cost_mb)
        self.result = {k: v for k, v in out.items() if k != 'positions'}
        self.result.update(repr=ctx.repr_name, on=ctx.cfg.distance['on'])
        self.result['target_positions'] = out['target_positions'].tolist()
        return keep[out['positions']], None

    def info(self):
        return {**super().info(), 'ratio': self.ratio,
                'target_seed': self.target_seed, 'max_cost_mb': self.max_cost_mb,
                **({'repr': self.representation} if self.representation else {}),
                **(self.result or {})}


class WassersteinNoWindowNormSelector(WassersteinPoolSelector):
    name = 'wasserstein_val_no_window_norm'
    representation = 'raw'


class WassersteinHistoryNormSelector(WassersteinPoolSelector):
    name = 'wasserstein_val_history_norm'
    representation = 'history'


class WassersteinBatchSelector(BatchSelector):
    name, reads_val = 'wasserstein_batch', True

    def __init__(self, ratio=0.5, seed=0, against='val', target_seed=0,
                 max_cost_mb=512):
        if against != 'val':
            raise ValueError('Wasserstein selection may target validation only')
        if not np.isfinite(ratio) or not 0 < ratio <= 1:
            raise ValueError('ratio must be in (0, 1]')
        self.ratio, self.target_seed = ratio, int(target_seed)
        self.max_cost_mb = max_cost_mb
        self._target = None

    def start_run(self, ctx):
        self._target = ctx.target('val')

    def select_batch(self, model, batch, step, ctx):
        W = torch.cat((batch[0], batch[1][:, -ctx.pred_len:]), dim=1)
        W = W.detach().to('cpu', torch.float64).numpy()
        on = ctx.cfg.distance['on']
        if on == 'x':
            W = W[:, :ctx.bundle.seq_len]
        elif on == 'y':
            W = W[:, ctx.bundle.seq_len:]
        R, keep = finite_rows(represent(W, ctx.repr_name))
        k = max(1, min(round(self.ratio * len(W)), len(W)))
        if len(R) < k:
            raise ValueError('not enough finite batch windows for Wasserstein budget')
        out = select(R, self._target, k / len(R), self.target_seed,
                     self.max_cost_mb)
        return torch.as_tensor(keep[out['positions']], dtype=torch.long), None

    def info(self):
        return dict(super().info(), ratio=self.ratio, target_seed=self.target_seed,
                    max_cost_mb=self.max_cost_mb)
