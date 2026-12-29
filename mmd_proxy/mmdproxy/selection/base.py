"""What a selector is.

Two kinds, because the two halves of this experiment select at different times:

    PoolSelector    chooses once, before training, and hands the training loop a
                    narrowed corpus. MMD-minimum subset selection is one of
                    these: it is offline by nature — it needs the whole pool in
                    front of it to balance attraction against repulsion.
    BatchSelector   chooses inside the loop, per batch, using the current model.
                    GREATS is one of these: its score is a property of the model
                    at that step, so it cannot be computed in advance.

Both are asked for *positions* — indices into the training corpus for a
PoolSelector, indices into the batch for a BatchSelector — and both may report a
per-window score alongside. The score is what makes the two comparable at all:
membership is a binary label, but two rankings can be correlated.

A `Context` carries everything a selector might need that is not the batch: the
bundle, the target representations, the shared kernel bandwidth, the device, and
the RNG. It is built once per run.
"""

import dataclasses
import typing

import numpy as np
import torch


@dataclasses.dataclass
class Context:
    """Everything a selector may read that is not the batch itself."""
    bundle: typing.Any
    cfg: typing.Any
    device: typing.Any
    seed: int = 0
    gamma: float = None
    repr_name: str = 'revin'
    pred_len: int = 96
    lr: float = 1e-4
    # The live optimizer, set by the training loop once it exists. The gradient
    # selectors read it for the current step size.
    optimizer: typing.Any = None
    # Target representations, built lazily by `targets()` and cached: a batch
    # selector that scores against val is called thousands of times and must not
    # rebuild them.
    _cache: dict = dataclasses.field(default_factory=dict)

    def current_lr(self):
        """The learning rate of the step about to be taken.

        `lr` is only the schedule's maximum; OneCycleLR moves the real one."""
        if self.optimizer is None:
            return self.lr
        return float(self.optimizer.param_groups[0]['lr'])

    def with_representation(self, name):
        """A method-local representation, without changing other methods' caches.

        Keep the shared/pinned kernel bandwidth so the no-window-norm arms
        change only the representation, not the experiment configuration.
        """
        if self.repr_name == name:
            return self
        return dataclasses.replace(self, repr_name=name, _cache={})

    def rng(self, salt=0):
        return np.random.default_rng(self.seed + 1000 * salt)

    def _represent(self, which, pool=None):
        from ..distance import represent
        if self.repr_name == 'history':
            from ..distance.reprs import rep_history
            windows = self.bundle.windows(which, on='xy', pool=pool)
            return rep_history(windows, self.bundle.seq_len, self.cfg.distance['on'])
        windows = self.bundle.windows(which, on=self.cfg.distance['on'], pool=pool)
        return represent(windows, self.repr_name)

    def target(self, which):
        """[N, D] validation representation available to selectors."""
        if which != 'val':
            raise ValueError('selectors may request validation only; test is held out')
        key = f'R_{which}'
        if key not in self._cache:
            from ..distance import finite_rows, represent
            R, _ = finite_rows(self._represent(which, pool=self.cfg.distance['pool']))
            self._cache[key] = R
        return self._cache[key]

    def pool_repr(self):
        """([N, D] of the training corpus, the surviving corpus positions).

        Non-finite windows are dropped — one NaN row poisons every kernel it
        appears in — and the surviving positions come back with them so a
        selector's output still addresses the corpus itself.
        """
        if 'R_pool' not in self._cache:
            from ..distance import finite_rows, represent
            R, keep = finite_rows(self._represent('train'))
            self._cache['R_pool'] = (R, keep)
        return self._cache['R_pool']

    def kernel(self):
        """The shared RBF bandwidth, fitted without consulting the test set.

        A configured bandwidth is copied into ``Context.gamma`` by the training
        stage.  This fallback exists for direct programmatic use and deliberately
        fits on the training pool plus validation only: test is an evaluation
        boundary, not an input to a selector hyperparameter.
        """
        if self.gamma is None:
            from ..distance import shared_gamma
            R, _ = self.pool_repr()
            self.gamma = shared_gamma([R, self.target('val')], self.seed)
        return self.gamma


class Selector:
    name = 'selector'
    kind = 'none'          # 'pool' | 'batch' | 'none'
    reads_val = False      # does it look at the validation block?
    reads_test = False     # kept in metadata; holdout policy requires False

    def describe(self):
        return self.name

    def info(self):
        """What lands in the run record: enough to reproduce the choice."""
        return {'name': self.name, 'kind': self.kind,
                'reads_val': self.reads_val, 'reads_test': self.reads_test}


class PoolSelector(Selector):
    kind = 'pool'

    def select_pool(self, ctx):
        """-> (positions into the training corpus, per-window scores or None)."""
        raise NotImplementedError


class BatchSelector(Selector):
    kind = 'batch'

    def start_run(self, ctx):
        """Called once before training, for anything that needs the corpus."""

    def select_batch(self, model, batch, step, ctx):
        """-> (LongTensor of kept positions *within the batch*, scores or None).

        Returning all of `arange(B)` is a legitimate answer and is what a warmup
        period does.
        """
        raise NotImplementedError


def take(batch, idx):
    """Index every tensor of a collated batch, leaving anything else alone."""
    idx = idx if torch.is_tensor(idx) else torch.as_tensor(idx, dtype=torch.long)
    return tuple(t[idx.to(t.device)] if torch.is_tensor(t) else t for t in batch)
