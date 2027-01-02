"""The arms of the experiment.

Each one keeps the same fraction of the corpus; they differ only in *which*
windows, which is the whole experiment. Reading them as a ladder:

    full        keeps everything. The no-selection anchor — it says what the
                corpus is worth used wholesale, and how much of any other arm's
                result is just "trained on less data".
    random      keeps a random `ratio` of every batch. The null selector, and
                the reference every other arm is read against: it consumes
                exactly as many windows per step as `greats` and `mmd_val` do,
                so a difference between them is a difference in choice, not in
                budget.
    greats      online, gradient-based: keeps the `ratio` of each batch whose
                gradients align best with a guiding batch drawn from val.
    opus        online, gradient-based: `greats` with each layer weighted by the
                optimizer's step size, and windows sampled with a redundancy
                discount instead of ranked. See `opus.py`.
    mmd_val     offline, distribution-based: keeps the `ratio` of the corpus
                that minimises MMD^2 to the val block, then trains on all of it.
                This is the proxy under test — it aims at the same target
                `greats` aims at, sees no model, and is computed once.
    mmd_val_stepwise, wasserstein_val_stepwise
                offline, distribution-based, but chosen one random batch at a
                time instead of from the whole corpus. See `stepwise.py`.
    mmd_batch   online, distribution-based: kernel herding applied to each batch
                against val. The apples-to-apples partner for `greats` — same
                schedule, same batches, same budget per step, differing only in
                whether "useful" means gradient alignment or distributional
                closeness.

`greats` and `mmd_val` are the two the question is about. `random` is the null,
`full` says what selection costs, and
`mmd_batch` separates "offline vs online" from "distribution vs gradient" — the
two differences between `greats` and `mmd_val` that would otherwise be
confounded.
"""

import numpy as np
import torch

from ..distance import finite_rows, herding_rank, represent, select as herd_select
from .base import BatchSelector, PoolSelector, Selector
from .ghost import select as ghost_select
from .stepwise import StepwisePoolSelector
from .wasserstein import (WassersteinBatchSelector, WassersteinPoolSelector,
                          WassersteinNoWindowNormSelector, WassersteinHistoryNormSelector)


class FullSelector(Selector):
    name, kind = 'full', 'none'


class RandomBatchSelector(BatchSelector):
    name = 'random'

    def __init__(self, ratio=0.5, seed=0):
        self.ratio, self.seed = float(ratio), int(seed)
        self._g = torch.Generator().manual_seed(seed)

    def select_batch(self, model, batch, step, ctx):
        B = batch[0].shape[0]
        k = max(1, min(int(round(self.ratio * B)), B))
        return torch.randperm(B, generator=self._g)[:k], None

    def info(self):
        return dict(super().info(), ratio=self.ratio)


class GreatsSelector(BatchSelector):
    """Online ghost-gradient top-k against a guiding batch drawn from val."""

    name, reads_val = 'greats', True

    def __init__(self, ratio=0.5, guiding_size=32, start_step=100, pause=0,
                 diversity_weight=0.0, guide_mode='random', seed=0):
        self.ratio = float(ratio)
        self.guiding_size = int(guiding_size)
        self.start_step = int(start_step)
        self.pause = int(pause)
        self.diversity_weight = float(diversity_weight)
        self.guide_mode = guide_mode
        self.seed = int(seed)
        self._guide = None
        self._warm = RandomBatchSelector(ratio, seed)
        self.active_steps = 0
        self.warm_steps = 0
        self.fallback_steps = 0

    def start_run(self, ctx):
        self._guide = GuidingPool(ctx.bundle.val, self.guiding_size,
                                  self.guide_mode, self.seed)

    def _score_and_select(self, model, batch, ctx):
        """(kept indices, per-window scores), or (None, None) if unscorable."""
        return ghost_select(
            model, batch, self._guide.sample(), ctx.pred_len, ctx.device,
            self.ratio, self.diversity_weight, ctx.current_lr())

    def _is_active(self, step):
        return (step >= self.start_step
                and (step - self.start_step) % (self.pause + 1) == 0)

    def select_batch(self, model, batch, step, ctx):
        # Warmup keeps the same *number* of windows at random, so the arm's step
        # count and its optimiser trajectory match `random`'s until the point
        # where gradient scoring actually starts. Without that the warmup would
        # be a `full` arm and the comparison would be against a different
        # schedule.
        if not self._is_active(step):
            self.warm_steps += 1
            return self._warm.select_batch(model, batch, step, ctx)
        idx, scores = self._score_and_select(model, batch, ctx)
        if idx is None:
            # No nn.Linear / nn.LayerNorm leaf to read a ghost gradient from.
            # Fall back to a random keep of the same size, so the arm degenerates
            # to `random` — which is a result one can report — instead of
            # degenerating to `full`, which would beat `random` on data volume
            # and look like a selection effect.
            self.fallback_steps += 1
            if self.fallback_steps == 1:
                print(f'  [{self.name}] WARNING this backbone exposes no nn.Linear / '
                      'nn.LayerNorm leaf to score, so every step falls back to '
                      'a random keep. This arm is `random` under another name; '
                      'read its result that way.', flush=True)
            return self._warm.select_batch(model, batch, step, ctx)
        self.active_steps += 1
        return idx, scores

    def info(self):
        return dict(super().info(), ratio=self.ratio,
                    guiding_size=self.guiding_size, start_step=self.start_step,
                    pause=self.pause, diversity_weight=self.diversity_weight,
                    guide_mode=self.guide_mode,
                    active_steps=self.active_steps, warm_steps=self.warm_steps,
                    fallback_steps=self.fallback_steps)


class MMDBatchSelector(BatchSelector):
    """Online kernel herding: keep the `ratio` of each batch closest to the target.

    The same schedule and the same batches as `greats`, scoring with the same
    kernel the offline selector uses. What it isolates is the *criterion*: this
    and `greats` differ only in whether a window is judged by where it sits in
    distribution or by where its gradient points.
    """

    name = 'mmd_batch'

    def __init__(self, ratio=0.5, against='val', start_step=0, pause=0, seed=0):
        if against != 'val':
            raise ValueError('mmd_batch may target validation only; test is held out')
        self.ratio = float(ratio)
        self.against = against
        self.start_step = int(start_step)
        self.pause = int(pause)
        self.seed = int(seed)
        self.reads_val = against == 'val'
        self.reads_test = False
        self._warm = RandomBatchSelector(ratio, seed)
        self.fallback_steps = 0
        self._R_target = None
        self._gamma = None
        self._seq_len = self._pred_len = None
        self._repr, self._on = 'revin', 'xy'

    def start_run(self, ctx):
        self._R_target = ctx.target(self.against)
        self._gamma = ctx.kernel()
        self._seq_len = ctx.bundle.seq_len
        self._pred_len = ctx.pred_len
        self._repr = ctx.repr_name
        self._on = ctx.cfg.distance['on']

    def _windows(self, batch):
        """The batch as [B, T, C] in the same convention `window_array` uses."""
        x, y = batch[0], batch[1]
        W = torch.cat([x, y[:, -self._pred_len:]], dim=1)
        return W.detach().to('cpu', torch.float64).numpy()

    def select_batch(self, model, batch, step, ctx):
        if step < self.start_step or (step - self.start_step) % (self.pause + 1):
            return self._warm.select_batch(model, batch, step, ctx)
        W = self._windows(batch)
        if self._on == 'x':
            W = W[:, :self._seq_len]
        elif self._on == 'y':
            W = W[:, self._seq_len:]
        R, keep = finite_rows(represent(W, self._repr))
        B = batch[0].shape[0]
        k = max(1, min(int(round(self.ratio * B)), len(R)))
        if len(R) < 4 or k < 2:
            # Too few finite windows to herd. Same rule as `greats`: fall back to
            # a random keep of the usual size, never to the whole batch.
            self.fallback_steps += 1
            return self._warm.select_batch(model, batch, step, ctx)
        out = herding_rank(R, self._R_target, k, self._gamma)
        idx = torch.as_tensor(keep[out['positions']], dtype=torch.long)
        scores = np.zeros(B, dtype=np.float64)
        scores[keep] = out['attraction']
        return idx, scores

    def info(self):
        return dict(super().info(), ratio=self.ratio, against=self.against,
                    start_step=self.start_step, pause=self.pause,
                    fallback_steps=self.fallback_steps)


class MMDPoolSelector(PoolSelector):
    """Offline MMD-minimum subset of the corpus, aimed at validation only."""

    representation = None
    method_suffix = ''

    def __init__(self, ratio=0.5, against='val', log_every=0, seed=0):
        if against != 'val':
            raise ValueError('offline MMD selection may target validation only; '
                             'test is held out')
        self.ratio = float(ratio)
        self.against = against
        self.log_every = int(log_every)
        self.seed = int(seed)
        self.name = f'mmd_{against}'
        self.name += self.method_suffix
        self.reads_val = against == 'val'
        self.reads_test = False
        self.result = None
        self._preset = None

    def preset(self, positions, scores=None):
        """Use a subset the `subset` stage already chose.

        The greedy run is minutes of numpy over the whole corpus, and running it
        again at training time would not only waste them — it would let the
        positions an arm trains on drift from the positions `subsets.json`
        reports the distances for, if anything about the kernel changed in
        between. Reusing the saved choice makes the two the same object.
        """
        self._preset = (np.asarray(positions, dtype=int),
                        None if scores is None else np.asarray(scores, float))
        return self

    def select_pool(self, ctx):
        if self._preset is not None:
            pos, sc = self._preset
            self.result = {'n_selected': int(len(pos)), 'source': 'subsets.json'}
            return pos, sc
        if self.representation is not None:
            ctx = ctx.with_representation(self.representation)
        R, keep = ctx.pool_repr()
        T = ctx.target(self.against)
        out = herd_select(R, T, self.ratio, ctx.kernel(),
                          log_every=self.log_every, tag=self.name)
        # Back to corpus positions: `keep` is what survived the finite-row filter,
        # so a dropped NaN window cannot shift every selected index by one. The
        # score array is corpus-shaped for the same reason — a caller lines it up
        # against a gradient score indexed by corpus position.
        positions = keep[out['positions']]
        full = np.full(len(ctx.bundle.train), np.nan, dtype=np.float64)
        full[keep] = out['attraction']
        self.result = {
            'repr': ctx.repr_name, 'on': ctx.cfg.distance['on'], 'gamma': ctx.gamma,
            'n_pool': int(len(R)), 'n_selected': int(len(positions)),
            'objective_start': out['objective_start'],
            'objective_final': out['objective_final'],
            'trace': out['trace'],
        }
        return positions, full

    def info(self):
        return {**super().info(), 'ratio': self.ratio, 'against': self.against,
                **({'repr': self.representation} if self.representation else {}),
                **({} if self.result is None else self.result)}


class MMDNoWindowNormSelector(MMDPoolSelector):
    """The same MMD selector on dataset-scaled windows, without instance norm."""

    representation = 'raw'
    method_suffix = '_no_window_norm'


class MMDHistoryNormSelector(MMDPoolSelector):
    representation = 'history'
    method_suffix = '_history_norm'


# ---------------------------------------------------------------------------
# The guiding pool
# ---------------------------------------------------------------------------

class GuidingPool:
    """Supplies small batches from the validation block for gradient scoring.

    `random` draws a fresh independent sample every call, which is the setting
    the GREATS arm uses: a cycling pool correlates consecutive steps' guidance
    with where in the val block the cursor happens to be, and a fixed batch makes
    the whole run chase one corner of it.
    """

    def __init__(self, dataset, size, mode='random', seed=0):
        self.ds, self.n, self.bs = dataset, len(dataset), int(size)
        self.mode = mode
        self.pos = 0
        self.g = torch.Generator().manual_seed(seed)
        self.last_indices = None
        self._fixed = None
        if mode == 'fixed':
            self._fixed = self._collate(list(range(0, min(self.bs, self.n))))
        elif mode == 'fixed_end':
            self._fixed = self._collate(list(range(max(0, self.n - self.bs), self.n)))

    def _collate(self, idx):
        self.last_indices = idx
        return torch.utils.data.default_collate([self.ds[i] for i in idx])

    def sample(self):
        if self._fixed is not None:
            return self._fixed
        if self.mode == 'cycle':
            if self.pos >= self.n:
                self.pos = 0
            end = min(self.pos + self.bs, self.n)
            idx = list(range(self.pos, end))
            self.pos = end
        else:
            idx = torch.randperm(self.n, generator=self.g)[:min(self.bs, self.n)].tolist()
        return self._collate(idx)


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------
#
# An arm is a name plus a factory taking (ratio, seed, **arm-specific options).
# Adding one is adding an entry here; nothing else in the package enumerates the
# arms, and the training loop branches only on `kind`.

def _opus(ratio, seed, **kw):
    from .opus import OpusSelector      # it subclasses GreatsSelector above
    return OpusSelector(ratio, seed=seed, **kw)


def _online_mmd(weight):
    def build(ratio, seed, **kw):
        from .online_mmd import OnlineMMDSelector      # likewise
        return OnlineMMDSelector(weight, ratio, seed=seed, **kw)
    return build


def _planned_mmd(ratio, seed, **kw):
    from .planned import PlannedMMDSelector      # likewise
    return PlannedMMDSelector(ratio, seed=seed, **kw)


ARMS = {
    'mmd_online': _online_mmd('none'),
    'mmd_planned': _planned_mmd,
    'mmd_online_guide': _online_mmd('guide'),
    'mmd_online_both': _online_mmd('both'),
    'wasserstein_val': lambda ratio, seed, **kw: WassersteinPoolSelector(ratio, seed=seed, **kw),
    'wasserstein_val_no_window_norm': lambda ratio, seed, **kw: WassersteinNoWindowNormSelector(ratio, seed=seed, **kw),
    'wasserstein_val_history_norm': lambda ratio, seed, **kw: WassersteinHistoryNormSelector(ratio, seed=seed, **kw),
    'wasserstein_batch': lambda ratio, seed, **kw: WassersteinBatchSelector(ratio, seed=seed, **kw),
    'full': lambda ratio, seed, **kw: FullSelector(),
    'random': lambda ratio, seed, **kw: RandomBatchSelector(ratio, seed),
    'greats': lambda ratio, seed, **kw: GreatsSelector(ratio, seed=seed, **kw),
    'opus': _opus,
    'mmd_val': lambda ratio, seed, **kw: MMDPoolSelector(ratio, 'val', seed=seed, **kw),
    'mmd_val_no_window_norm': lambda ratio, seed, **kw: MMDNoWindowNormSelector(ratio, 'val', seed=seed, **kw),
    'mmd_val_history_norm': lambda ratio, seed, **kw: MMDHistoryNormSelector(ratio, 'val', seed=seed, **kw),
    'mmd_val_stepwise': lambda ratio, seed, **kw: StepwisePoolSelector('mmd', ratio, seed=seed, **kw),
    'wasserstein_val_stepwise': lambda ratio, seed, **kw: StepwisePoolSelector('wasserstein', ratio, seed=seed, **kw),
    'mmd_batch': lambda ratio, seed, **kw: MMDBatchSelector(ratio, seed=seed, **kw),
}


def build_selector(name, ratio, seed=0, options=None):
    if name not in ARMS:
        raise SystemExit(f'unknown arm {name!r}; have {sorted(ARMS)}')
    return ARMS[name](ratio, seed, **(options or {}))
