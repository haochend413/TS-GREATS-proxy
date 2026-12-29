"""OPUS as a batch arm: optimizer-aware gradient scores, sampled not ranked.

OPUS (https://github.com/gszfwsb/OPUS) follows GREATS and changes two things:

  * each layer's gradient is weighted by the step the optimizer would take on
    it, so a layer counts by its effect on the weights;
  * windows are drawn one at a time from a softmax over the scores, and every
    draw discounts the rest by their gradient similarity to it.

`layer_scales` is adapted from `OpusProjScorer.layer_scales` in GhostSuite
(https://github.com/Jiachen-T-Wang/GhostSuite, examples/opus/opus_scorer.py,
commit 72ac352, MIT; licence text in `ghostsuite.py`), and the selection rules
are copied in `ghostsuite.py`. As there, only `nn.Linear` weights are scored,
and OPUS's element-wise AdamW diagonal is not implemented.

Two deliberate differences from GhostSuite's port:

  * Gradient inner products are exact. Theirs are random projections, which
    exist to make language-model-sized layers affordable; these backbones do not
    need them, and skipping them removes a source of noise.
  * `temperature` is in units of the batch's score standard deviation by
    default. Raw scores shrink with the learning rate and differ by orders of
    magnitude between backbones, so no single absolute temperature works: the
    reference 0.9 would sample uniformly here. GhostSuite hand-calibrated 1e-9
    against a score std of about 1.1e-9, which is 0.9 in these units. Set
    `temperature_unit='absolute'` for the literal reference behaviour.
"""

import math

import numpy as np
import torch
import torch.nn as nn

from .ghost import _to_bth, score_batch
from .ghostsuite import greedy_selection, stochastic_greedy_selection
from .selectors import GreatsSelector

METHODS = ('stochastic', 'greedy', 'topk')
PRECONDITIONERS = ('adamw_scalar', 'none')
TEMPERATURE_UNITS = ('score_std', 'absolute')


def layer_scales(optimizer, modules):
    """({id(module): C_t / sqrt(numel)}, {id(module): C_t}) for Linear modules.

    C_t = lr (1 - beta1) sqrt(1 - beta2^t) / (1 - beta1^t), read from the live
    optimizer: OneCycleLR moves both lr and beta1 during a run.
    """
    if optimizer is None:
        raise ValueError("opus with preconditioner='adamw_scalar' needs "
                         'Context.optimizer; the training loop sets it')
    group_of = {id(p): g for g in optimizer.param_groups for p in g['params']}
    t = max([1] + [int(s['step']) for s in optimizer.state.values() if 'step' in s])
    scales, steps = {}, {}
    for mod in modules:
        group = group_of[id(mod.weight)]
        beta1, beta2 = group['betas']
        num = max(1e-16, 1.0 - beta2 ** t) ** 0.5
        den = max(1e-16, 1.0 - beta1 ** t)
        steps[id(mod)] = group['lr'] * (1.0 - beta1) * num / den
        scales[id(mod)] = steps[id(mod)] / math.sqrt(mod.weight.numel())
    return scales, steps


@torch.no_grad()
def scores_and_gram(caches, B_tr, B_gu, n_vars, scales=None):
    """([B_tr] utilities, [B_tr, B_tr] Gram) over Linear weights, or (None, None).

    The scale is applied to the training side only, as in the reference: a
    utility carries it once and the Gram twice.
    """
    row = gram = None
    for mid, cache in caches.items():
        if not isinstance(cache.module, nn.Linear):
            continue
        b_by_ci, G = dict(cache.B_pairs), None
        for ci, A in enumerate(cache.A_list):
            B = None if A is None else b_by_ci.get(ci)
            if B is None:
                continue
            A_n, ok_a = _to_bth(A, B_tr + B_gu, n_vars)
            B_n, ok_b = _to_bth(B, B_tr + B_gu, n_vars)
            if not (ok_a and ok_b):
                continue
            # A module called twice has one gradient: sum before any product.
            C = torch.einsum('bth,btk->bhk', A_n, B_n).reshape(B_tr + B_gu, -1)
            G = C if G is None else G + C
        if G is None:
            continue
        T = G[:B_tr] * (1.0 if scales is None else scales[mid])
        r, g = T @ G[B_tr:].mean(0), T @ T.T
        row = r if row is None else row + r
        gram = g if gram is None else gram + g
    return row, gram


class OpusSelector(GreatsSelector):
    """`greats` with OPUS's scores and OPUS's selection rule.

    Inherits the warmup, the pause and the guiding pool, with the same defaults
    and seeds, so the two arms see the same guides and differ in the rule alone.
    """

    name = 'opus'

    def __init__(self, ratio=0.5, guiding_size=32, start_step=100, pause=0,
                 guide_mode='random', seed=0, method='stochastic',
                 temperature=0.9, temperature_unit='score_std',
                 preconditioner='adamw_scalar'):
        super().__init__(ratio, guiding_size=guiding_size, start_step=start_step,
                         pause=pause, guide_mode=guide_mode, seed=seed)
        for what, value, known in (
                ('method', method, METHODS),
                ('preconditioner', preconditioner, PRECONDITIONERS),
                ('temperature_unit', temperature_unit, TEMPERATURE_UNITS)):
            if value not in known:
                raise ValueError(f'opus {what} {value!r}; have {known}')
        if not float(temperature) > 0:
            raise ValueError(f'opus temperature must be > 0, got {temperature}')
        self.method = method
        self.temperature = float(temperature)
        self.temperature_unit = temperature_unit
        self.preconditioner = preconditioner
        self._rng = np.random.default_rng(seed)

    def _choose(self, scores, gram, k):
        if self.method == 'topk':
            return np.argsort(-scores, kind='stable')[:k].tolist()
        if self.method == 'greedy':
            return greedy_selection(scores, gram, k)
        T = self.temperature
        if self.temperature_unit == 'score_std':
            # All-equal scores have no spread to scale by; any T is uniform then.
            T *= float(np.std(scores)) or 1.0
        return stochastic_greedy_selection(scores, gram, k, temperature=T,
                                           rng=self._rng)

    def _score_and_select(self, model, batch, ctx):
        _, caches, (B_tr, B_gu, n_vars) = score_batch(
            model, batch, self._guide.sample(), ctx.pred_len, ctx.device)
        linear = [c.module for c in caches.values()
                  if isinstance(c.module, nn.Linear) and c.module.weight.requires_grad]
        scales, step_size = None, 1.0
        if self.preconditioner == 'adamw_scalar' and linear:
            scales, steps = layer_scales(ctx.optimizer, linear)
            step_size = max(steps.values()) or 1.0
        row, gram = scores_and_gram(caches, B_tr, B_gu, n_vars, scales)
        if row is None:
            return None, None
        row = row.cpu().numpy().astype(np.float64)
        gram = gram.cpu().numpy().astype(np.float64)
        if not (np.isfinite(row).all() and np.isfinite(gram).all()):
            raise ValueError('nonfinite OPUS scores')
        k = max(1, min(int(round(self.ratio * B_tr)), B_tr))
        idx = torch.as_tensor(self._choose(row, gram, k), dtype=torch.long)
        # The record averages and ranks scores across steps, so C_t is divided
        # out: otherwise the learning-rate schedule would order the windows.
        return idx, row / step_size

    def info(self):
        out = super().info()
        out.pop('diversity_weight')
        return dict(out, method=self.method, temperature=self.temperature,
                    temperature_unit=self.temperature_unit,
                    preconditioner=self.preconditioner)
