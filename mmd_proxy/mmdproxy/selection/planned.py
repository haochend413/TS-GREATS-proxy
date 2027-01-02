"""`mmd_online` decided before training: the same picks, made offline.

Unweighted MMD never looks at the model, and the training order and the guiding
batches both follow from the seed. So the choice at every step is already fixed
before the first one. This arm walks through the whole run's batches once,
keeps the plan, and only looks it up during training.

The plan belongs to one corpus, guide, seed, batch size and number of epochs.
It does not depend on the model, so every model trains on the same picks. A
window may be kept in one epoch and dropped in another: this is a schedule, not
one fixed subset like `mmd_val_stepwise`.
"""
import time

import numpy as np
import torch

from .online_mmd import OnlineMMDSelector


class PlannedMMDSelector(OnlineMMDSelector):
    def __init__(self, ratio=0.5, seed=0, **options):
        super().__init__('none', ratio, seed=seed, **options)
        self.name = 'mmd_planned'
        self.plan, self.plan_secs = [], None

    def start_run(self, ctx):
        from ..training.loop import make_loader
        super().start_run(ctx)
        began, t_cfg = time.time(), ctx.cfg.training
        # The training loop builds this same loader from the same seed.
        loader = make_loader(ctx.bundle.train, int(t_cfg['batch_size']), indexed=True, seed=self.seed)
        self.plan = []
        for _ in range(int(t_cfg['epochs'])):
            for batch in loader:
                idx, scores = super().select_batch(None, batch[:-1], len(self.plan), ctx)
                self.plan.append((batch[0][:, -1].clone(), idx, scores))
        self.plan_secs = round(time.time() - began, 2)

    def select_batch(self, model, batch, step, ctx):
        expected, idx, scores = self.plan[step]
        if not torch.equal(batch[0][:, -1], expected):
            raise RuntimeError(f'step {step}: training drew another batch than the plan was made for')
        return idx, scores

    def info(self):
        return dict(super().info(), planned_steps=len(self.plan), plan_secs=self.plan_secs)
