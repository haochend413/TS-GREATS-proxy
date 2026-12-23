"""Read-only full-corpus GREATS ranking at a training checkpoint."""

import copy
import csv
from pathlib import Path

import numpy as np
import torch

from .ghost import score_batch
from .selectors import GuidingPool, MMDPoolSelector


class OverlapProbe:
    def __init__(self, model, selector, ctx, directory, batch_size):
        if selector.diversity_weight != 0:
            raise ValueError('Full-corpus ranking requires diversity_weight=0')
        self.model = copy.deepcopy(model).eval()
        self.ctx = ctx
        self.batch_size = batch_size
        self.directory = Path(directory)
        self.reference, _ = MMDPoolSelector(selector.ratio).select_pool(ctx)
        self.size = len(ctx.bundle.train)
        self.k = max(1, round(self.size * selector.ratio))
        if len(self.reference) != self.k:
            raise ValueError('MMD reference size differs from the requested global budget')
        guide = GuidingPool(ctx.bundle.val, selector.guiding_size, 'random', ctx.seed)
        self.guide = guide.sample()
        self.guide_ids = guide.last_indices
        self.steps, self.selections, self.counts = [], [], []

    def observe(self, model, step):
        device = torch.device(self.ctx.device)
        devices = [] if device.type == 'cpu' else [device]
        with torch.random.fork_rng(devices=devices, device_type=device.type if devices else 'cuda'):
            self.model.load_state_dict(model.state_dict())
            scores = np.empty(self.size, dtype=np.float64)
            for start in range(0, self.size, self.batch_size):
                stop = min(self.size, start + self.batch_size)
                batch = torch.utils.data.default_collate(
                    [self.ctx.bundle.train[i] for i in range(start, stop)])
                row, _, (n, g, _) = score_batch(
                    self.model, batch, self.guide, self.ctx.pred_len, device)
                if row is None:
                    raise ValueError('GREATS could not score the diagnostic model')
                # Both gradients include the combined-batch mean loss divisor.
                # Remove its batch-size dependence for a shorter last chunk.
                scores[start:stop] = row.detach().cpu().numpy().astype(float) * (n + g)**2
            if not np.isfinite(scores).all():
                raise ValueError(f'Nonfinite GREATS score at optimizer step {step}')
            chosen = np.argsort(-scores, kind='stable')[:self.k]
        self.steps.append(step)
        self.selections.append(chosen)
        self.counts.append(len(np.intersect1d(chosen, self.reference)))

    def save(self, steps_per_epoch):
        from matplotlib.figure import Figure

        pct = 100 * np.asarray(self.counts) / len(self.reference)
        np.savez_compressed(self.directory / 'overlap.npz', steps=self.steps,
                            mmd_positions=self.reference, greats_positions=self.selections,
                            val_guide_positions=self.guide_ids)
        with (self.directory / 'overlap.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['optimizer_step', 'epoch', 'step_in_epoch', 'shared_windows',
                             'selected_windows', 'overlap_percent'])
            for step, count, value in zip(self.steps, self.counts, pct):
                epoch, i = divmod(step - 1, steps_per_epoch)
                writer.writerow([step, epoch + 1, i + 1, count, self.k, value])
        fig = Figure(figsize=(9, 4), layout='constrained')
        ax = fig.subplots()
        for step in range(steps_per_epoch, self.steps[-1] + 1, steps_per_epoch):
            ax.axvline(step, color='0.9', lw=0.7)
        ax.axhline(100 * self.k / self.size, color='0.45', ls='--', label='Random expectation')
        ax.plot(self.steps, pct, '.-', label='GREATS agreement with MMD-val')
        ax.set(xlabel='Optimizer step', ylabel='Overlap (%)', ylim=(0, 100),
               title=f'{self.ctx.cfg.model["name"]} · seed {self.ctx.seed}')
        axis = ax.secondary_xaxis('top', functions=(lambda s: s / steps_per_epoch,
                                                    lambda e: e * steps_per_epoch))
        axis.set_xlabel('Epoch')
        ax.legend()
        fig.savefig(self.directory / 'overlap.png', dpi=160)
