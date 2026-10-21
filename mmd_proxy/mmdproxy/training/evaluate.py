"""Scoring a model on a block, in the scaled units every loss here uses."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate(model, dataset, device, pred_len, batch_size=64):
    """MSE and MAE over a whole block."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        drop_last=False)
    was_train = model.training
    model.eval()
    se = ae = cnt = 0.0
    for batch in loader:
        bx, by = batch[0].float().to(device), batch[1].float().to(device)
        d = model(bx)[:, -pred_len:, :] - by[:, -pred_len:, :]
        se += float((d ** 2).sum())
        ae += float(d.abs().sum())
        cnt += d.numel()
    if was_train:
        model.train()
    return {'mse': se / cnt, 'mae': ae / cnt}


def summarize(rows, metric='mse', policy='selected'):
    """Test metrics for the one checkpoint precommitted by ``policy``.

    ``selected`` uses validation to choose an epoch; ``last`` fixes the final
    epoch before the run starts. Test is evaluated once either way. There is
    intentionally no per-epoch test trace and therefore no test oracle.
    """
    if not rows:
        return {}
    if policy not in ('selected', 'last'):
        raise ValueError(f'unknown evaluation policy {policy!r}')
    out = {'epochs': len(rows), 'evaluation_policy': policy}
    if all(f'val_{metric}' in r for r in rows):
        chosen = (min(rows, key=lambda r: r[f'val_{metric}'])
                  if policy == 'selected' else rows[-1])
        out[f'{policy}_epoch'] = chosen['epoch']
        out[f'{policy}_val_{metric}'] = chosen[f'val_{metric}']
        for m in ('mse', 'mae'):
            if f'test_{m}' in chosen:
                out[f'{policy}_test_{m}'] = chosen[f'test_{m}']
    return out


def mse_loss(model, batch, device, pred_len):
    bx, by = batch[0].float().to(device), batch[1].float().to(device)
    return nn.functional.mse_loss(model(bx)[:, -pred_len:, :],
                                  by[:, -pred_len:, :])
