#!/usr/bin/env python3
"""GREATS training with Pearson correlation as the loss instead of MSE.

Identical to `train_greats.py` in every other respect — same ghost scoring, same
top-k, same optimizer and schedule. Only the objective changes:

    MSE      L = mean( (y_hat - y)^2 )
    Pearson  L = mean_b ( 1 - r_b ),   r_b = corr(y_hat_b, y_b)

where `r_b` is computed **per sample** (and per channel) along the forecast
horizon, then averaged. Maximizing correlation means matching the *shape* of the
trajectory rather than its pointwise values.

Read this before interpreting any result
----------------------------------------
Pearson correlation is invariant to positive affine transformations of the
prediction: `r(a*y_hat + b, y) = r(y_hat, y)` for any `a > 0`. So the objective
gives the model **no reason to get the scale or the offset right** — predicting
`5*y + 100` scores a perfect 1.0. Trained purely on `1 - r`, the model learns
shape and is free to drift arbitrarily in amplitude and level, and its MSE can
grow without bound while the loss keeps improving.

Two things partly contain this here, and neither is a fix:

  * The CATS backbone is RevIN-style — it normalises each input window by its own
    mean/std and **denormalises the output with the same statistics**
    (`model.py:62-81`). The offset is therefore anchored to the input window's
    mean, and the scale to its std times whatever the network emits. The network's
    internal amplitude is still unconstrained.
  * `--pearson_blend w` mixes in MSE: `L = w*(1-r) + (1-w)*mse`. `w=1.0` (the
    default) is pure Pearson as requested; anything below re-anchors the scale.

Three diagnostics are logged every step so the drift is visible rather than
inferred: mean `r`, the MSE of the same predictions, and `scale_ratio` =
std(y_hat)/std(y) per sample. If `scale_ratio` wanders away from 1 while `r`
improves, that is the affine invariance doing exactly what it must.

**`val.py` reports MSE/MAE**, so a pure-Pearson run will look catastrophic there
even if it has learned the shape perfectly. Compare such runs on correlation, or
use `--pearson_blend` < 1 if you want MSE to stay meaningful.

Why the ghost machinery still works
-----------------------------------
The per-sample gradient trick requires the loss to decompose across samples —
each sample's contribution must depend only on its own output. Per-sample
correlation satisfies that, so `_register_scoring_hooks` / `_compute_scores` are
used unchanged. **A batch-pooled correlation would not**, since every sample's
gradient would then depend on every other sample's prediction, and the captured
`B = dL/d(layer output)` would no longer factor per sample. That is why
`--corr_scope` offers only per-sample variants.

By default the scoring pass backprops the *same* loss as training, so the
influence scores are Pearson influence. `--score_loss mse` decouples them if you
want to select by MSE alignment while training on correlation.

Usage
-----
    python train_greats_pearson.py --data ETTh1 --greats_data ETTh1 \
        --dataset_path ../local_data --univariate \
        --guiding_size 32 --guiding_random --selection_ratio 0.5 \
        --greats_start_step 100 --checkpoints ./runs/pearson/ETTh1

    # keep MSE meaningful: 70% correlation, 30% MSE
    ... --pearson_blend 0.7

    # correlate over the flattened (time, channel) block instead of per channel
    ... --corr_scope flat
"""

import sys
import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from train_greats import (
    _data_provider,
    _register_scoring_hooks,
    _compute_scores,
    _compute_s_tr_tr,
    _greedy_diverse_topk,
    _GuidingPool,
)

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model    = _cats_train.build_model
_Tee           = _cats_train._Tee
_random_select = _cats_train._random_select


# ---------------------------------------------------------------------------
# Pearson correlation loss
# ---------------------------------------------------------------------------

def pearson_r(out: torch.Tensor, tgt: torch.Tensor,
              scope: str = 'channel', eps: float = 1e-3) -> torch.Tensor:
    """Per-sample Pearson correlation between prediction and target.

    Args:
        out, tgt: [B, T, C]
        scope:
            'channel' — correlate along T for each (sample, channel), then mean
                        over channels. Each channel's shape is judged on its own,
                        so a well-tracked channel cannot be masked by a badly
                        scaled one.
            'flat'    — correlate over the flattened (T*C) block per sample. One
                        correlation per window; channels with larger amplitude
                        dominate it.

        eps: floor on the prediction's centered norm, **relative to the target's**.

    Returns [B] correlations in [-1, 1].

    Centered-cosine formulation: after subtracting the mean, `r` is exactly the
    cosine of the two centered vectors.

    Why the floor is relative. `dr/d(y_hat) = (t_hat - r*o_hat)/||o||`, so as the
    prediction flattens toward a constant the gradient diverges — correlation is
    genuinely discontinuous there, since an infinitesimal wiggle can swing `r`
    from -1 to +1. An absolute floor does not help: with eps=1e-8 a constant
    prediction yields gradients of order 1e7, and one such window would wreck the
    step. Flooring `||o||` at `eps * ||t||` instead bounds the gradient at
    `~1/(eps*||t||)` in the data's own units, so the guard is scale-free.

    A constant *target* is separately harmless: its centered norm is zero, so its
    normalised vector is zero, `r = 0`, and it contributes no gradient at all.
    """
    if scope == 'flat':
        o = out.reshape(out.shape[0], -1)
        t = tgt.reshape(tgt.shape[0], -1)
        dim = 1
    else:                                   # per (sample, channel) along time
        o, t, dim = out, tgt, 1

    o = o - o.mean(dim=dim, keepdim=True)
    t = t - t.mean(dim=dim, keepdim=True)

    n_t = t.norm(dim=dim, keepdim=True)
    # Detached, so the floor is a constant of the data rather than something the
    # model can shrink to game the objective.
    floor = (eps * n_t.detach()).clamp_min(1e-12)
    o = o / o.norm(dim=dim, keepdim=True).clamp_min(floor)
    t = t / n_t.clamp_min(1e-12)
    r = (o * t).sum(dim=dim)                # [B] or [B, C]

    return r if r.ndim == 1 else r.mean(dim=1)


def pearson_objective(out: torch.Tensor, tgt: torch.Tensor, args):
    """Training objective plus the diagnostics needed to interpret it.

    Returns (loss, info). `loss` is
        w * mean(1 - r) + (1 - w) * mse
    with `w = --pearson_blend` (1.0 = pure correlation).
    """
    r = pearson_r(out, tgt, scope=args.corr_scope)
    corr_loss = (1.0 - r).mean()
    mse = F.mse_loss(out, tgt)

    w = float(args.pearson_blend)
    loss = corr_loss if w >= 1.0 else (w * corr_loss + (1.0 - w) * mse)

    with torch.no_grad():
        # std ratio per sample over the horizon — the affine-drift monitor.
        so = out.std(dim=1).mean()
        st = tgt.std(dim=1).mean()
        info = {
            'pearson_r':   float(r.mean().item()),
            'pearson_min': float(r.min().item()),
            'mse':         float(mse.item()),
            'scale_ratio': float((so / st.clamp_min(1e-12)).item()),
            'bias':        float((out.mean() - tgt.mean()).item()),
        }
    return loss, info


def training_step(model, batch, device, args):
    """Single training step under the Pearson objective."""
    batch_x, batch_y, _bxm, _bym = batch
    batch_x = batch_x.float().to(device)
    batch_y = batch_y.float().to(device)
    out = model(batch_x)[:, -args.pred_len:, :]
    tgt = batch_y[:, -args.pred_len:, :]
    return pearson_objective(out, tgt, args)


@torch.no_grad()
def eval_split(model, loader, device, args) -> dict:
    """Mean correlation and MSE over a whole split."""
    model.eval()
    rs, ms = [], []
    for bx, by, _, _ in loader:
        bx = bx.float().to(device)
        by = by.float().to(device)
        out = model(bx)[:, -args.pred_len:, :]
        tgt = by[:, -args.pred_len:, :]
        rs.append(float(pearson_r(out, tgt, scope=args.corr_scope).mean().item()))
        ms.append(float(F.mse_loss(out, tgt).item()))
    model.train()
    return {'pearson_r': float(np.mean(rs)), 'mse': float(np.mean(ms))}


# ---------------------------------------------------------------------------
# Selection — same ghost scoring, backpropagating the training objective
# ---------------------------------------------------------------------------

def select_by_ghost(
    model:            nn.Module,
    train_batch:      tuple,
    guide_batch:      tuple,
    device:           torch.device,
    args,
    diversity_weight: float = 0.0,
    lr:               float = 1e-4,
):
    """1-pass GREATS scoring under the Pearson objective.

    Structurally identical to train_greats.select_by_ghost; the only change is
    which loss is backpropagated to produce the per-sample gradients. Because
    the objective decomposes per sample, the captured factors are still exactly
    each sample's own gradient.
    """
    was_train = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    bx_tr, by_tr, bxm_tr, bym_tr = train_batch
    bx_gu, by_gu, _,      _      = guide_batch

    B_tr   = bx_tr.shape[0]
    B_gu   = bx_gu.shape[0]
    n_vars = bx_tr.shape[2]

    bx_tr = bx_tr.float().to(device)
    by_tr = by_tr.float().to(device)
    bx_gu = bx_gu.float().to(device)
    by_gu = by_gu.float().to(device)

    bx_all = torch.cat([bx_tr, bx_gu], dim=0)
    by_all = torch.cat([by_tr, by_gu], dim=0)

    handles, caches = _register_scoring_hooks(model)
    out_all = model(bx_all)[:, -args.pred_len:, :]
    tgt_all = by_all[:, -args.pred_len:, :]
    if args.score_loss == 'mse':
        F.mse_loss(out_all, tgt_all).backward()
    else:
        pearson_objective(out_all, tgt_all, args)[0].backward()
    for h in handles:
        h.remove()
    model.zero_grad(set_to_none=True)

    S = _compute_scores(caches, B_tr, B_gu, n_vars)
    k = max(1, min(int(round(args.selection_ratio * B_tr)), B_tr))

    if S is None:
        sel_idx = torch.arange(B_tr, device=device)
    elif diversity_weight > 0.0:
        row_scores = S.mean(dim=1)
        S_tr_tr = _compute_s_tr_tr(caches, B_tr, B_gu, n_vars)
        if S_tr_tr is not None:
            sel_idx = _greedy_diverse_topk(row_scores, S_tr_tr, k, lr, diversity_weight)
        else:
            sel_idx = torch.topk(row_scores, k=k, largest=True).indices
    else:
        sel_idx = torch.topk(S.mean(dim=1), k=k, largest=True).indices

    if was_train:
        model.train()

    def _sel(t):
        return t[sel_idx.cpu()] if isinstance(t, torch.Tensor) else t

    selected_batch = (_sel(bx_tr.cpu()), _sel(by_tr.cpu()), _sel(bxm_tr), _sel(bym_tr))
    return sel_idx, selected_batch


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(
        description='CATS — GREATS trained on Pearson correlation instead of MSE')
    # Data
    p.add_argument('--data',        type=str, nargs='+', default=['ETTh1'])
    p.add_argument('--greats_data', type=str, nargs='+', default=['ETTh1'])
    p.add_argument('--features',    type=str,   default='M')
    p.add_argument('--target',      type=str,   default='OT')
    p.add_argument('--seq_len',     type=int,   default=96)
    p.add_argument('--label_len',   type=int,   default=48)
    p.add_argument('--pred_len',    type=int,   default=96)
    p.add_argument('--batch_size',  type=int,   default=32)
    p.add_argument('--num_workers', type=int,   default=0)
    p.add_argument('--cache_dir',    type=str,  default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--dataset_path', type=str,  default=None)
    p.add_argument('--univariate',      action='store_true')
    p.add_argument('--channels',        type=int, nargs='+', default=None)
    p.add_argument('--downsample',      type=float, default=None)
    p.add_argument('--downsample_seed', type=int,   default=42)
    p.add_argument('--random',          action='store_true')
    p.add_argument('--select_ratio',    type=float, default=None)
    # --- Pearson objective ---
    p.add_argument('--pearson_blend', type=float, default=1.0,
                   help='w in L = w*(1-r) + (1-w)*mse. 1.0 (default) is pure '
                        'correlation — scale- and offset-blind, see the module '
                        'docstring. Below 1 re-anchors the scale with MSE.')
    p.add_argument('--corr_scope', type=str, default='channel',
                   choices=['channel', 'flat'],
                   help="channel: correlate along the horizon per (sample, channel), "
                        'then average — each channel judged on its own shape. '
                        'flat: one correlation per sample over the flattened '
                        '(time, channel) block, dominated by high-amplitude channels.')
    p.add_argument('--score_loss', type=str, default='match',
                   choices=['match', 'mse'],
                   help='Loss backpropagated in the GREATS scoring pass. match '
                        '(default) uses the training objective, so selection is by '
                        'Pearson influence; mse selects by MSE alignment while still '
                        'training on correlation.')
    p.add_argument('--eval_every_epoch', action='store_true',
                   help='Evaluate correlation and MSE on the validation split after '
                        'each epoch (val.py only reports MSE/MAE, which is not the '
                        'quantity this run optimises).')
    # GREATS
    p.add_argument('--guiding_size',      type=int,   default=8)
    p.add_argument('--selection_ratio',   type=float, default=0.5)
    p.add_argument('--greats_start_step', type=int,   default=0)
    p.add_argument('--greats_pause',      type=int,   default=0)
    p.add_argument('--diversity_weight',  type=float, default=0.0)
    p.add_argument('--guiding_fixed',     action='store_true')
    p.add_argument('--guiding_from_end',  action='store_true')
    p.add_argument('--guiding_random',    action='store_true')
    # Training
    p.add_argument('--train_epochs',  type=int,   default=10)
    p.add_argument('--learning_rate', type=float, default=1e-4)
    p.add_argument('--patience',      type=int,   default=3)
    p.add_argument('--checkpoints',   type=str,   default=os.path.join(MODEL_DIR, 'checkpoints'))
    # Model
    p.add_argument('--d_model',            type=int,   default=256)
    p.add_argument('--d_ff',               type=int,   default=256)
    p.add_argument('--n_heads',            type=int,   default=16)
    p.add_argument('--d_layers',           type=int,   default=3)
    p.add_argument('--patch_len',          type=int,   default=24)
    p.add_argument('--stride',             type=int,   default=24)
    p.add_argument('--dropout',            type=float, default=0.2)
    p.add_argument('--QAM_start',          type=float, default=0.1)
    p.add_argument('--QAM_end',            type=float, default=0.2)
    p.add_argument('--query_independence', action='store_true')
    p.add_argument('--store_attn',         action='store_true')
    p.add_argument('--padding_patch',      type=str,   default='end')
    p.add_argument('--gpu', type=int, default=0)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    print('Loading training data ...', flush=True)
    train_ds, train_loader = _data_provider(args, 'train')
    print(f'  train samples : {len(train_ds):,}  ({len(train_loader)} batches)', flush=True)

    val_loader = None
    if args.eval_every_epoch:
        _, val_loader = _data_provider(args, 'val')

    print('Building model ...', flush=True)
    model = build_model(args, train_ds.enc_in).to(device)
    print(f'  enc_in={train_ds.enc_in}  device={device}', flush=True)

    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = OneCycleLR(optimizer, max_lr=args.learning_rate,
                           steps_per_epoch=len(train_loader),
                           epochs=args.train_epochs)

    guiding_pool = _GuidingPool(args)

    print(f'  objective: {args.pearson_blend:.2f}*(1-r) + '
          f'{1 - args.pearson_blend:.2f}*mse   scope={args.corr_scope}'
          f'   scoring={args.score_loss}', flush=True)
    if args.pearson_blend >= 1.0:
        print('  NOTE: pure Pearson is invariant to y_hat -> a*y_hat + b, so the '
              'scale is unconstrained.\n        Watch scale_ratio; val.py MSE will '
              'not be comparable to an MSE-trained run.', flush=True)

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f'Config saved → {cfg_path}', flush=True)
    tee = _Tee(os.path.join(args.checkpoints, 'log.txt'))

    global_step  = 0
    log_every    = max(1, len(train_loader) // 100)
    loss_records = []
    steps_since_log, active_since_log = 0, 0
    r_log, mse_log, sc_log = [], [], []

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses, epoch_r = [], []

            for step, train_batch in enumerate(train_loader, 1):
                greats_active = (
                    global_step >= args.greats_start_step
                    and (global_step - args.greats_start_step) % (args.greats_pause + 1) == 0
                )

                if greats_active:
                    guide_batch = guiding_pool.sample()
                    _, train_batch = select_by_ghost(
                        model, train_batch, guide_batch,
                        device           = device,
                        args             = args,
                        diversity_weight = args.diversity_weight,
                        lr               = args.learning_rate,
                    )
                else:
                    ratio = getattr(args, 'select_ratio', None)
                    if ratio is not None and ratio < 1.0:
                        train_batch = _random_select(train_batch, ratio)

                optimizer.zero_grad()
                loss, info = training_step(model, train_batch, device, args)
                loss.backward()
                optimizer.step()
                scheduler.step()

                loss_val = loss.item()
                epoch_losses.append(loss_val)
                epoch_r.append(info['pearson_r'])
                r_log.append(info['pearson_r'])
                mse_log.append(info['mse'])
                sc_log.append(info['scale_ratio'])

                global_step += 1
                rec = {'global_step': global_step, 'epoch': epoch, 'step': step,
                       'loss': loss_val, 'lr': float(scheduler.get_last_lr()[0]),
                       'greats_active': greats_active}
                rec.update(info)
                loss_records.append(rec)

                steps_since_log  += 1
                active_since_log += int(greats_active)
                if step % log_every == 0 or step == len(train_loader):
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  r={np.mean(r_log):+.4f}'
                          f'  mse={np.mean(mse_log):.4f}'
                          f'  scale={np.mean(sc_log):.3f}'
                          f'  [GREATS {active_since_log}/{steps_since_log} on]',
                          flush=True)
                    steps_since_log, active_since_log = 0, 0
                    r_log, mse_log, sc_log = [], [], []

            ckpt_path = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)
            extra = ''
            if val_loader is not None:
                ev = eval_split(model, val_loader, device, args)
                extra = f"  val_r={ev['pearson_r']:+.4f}  val_mse={ev['mse']:.4f}"
                loss_records.append({'global_step': global_step, 'epoch': epoch,
                                     'val_pearson_r': ev['pearson_r'],
                                     'val_mse': ev['mse']})
            print(f'Epoch {epoch}/{args.train_epochs}'
                  f'  train_loss={np.mean(epoch_losses):.4f}'
                  f'  train_r={np.mean(epoch_r):+.4f}{extra}'
                  f'  -> {ckpt_path}', flush=True)

        print('Done.', flush=True)
    finally:
        tee.close()

    loss_path = os.path.join(args.checkpoints, 'loss_log.json')
    with open(loss_path, 'w') as f:
        json.dump({'config': vars(args), 'steps': loss_records}, f)
    print(f'Loss log saved → {loss_path}', flush=True)

    return model


if __name__ == '__main__':
    train(build_args())
