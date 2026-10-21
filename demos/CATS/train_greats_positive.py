#!/usr/bin/env python3
"""GREATS with a positive-alignment rule instead of a fixed selection ratio.

Identical to `train_greats.py` in every respect except the selection step:

    train_greats.py         sel = topk(scores, k = round(selection_ratio · B))
    this file               sel = { i : score_i > 0 }

Why the sign is the natural cutoff
----------------------------------
GREATS' score is the first-order utility of including sample `i` in the update:
the predicted change in validation loss from that sample's contribution is
`−η·⟨g_i, g_val⟩`. So the sign carries a decision, not just a ranking:

    score_i > 0   including i is predicted to **decrease** validation loss
    score_i < 0   including i is predicted to **increase** it — actively harmful

A fixed ratio ignores that. At `--selection_ratio 0.5` we keep the top 16 of 32
whether 25 of them are beneficial or 5 are, so we routinely train on windows the
estimator says will hurt, and routinely discard windows it says will help. The
positive rule makes the budget **adaptive to the data** rather than a
hyperparameter, which is the same instinct as [15]'s "budget as regularizer"
(they binary-search λ for a target sparsity rather than fixing k).

The catch, and why this script has a companion
----------------------------------------------
Top-k only needs the **ranking** to be roughly right. A threshold at zero needs
the **sign** to be right, which is a much stronger requirement of the estimator.
With a fresh `--guiding_size` minibatch as the guide — what this script uses —
`ĝ_val` is a high-variance estimate, so `sign(⟨g_i, ĝ_val⟩)` is unreliable for
any candidate whose true score is near zero, which is most of them.

**`train_greats_saga_positive.py` is the same rule with a SAGA control-variate
guide over a 2048-window pool.** Run the two together: if positive-selection
works there and fails here, that is direct evidence for the thesis that guide
precision determines which selection operations are licensed.

The diagnostic that measures it is `frac_positive`, logged every step. Under a
pure-noise guide the sign is a coin flip and it sits at ≈0.5 from the start;
under an informative guide it should start away from 0.5 and drift toward it as
training converges and `g_val → 0`.

Budget behaviour
----------------
The number selected now varies per step, so **the realized selection fraction
must be reported when comparing against a fixed-ratio run** — otherwise a win
may just be more data. It is logged per step and summarised per epoch.

    --min_keep N   if fewer than N windows are positive, fall back to the top N
                   by score (default 1: never take an empty step)
    --min_keep 0   skip the optimizer step entirely when nothing is positive.
                   Note this also skips scheduler.step(), so OneCycleLR will not
                   complete its anneal — acceptable if skips are rare, and the
                   skip count is logged so you can check.
    --max_keep N   cap the selection at N windows (0 = uncapped) for compute
                   control; the cap is applied by score order.
    --score_threshold T   use T instead of 0 as the cutoff (default 0.0).

`--diversity_weight` is inherited from train_greats.py and, when > 0, changes the
rule to the theoretically correct stopping criterion rather than a fixed pass:
select greedily by *marginal* gain and stop as soon as the best remaining
marginal score is no longer positive. That is precisely the condition [04]
PartitionSel points at when it observes that GREATS' marginal gain
`⟨g(z), g_val⟩ − η⟨g(z), Σ_S g(z_j)⟩` can go negative and thereby breaks
monotonicity — here it simply terminates the selection.

Usage
-----
    python train_greats_positive.py --data ETTh1 --greats_data ETTh1 \
        --dataset_path ../local_data --univariate \
        --guiding_size 32 --guiding_random --greats_start_step 100 \
        --checkpoints ./runs/positive/ETTh1

    # marginal-gain stopping rule
    ... --diversity_weight 1.0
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
    _GuidingPool,
)

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model    = _cats_train.build_model
training_step  = _cats_train.training_step
_Tee           = _cats_train._Tee
_random_select = _cats_train._random_select


# ---------------------------------------------------------------------------
# Positive-alignment selection
# ---------------------------------------------------------------------------

@torch.no_grad()
def _select_positive(
    scores:    torch.Tensor,
    threshold: float = 0.0,
    min_keep:  int   = 1,
    max_keep:  int   = 0,
) -> torch.Tensor:
    """Indices of every sample above `threshold`, in descending score order."""
    order = torch.argsort(scores, descending=True)
    n_pos = int((scores > threshold).sum().item())

    k = n_pos
    if min_keep > 0:
        k = max(k, min(min_keep, scores.numel()))
    if max_keep > 0:
        k = min(k, max_keep)
    return order[:k]


@torch.no_grad()
def _select_positive_greedy(
    scores:           torch.Tensor,
    S_tr_tr:          torch.Tensor,
    threshold:        float,
    diversity_weight: float,
    lr:               float,
    min_keep:         int = 1,
    max_keep:         int = 0,
) -> torch.Tensor:
    """Greedy selection that stops when the best *marginal* gain turns negative.

    After picking `i`, every remaining candidate's score is reduced by
    `diversity_weight · lr · S_tr_tr[i]` — the effect of `i`'s own update on
    their marginal utility. Selection stops as soon as the best remaining
    marginal score falls to `threshold`, so the set never includes a window
    whose contribution is predicted to be harmful *given what is already
    selected*.
    """
    device   = scores.device
    remain   = scores.clone()
    mask     = torch.ones(len(scores), dtype=torch.bool, device=device)
    pen      = diversity_weight * lr
    selected = []
    cap      = max_keep if max_keep > 0 else len(scores)

    while len(selected) < cap:
        masked = remain.masked_fill(~mask, float('-inf'))
        best   = int(masked.argmax().item())
        if masked[best] <= threshold and len(selected) >= min_keep:
            break
        selected.append(best)
        mask[best] = False
        if not mask.any():
            break
        remain = remain - pen * S_tr_tr[best]

    if not selected:
        selected = [int(scores.argmax().item())]
    return torch.tensor(selected, dtype=torch.long, device=device)


def select_by_ghost_positive(
    model:            nn.Module,
    train_batch:      tuple,
    guide_batch:      tuple,
    pred_len:         int,
    device:           torch.device,
    threshold:        float = 0.0,
    min_keep:         int   = 1,
    max_keep:         int   = 0,
    diversity_weight: float = 0.0,
    lr:               float = 1e-4,
):
    """GREATS scoring, then keep everything with a positive alignment score.

    Returns (sel_idx, selected_batch, info). `sel_idx` may be empty only when
    `min_keep == 0`; the caller is expected to skip the step in that case.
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
    out_all = model(bx_all)[:, -pred_len:, :]
    tgt_all = by_all[:, -pred_len:, :]
    F.mse_loss(out_all, tgt_all).backward()
    for h in handles:
        h.remove()
    model.zero_grad(set_to_none=True)

    S = _compute_scores(caches, B_tr, B_gu, n_vars)
    info: dict = {}

    if S is None:
        sel_idx = torch.arange(B_tr, device=device)
        info['scores_ok'] = False
    else:
        scores = S.mean(dim=1)
        n_pos  = int((scores > threshold).sum().item())
        info.update({
            'n_pos':        n_pos,
            'frac_positive': n_pos / B_tr,
            'score_mean':   float(scores.mean().item()),
            'score_std':    float(scores.std().item()) if B_tr > 1 else 0.0,
            'score_max':    float(scores.max().item()),
            'score_min':    float(scores.min().item()),
        })

        if diversity_weight > 0.0:
            S_tr_tr = _compute_s_tr_tr(caches, B_tr, B_gu, n_vars)
            if S_tr_tr is not None:
                sel_idx = _select_positive_greedy(
                    scores, S_tr_tr, threshold, diversity_weight, lr,
                    min_keep=min_keep, max_keep=max_keep)
            else:
                sel_idx = _select_positive(scores, threshold, min_keep, max_keep)
        else:
            sel_idx = _select_positive(scores, threshold, min_keep, max_keep)

    info['n_selected']    = int(sel_idx.numel())
    info['frac_selected'] = float(sel_idx.numel()) / B_tr

    if was_train:
        model.train()

    if sel_idx.numel() == 0:
        return sel_idx, None, info

    def _sel(t):
        return t[sel_idx.cpu()] if isinstance(t, torch.Tensor) else t

    selected_batch = (_sel(bx_tr.cpu()), _sel(by_tr.cpu()), _sel(bxm_tr), _sel(bym_tr))
    return sel_idx, selected_batch, info


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(
        description='CATS — GREATS keeping every positively-aligned sample')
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
    p.add_argument('--select_ratio',    type=float, default=None,
                   help='Random sub-selection ratio during warm-up only.')
    # GREATS
    p.add_argument('--guiding_size',      type=int,   default=8)
    p.add_argument('--greats_start_step', type=int,   default=0)
    p.add_argument('--greats_pause',      type=int,   default=0)
    p.add_argument('--diversity_weight',  type=float, default=0.0,
                   help='> 0 switches to greedy marginal-gain selection that stops '
                        'when the best remaining marginal score is no longer positive.')
    p.add_argument('--guiding_fixed',     action='store_true')
    p.add_argument('--guiding_from_end',  action='store_true')
    p.add_argument('--guiding_random',    action='store_true')
    # --- positive-alignment rule ---
    p.add_argument('--score_threshold', type=float, default=0.0,
                   help='Cutoff on the alignment score (default 0.0 = keep everything '
                        'predicted to reduce validation loss).')
    p.add_argument('--min_keep', type=int, default=1,
                   help='Minimum windows to keep when too few are positive. '
                        '0 = skip the optimizer step entirely (also skips the LR '
                        'scheduler, so OneCycle will not finish its anneal).')
    p.add_argument('--max_keep', type=int, default=0,
                   help='Cap on windows kept per step (0 = uncapped), applied by score '
                        'order. Use to bound per-step compute.')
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

    print('Building model ...', flush=True)
    model = build_model(args, train_ds.enc_in).to(device)
    print(f'  enc_in={train_ds.enc_in}  device={device}', flush=True)

    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = OneCycleLR(optimizer, max_lr=args.learning_rate,
                           steps_per_epoch=len(train_loader),
                           epochs=args.train_epochs)

    guiding_pool = _GuidingPool(args)
    print(f'  rule: keep score > {args.score_threshold}'
          f'  min_keep={args.min_keep}  max_keep={args.max_keep or "none"}'
          + (f'  greedy marginal-gain (w={args.diversity_weight})'
             if args.diversity_weight > 0 else ''), flush=True)

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f'Config saved → {cfg_path}', flush=True)
    tee = _Tee(os.path.join(args.checkpoints, 'log.txt'))

    global_step   = 0
    log_every     = max(1, len(train_loader) // 100)
    loss_records  = []
    skipped_steps = 0
    steps_since_log, active_since_log = 0, 0
    frac_log, pos_log, epoch_fracs = [], [], []

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []
            epoch_fracs  = []

            for step, train_batch in enumerate(train_loader, 1):
                greats_active = (
                    global_step >= args.greats_start_step
                    and (global_step - args.greats_start_step) % (args.greats_pause + 1) == 0
                )

                rec = {'global_step': global_step + 1, 'epoch': epoch, 'step': step,
                       'lr': float(scheduler.get_last_lr()[0]),
                       'greats_active': greats_active}

                if greats_active:
                    guide_batch = guiding_pool.sample()
                    _, sel_batch, info = select_by_ghost_positive(
                        model, train_batch, guide_batch,
                        pred_len         = args.pred_len,
                        device           = device,
                        threshold        = args.score_threshold,
                        min_keep         = args.min_keep,
                        max_keep         = args.max_keep,
                        diversity_weight = args.diversity_weight,
                        lr               = args.learning_rate,
                    )
                    rec.update(info)
                    if 'frac_selected' in info:
                        frac_log.append(info['frac_selected'])
                        epoch_fracs.append(info['frac_selected'])
                    if 'frac_positive' in info:
                        pos_log.append(info['frac_positive'])

                    if sel_batch is None:            # nothing positive, min_keep=0
                        skipped_steps += 1
                        rec['loss'] = None
                        rec['skipped'] = True
                        loss_records.append(rec)
                        global_step += 1
                        steps_since_log += 1
                        continue
                    train_batch = sel_batch
                else:
                    ratio = getattr(args, 'select_ratio', None)
                    if ratio is not None and ratio < 1.0:
                        train_batch = _random_select(train_batch, ratio)

                optimizer.zero_grad()
                loss = training_step(model, train_batch, device, args)
                loss.backward()
                optimizer.step()
                scheduler.step()

                loss_val = loss.item()
                epoch_losses.append(loss_val)
                global_step += 1
                rec['loss'] = loss_val
                loss_records.append(rec)

                steps_since_log  += 1
                active_since_log += int(greats_active)
                if step % log_every == 0 or step == len(train_loader):
                    extra = ''
                    if frac_log:
                        extra = (f'  kept={np.mean(frac_log):.1%}'
                                 f'  pos={np.mean(pos_log):.1%}')
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  [GREATS {active_since_log}/{steps_since_log} on]{extra}',
                          flush=True)
                    steps_since_log, active_since_log = 0, 0
                    frac_log, pos_log = [], []

            ckpt_path = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)
            kept = f'  kept={np.mean(epoch_fracs):.1%}' if epoch_fracs else ''
            print(f'Epoch {epoch}/{args.train_epochs}  train={np.mean(epoch_losses):.4f}'
                  f'{kept}  -> {ckpt_path}', flush=True)

        print('Done.', flush=True)
    finally:
        tee.close()

    fracs = [r['frac_selected'] for r in loss_records if 'frac_selected' in r]
    if fracs:
        print(f'Realized selection fraction: mean={np.mean(fracs):.3f}'
              f'  min={np.min(fracs):.3f}  max={np.max(fracs):.3f}'
              f'  (compare against --selection_ratio in fixed-budget runs)', flush=True)
    if skipped_steps:
        print(f'Skipped steps (no positive samples): {skipped_steps}', flush=True)

    loss_path = os.path.join(args.checkpoints, 'loss_log.json')
    with open(loss_path, 'w') as f:
        json.dump({'config': vars(args), 'steps': loss_records,
                   'skipped_steps': skipped_steps}, f)
    print(f'Loss log saved → {loss_path}', flush=True)

    return model


if __name__ == '__main__':
    train(build_args())
