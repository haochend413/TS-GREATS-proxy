#!/usr/bin/env python3
"""train_greats.py with the option to score through a random projection.

This is the controlled A/B for the sketch used by train_greats_saga.py.  The two
scoring paths compute the *same mathematical quantity* --

    exact:      row_scores = S.mean(dim=1),  S = G_tr @ G_gu^T   (via _compute_scores)
    projected:  row_scores = G_tr_proj @ G_gu_proj.mean(dim=0)

-- because S.mean(1) = G_tr @ G_gu^T @ (1/B_gu) 1 = G_tr @ mean(G_gu).  The exact
path never materializes G; it accumulates inner products layer by layer.  The
projected path materializes a *sketched* G using the same Kronecker projection as
the SAGA script.  So with --project on vs off, and everything else held fixed,
any difference in behaviour is attributable to sketching error alone.

Run it both ways to size --proj_rank before committing to a long SAGA run:

  # exact (identical to train_greats.py)
  python train_greats_proj.py --data ETTh1 --guiding_size 32 --guiding_random \
      --checkpoints ./ck_exact

  # sketched at rank 16
  python train_greats_proj.py --data ETTh1 --guiding_size 32 --guiding_random \
      --project --proj_rank 16 --checkpoints ./ck_r16

If the loss curves track each other, the rank is high enough.

Note on the loss used for scoring: this script keeps train_greats.py's
``F.mse_loss(out_all, tgt_all)``, whose 1/B_total factor scales every per-sample
gradient identically and therefore does not affect the ranking.  (train_greats_saga.py
must use a batch-size-independent loss instead, because it writes gradients to a
persistent cache across differently-sized batches -- that difference is
deliberate and does not apply here.)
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
    _to_bth,
    _compute_scores,
    _compute_s_tr_tr,
    _greedy_diverse_topk,
    _GuidingPool,
)
from train_greats_saga import _GradProjector, _project_grads

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model    = _cats_train.build_model
training_step  = _cats_train.training_step
_Tee           = _cats_train._Tee
_random_select = _cats_train._random_select


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def select_by_ghost_proj(
    model, train_batch, guide_batch, pred_len, device,
    selection_ratio, diversity_weight=0.0, lr=1e-4, projector=None,
):
    """GREATS selection, optionally scoring through a random projection.

    projector=None  -> exact layer-wise inner products (train_greats.py behaviour)
    projector set   -> sketched gradients, scores = G_tr @ mean(G_gu)

    Returns (sel_idx, selected_batch, D_proj) where D_proj is the sketch
    dimension (None on the exact path), reported once for calibration.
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

    k      = max(1, min(int(round(selection_ratio * B_tr)), B_tr))
    D_proj = None

    if projector is None:
        # ---- exact path: identical to train_greats.py ----
        S = _compute_scores(caches, B_tr, B_gu, n_vars)
        if S is None:
            sel_idx = torch.arange(k, device=device)
        else:
            row_scores = S.mean(dim=1)
            if diversity_weight > 0.0:
                S_tr_tr = _compute_s_tr_tr(caches, B_tr, B_gu, n_vars)
                sel_idx = _greedy_diverse_topk(
                    row_scores, S_tr_tr, k, lr, diversity_weight)
            else:
                sel_idx = torch.topk(row_scores, k=k, largest=True).indices
    else:
        # ---- projected path: same quantity, sketched ----
        G = _project_grads(caches, B_tr + B_gu, n_vars, projector)
        if G is None:
            sel_idx = torch.arange(k, device=device)
        else:
            D_proj = G.shape[1]
            G_tr   = G[:B_tr]
            G_gu   = G[B_tr:]
            # S.mean(1) == G_tr @ mean(G_gu) — computed without forming S.
            row_scores = G_tr @ G_gu.mean(dim=0)
            if diversity_weight > 0.0:
                S_tr_tr = G_tr @ G_tr.T
                sel_idx = _greedy_diverse_topk(
                    row_scores, S_tr_tr, k, lr, diversity_weight)
            else:
                sel_idx = torch.topk(row_scores, k=k, largest=True).indices

    if was_train:
        model.train()

    def _sel(t):
        return t[sel_idx.cpu()] if isinstance(t, torch.Tensor) else t

    selected = (_sel(bx_tr.cpu()), _sel(by_tr.cpu()), _sel(bxm_tr), _sel(bym_tr))
    return sel_idx, selected, D_proj


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(
        description='CATS — GREATS with optional random-projection scoring')

    # Data
    p.add_argument('--data',            type=str, nargs='+', default=['ETTh1'])
    p.add_argument('--greats_data',     type=str, nargs='+', default=['ETTh1'])
    p.add_argument('--features',        type=str,   default='M')
    p.add_argument('--target',          type=str,   default='OT')
    p.add_argument('--seq_len',         type=int,   default=96)
    p.add_argument('--label_len',       type=int,   default=48)
    p.add_argument('--pred_len',        type=int,   default=96)
    p.add_argument('--batch_size',      type=int,   default=32)
    p.add_argument('--num_workers',     type=int,   default=0)
    p.add_argument('--cache_dir',       type=str,
                   default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--dataset_path',    type=str,   default=None)
    p.add_argument('--univariate',      action='store_true')
    p.add_argument('--channels',        type=int,   nargs='+', default=None)
    p.add_argument('--downsample',      type=float, default=None)
    p.add_argument('--downsample_seed', type=int,   default=42)
    p.add_argument('--random',          action='store_true')
    p.add_argument('--select_ratio',    type=float, default=None,
                   help='Random batch sub-selection ratio during warmup (0,1]')

    # --- the two new flags ---
    p.add_argument('--project',   action='store_true',
                   help='Score through the Kronecker random projection instead of '
                        'exact layer-wise inner products. Off = identical to '
                        'train_greats.py; on = the sketch used by train_greats_saga.py.')
    p.add_argument('--proj_rank', type=int, default=16,
                   help='Sketch rank r (only used with --project). A Linear layer '
                        'contributes r*r dims, so cost grows quadratically in r '
                        'while sketching error falls roughly as 1/sqrt(r).')

    # GREATS
    p.add_argument('--guiding_size',      type=int,   default=8)
    p.add_argument('--guiding_fixed',     action='store_true')
    p.add_argument('--guiding_from_end',  action='store_true')
    p.add_argument('--guiding_random',    action='store_true')
    p.add_argument('--selection_ratio',   type=float, default=0.5)
    p.add_argument('--greats_start_step', type=int,   default=0)
    p.add_argument('--diversity_weight',  type=float, default=0.0,
                   help='GhostSuite diversity penalty (0 = plain topk). Applied on '
                        'whichever scoring path is active.')

    # Training
    p.add_argument('--train_epochs',  type=int,   default=10)
    p.add_argument('--learning_rate', type=float, default=1e-4)
    p.add_argument('--patience',      type=int,   default=3)
    p.add_argument('--checkpoints',   type=str,
                   default=os.path.join(MODEL_DIR, 'checkpoints'))
    p.add_argument('--ckpt',          type=str,   default='best_e1')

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
    p.add_argument('--gpu',                type=int,   default=0)

    return p.parse_args()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    print('Loading training data ...', flush=True)
    train_ds, train_loader = _data_provider(args, 'train')
    print(f'  train samples : {len(train_ds):,}  ({len(train_loader)} batches)',
          flush=True)

    print('Building model ...', flush=True)
    model = build_model(args, train_ds.enc_in).to(device)
    print(f'  enc_in={train_ds.enc_in}  device={device}', flush=True)

    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = OneCycleLR(optimizer, max_lr=args.learning_rate,
                           steps_per_epoch=len(train_loader),
                           epochs=args.train_epochs)

    guiding_pool = _GuidingPool(args)

    # Projector is created once and reused, so the sketch is fixed for the run.
    if args.project:
        projector = _GradProjector(args.proj_rank, args.downsample_seed, device)
        print(f'  scoring: PROJECTED  rank={args.proj_rank}', flush=True)
    else:
        projector = None
        print('  scoring: EXACT (identical to train_greats.py)', flush=True)

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f'Config saved → {cfg_path}', flush=True)

    tee = _Tee(os.path.join(args.checkpoints, 'log.txt'))
    log_every = max(1, len(train_loader) // 100)

    global_step  = 0
    loss_records = []
    reported_dim = False

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, train_batch in enumerate(train_loader, 1):
                greats_active = (global_step >= args.greats_start_step)

                if greats_active:
                    guide_batch = guiding_pool.sample()
                    _, train_batch, D_proj = select_by_ghost_proj(
                        model, train_batch, guide_batch,
                        pred_len         = args.pred_len,
                        device           = device,
                        selection_ratio  = args.selection_ratio,
                        diversity_weight = args.diversity_weight,
                        lr               = args.learning_rate,
                        projector        = projector,
                    )
                    if D_proj is not None and not reported_dim:
                        print(f'  projected dim D={D_proj:,} '
                              f'(rank={args.proj_rank})', flush=True)
                        reported_dim = True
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
                loss_records.append({
                    'global_step':   global_step,
                    'epoch':         epoch,
                    'step':          step,
                    'loss':          loss_val,
                    'greats_active': greats_active,
                })

                if step % log_every == 0 or step == len(train_loader):
                    status = 'on' if greats_active else 'warmup'
                    mode   = f'proj r={args.proj_rank}' if args.project else 'exact'
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  [GREATS {status}  {mode}]', flush=True)

            ckpt_path = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)
            print(f'Epoch {epoch}/{args.train_epochs}'
                  f'  train={np.mean(epoch_losses):.4f}'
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
