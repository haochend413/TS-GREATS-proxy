#!/usr/bin/env python3
"""TFPS — train_greats_lossselect.py + S-matrix logging (train_greats_savematrix.py style).

Guiding batch selection is the same two-stage process as train_greats_lossselect.py:
  1. Sample a `guiding_size` candidate pool from the guiding dataset.
  2. Forward-pass the pool (no grad), compute per-sample loss.
  3. Keep the top `final_guiding_size` candidates by loss — this filtered batch
     is the real guiding batch used for GREATS scoring.

Every --save_s_every steps, in addition to the raw [B_tr, B_gu] S matrix, the
mean loss on that step's *filtered* final guiding batch is also logged — both
printed and stored in the record — since that's the quantity the loss-based
filtering is trying to push up (harder guiding samples).

JSON schema (saved to <checkpoints>/s_matrix.json):
{
  "config": { ...all args... },
  "records": [
    {
      "global_step":      100,
      "epoch":            1,
      "B_tr":             32,
      "B_gu":             8,           // == final_guiding_size
      "S":                [[...], ...],   // [B_tr, B_gu]
      "row_scores":       [...],          // [B_tr] final scores used for topk
      "selected":         [i0, i1, ...],  // selected row indices
      "guide_losses":     [...],          // [B_gu] per-sample loss of the filtered guiding batch
      "guide_grad_norms": [...],          // [B_gu] raw gradient norm of each guiding sample
      "guide_loss_mean":  0.1234          // mean(guide_losses) — the logged quantity
    },
    ...
  ]
}

Additionally, every --guide_index_every GREATS-active steps (default: every
step), the underlying dataset indices of the *selected* final guiding samples
are logged to <checkpoints>/guide_indices.json — this is what you'd use to
measure how much overlap there is between the guiding samples picked on
consecutive steps (see visualize_guide_overlap.py):
{
  "config": { ...all args... },
  "final_guiding_size": 8,
  "steps": [
    {"global_step": 1, "epoch": 1, "guide_indices": [i0, i1, ...]},
    ...
  ]
}

Every --save_s_every steps (same cadence as s_matrix.json), the per-sample
loss of *every* sample in the whole guiding dataset is also computed (one
extra forward pass over the full split) and saved to
<checkpoints>/val_loss_snapshots.json, along with which of those samples were
selected as the final guiding batch that step — this is what you'd use to see
where the loss-selected samples sit within the overall guiding loss
distribution (see visualize_val_loss.py):
{
  "config": { ...all args... },
  "dataset_len": 12345,
  "snapshots": [
    {
      "global_step":       100,
      "epoch":             1,
      "val_losses":        [l0, l1, ..., l_{N-1}],   // [dataset_len], per dataset index
      "selected_indices":  [i0, i1, ...]              // dataset indices selected this step
    },
    ...
  ]
}
"""

import sys
import os
import copy
import json
import argparse
import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)
sys.path.insert(0, MODEL_DIR)

from model import Model
from data_provider import multi_data_provider, univariate_data_provider, downsample_dataset, shuffle_dataset
from train import build_model, training_step, _Tee, _random_select
from train_greats_lossselect import _data_provider, _GuidingPool, _model_forward
from utils.greats import _per_sample_loss, _select_top_loss_with_idx, select_and_return_s, _full_dataset_losses, _GuideIndexTracker


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(description='TFPS — GREATS + loss-based guiding subselection + S-matrix logging')
    p.add_argument('--data',             type=str, nargs='+', default=['ETTh1'])
    p.add_argument('--greats_data',      type=str, nargs='+', default=['ETTh1'])
    p.add_argument('--features',         type=str,   default='M')
    p.add_argument('--target',           type=str,   default='OT')
    p.add_argument('--seq_len',          type=int,   default=96)
    p.add_argument('--label_len',        type=int,   default=48)
    p.add_argument('--pred_len',         type=int,   default=96)
    p.add_argument('--batch_size',       type=int,   default=32)
    p.add_argument('--num_workers',      type=int,   default=0)
    p.add_argument('--cache_dir',        type=str,   default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--dataset_path',     type=str,   default=None)
    p.add_argument('--univariate',       action='store_true')
    p.add_argument('--downsample',       type=float, default=None)
    p.add_argument('--downsample_seed',  type=int,   default=42)
    p.add_argument('--random',           action='store_true')
    p.add_argument('--select_ratio',     type=float, default=None,
                   help='Fraction of each batch to keep via random selection during warmup, (0, 1]')
    p.add_argument('--guiding_size',       type=int,   default=32,
                   help='Size of the candidate guiding pool sampled each step, before loss filtering')
    p.add_argument('--final_guiding_size', type=int,   default=None,
                   help='Number of top-loss candidates (out of guiding_size) kept as the real '
                        'guiding batch passed to GREATS scoring. Default: same as guiding_size '
                        '(no filtering). Must be <= guiding_size.')
    p.add_argument('--selection_ratio',   type=float, default=0.5)
    p.add_argument('--greats_start_step', type=int,   default=0)
    p.add_argument('--greats_pause',      type=int,   default=0,
                   help='Steps to skip between GREATS applications, after greats_start_step. '
                        '0 = every step, 1 = every other step, 2 = every third step, etc.')
    p.add_argument('--guiding_fixed',     action='store_true')
    p.add_argument('--guiding_from_end',  action='store_true')
    p.add_argument('--ckpt',             type=str,   default='best_e1')
    p.add_argument('--train_epochs',     type=int,   default=10)
    p.add_argument('--learning_rate',    type=float, default=1e-4)
    p.add_argument('--patience',         type=int,   default=3)
    p.add_argument('--checkpoints',      type=str,   default=os.path.join(MODEL_DIR, 'checkpoints'))
    p.add_argument('--d_model',       type=int,   default=128)
    p.add_argument('--d_ff',          type=int,   default=256)
    p.add_argument('--n_heads',       type=int,   default=16)
    p.add_argument('--e_layers',      type=int,   default=3)
    p.add_argument('--d_layers',      type=int,   default=1)
    p.add_argument('--dropout',       type=float, default=0.2)
    p.add_argument('--fc_dropout',    type=float, default=0.2)
    p.add_argument('--head_dropout',  type=float, default=0.0)
    p.add_argument('--patch_len',     type=int,   default=16)
    p.add_argument('--stride',        type=int,   default=8)
    p.add_argument('--padding_patch', type=str,   default='end')
    p.add_argument('--revin',         type=int,   default=1)
    p.add_argument('--affine',        type=int,   default=0)
    p.add_argument('--subtract_last', type=int,   default=0)
    p.add_argument('--decomposition', type=int,   default=0)
    p.add_argument('--kernel_size',   type=int,   default=25)
    p.add_argument('--individual',    type=int,   default=0)
    p.add_argument('--T_num_expert',  type=int,   default=8)
    p.add_argument('--T_top_k',       type=int,   default=1)
    p.add_argument('--F_num_expert',  type=int,   default=8)
    p.add_argument('--F_top_k',       type=int,   default=1)
    p.add_argument('--eta',           type=float, default=5.0)
    p.add_argument('--gpu',              type=int,   default=0)
    p.add_argument('--save_s_every',     type=int,   default=100,
                   help='Save S matrix + guide loss stats every this many global steps (default: 100)')
    p.add_argument('--guide_index_every', type=int,  default=1,
                   help='Log the selected final-guiding sample indices every this many GREATS-active '
                        'steps (default: 1 = every active step, needed to compare adjacent steps).')
    p.add_argument('--val_loss_batch_size', type=int, default=256,
                   help='Batch size used for the full guiding-dataset forward pass saved every '
                        '--save_s_every steps to val_loss_snapshots.json (default: 256). '
                        'Independent of guiding_size/final_guiding_size — this always covers the '
                        'whole dataset.')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    final_guiding_size = args.final_guiding_size or args.guiding_size
    if final_guiding_size > args.guiding_size:
        raise ValueError('--final_guiding_size cannot exceed --guiding_size')

    print('Loading training data ...', flush=True)
    train_ds, train_loader = _data_provider(args, 'train')
    print(f'  train samples : {len(train_ds):,}  ({len(train_loader)} batches)', flush=True)

    print('Building model ...', flush=True)
    model = build_model(args, train_ds.enc_in).to(device)
    print(f'  enc_in={train_ds.enc_in}  device={device}', flush=True)
    print(f'  guiding_size={args.guiding_size}  final_guiding_size={final_guiding_size}', flush=True)

    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = OneCycleLR(optimizer, max_lr=args.learning_rate,
                           steps_per_epoch=len(train_loader),
                           epochs=args.train_epochs)

    guiding_pool  = _GuidingPool(args)
    model_forward = _model_forward(args, device)
    index_tracker = _GuideIndexTracker(args, len(guiding_pool.loader.dataset))

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    guide_dataset = guiding_pool.loader.dataset
    print(f'  guiding dataset size: {len(guide_dataset):,}', flush=True)

    tee         = _Tee(os.path.join(args.checkpoints, 'log.txt'))
    log_every   = max(1, len(train_loader) // 100)
    global_step = 0
    records     = []
    guide_index_records = []
    val_loss_records     = []
    steps_since_log  = 0
    active_since_log = 0

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, train_batch in enumerate(train_loader, 1):
                S_matrix    = None
                row_scores  = None
                sel_idx     = None
                greats_active = (
                    global_step >= args.greats_start_step
                    and (global_step - args.greats_start_step) % (args.greats_pause + 1) == 0
                )

                guide_losses     = None
                guide_grad_norms = None
                guide_dataset_indices = None
                if greats_active:
                    guide_pool_batch = guiding_pool.sample()
                    pool_size    = guide_pool_batch[0].shape[0]
                    pool_indices = index_tracker.next_pool_indices(pool_size)

                    if final_guiding_size < pool_size:
                        pool_losses = _per_sample_loss(model, guide_pool_batch, args.pred_len, device, model_forward)
                        guide_batch, local_idx = _select_top_loss_with_idx(
                            guide_pool_batch, pool_losses, final_guiding_size)
                    else:
                        guide_batch = guide_pool_batch
                        local_idx   = torch.arange(pool_size)
                    guide_dataset_indices = [pool_indices[i] for i in local_idx.tolist()]

                    (sel_idx, train_batch, S_matrix,
                     row_scores, guide_losses, guide_grad_norms) = select_and_return_s(
                        model, train_batch, guide_batch,
                        pred_len        = args.pred_len,
                        device          = device,
                        selection_ratio = args.selection_ratio,
                        model_forward   = model_forward,
                    )
                else:
                    ratio = getattr(args, 'select_ratio', None)
                    if ratio is not None and ratio < 1.0:
                        train_batch = _random_select(train_batch, ratio)

                optimizer.zero_grad()
                loss = training_step(model, train_batch, device, args)
                loss.backward()
                optimizer.step()
                scheduler.step()
                epoch_losses.append(loss.item())
                global_step += 1

                # Save S matrix + guide stats at requested interval
                if greats_active and S_matrix is not None and global_step % args.save_s_every == 0:
                    guide_loss_mean = float(guide_losses.mean())
                    records.append({
                        'global_step':      global_step,
                        'epoch':            epoch,
                        'B_tr':             int(S_matrix.shape[0]),
                        'B_gu':             int(S_matrix.shape[1]),
                        'S':                S_matrix.cpu().tolist(),
                        'row_scores':       row_scores.cpu().tolist(),
                        'selected':         sel_idx.cpu().tolist(),
                        'guide_losses':     guide_losses.tolist(),
                        'guide_grad_norms': guide_grad_norms.tolist(),
                        'guide_loss_mean':  guide_loss_mean,
                    })
                    print(f'  [S-matrix] step {global_step}  '
                          f'guide_loss_mean={guide_loss_mean:.4f}', flush=True)

                    # Full guiding-dataset loss snapshot, with the selected final
                    # guiding samples highlighted (see visualize_val_loss.py)
                    full_val_losses = _full_dataset_losses(
                        model, guide_dataset, args.pred_len, device,
                        batch_size=args.val_loss_batch_size, model_forward=model_forward,
                    )
                    val_loss_records.append({
                        'global_step':      global_step,
                        'epoch':            epoch,
                        'val_losses':       full_val_losses.tolist(),
                        'selected_indices': guide_dataset_indices or [],
                    })

                # Log selected final-guiding sample indices (for overlap analysis)
                if (greats_active and guide_dataset_indices is not None
                        and global_step % args.guide_index_every == 0):
                    guide_index_records.append({
                        'global_step':    global_step,
                        'epoch':          epoch,
                        'guide_indices':  guide_dataset_indices,
                    })

                steps_since_log  += 1
                active_since_log += int(greats_active)
                if step % log_every == 0 or step == len(train_loader):
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  [GREATS {active_since_log}/{steps_since_log} on]',
                          flush=True)
                    steps_since_log  = 0
                    active_since_log = 0

            ckpt_path = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)
            print(f'Epoch {epoch}/{args.train_epochs}  train={np.mean(epoch_losses):.4f}'
                  f'  -> {ckpt_path}', flush=True)

        print('Done.', flush=True)
    finally:
        tee.close()

    # Write S-matrix log
    log_path = os.path.join(args.checkpoints, 's_matrix.json')
    with open(log_path, 'w') as f:
        json.dump({'config': vars(args), 'records': records}, f)
    print(f'S-matrix log saved → {log_path}  ({len(records)} snapshots)', flush=True)

    # Write guide-index log (for overlap analysis)
    gi_path = os.path.join(args.checkpoints, 'guide_indices.json')
    with open(gi_path, 'w') as f:
        json.dump({
            'config':             vars(args),
            'final_guiding_size': final_guiding_size,
            'steps':              guide_index_records,
        }, f)
    print(f'Guide index log saved → {gi_path}  ({len(guide_index_records)} steps)', flush=True)

    # Write full guiding-loss snapshot log
    vl_path = os.path.join(args.checkpoints, 'val_loss_snapshots.json')
    with open(vl_path, 'w') as f:
        json.dump({
            'config':      vars(args),
            'dataset_len': len(guide_dataset),
            'snapshots':   val_loss_records,
        }, f)
    print(f'Val-loss snapshot log saved → {vl_path}  ({len(val_loss_records)} snapshots)', flush=True)

    return model


if __name__ == '__main__':
    train(build_args())
