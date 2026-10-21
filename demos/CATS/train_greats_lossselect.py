#!/usr/bin/env python3
"""GREATS training with loss-based guiding subselection.

Same as train_greats.py, except the guiding batch is chosen in two stages:

  1. Sample a pool of `guiding_size` candidates from the guiding dataset (as before).
  2. Run a forward pass over that pool (no grad) and compute each candidate's
     training loss.
  3. Keep only the top `final_guiding_size` candidates by loss (highest loss
     first) — these are the samples actually passed into GREATS scoring
     (select_by_ghost) as the guiding batch.

The idea: prefer guiding samples the model currently fits worst, rather than
an unfiltered random draw.
"""

import sys
import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from model import Model
from data_provider import multi_data_provider, univariate_data_provider, downsample_dataset, shuffle_dataset
from torch.utils.data import ConcatDataset, Subset
from train_greats import (
    _channel_subset,
    _GuidingPool,
    select_by_ghost,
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
# Data provider
# ---------------------------------------------------------------------------

def _data_provider(args, flag, data_attr='data'):
    if getattr(args, 'univariate', False):
        ds, loader = univariate_data_provider(args, flag, data_attr)
    else:
        ds, loader = multi_data_provider(args, flag, data_attr)

    if flag == 'train' and getattr(args, 'random', False):
        seed = getattr(args, 'downsample_seed', 42)
        ds = shuffle_dataset(ds, seed)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=args.batch_size, shuffle=True,
            num_workers=getattr(args, 'num_workers', 0), drop_last=True,
        )

    ratio = getattr(args, 'downsample', None)
    if flag == 'train' and ratio is not None and ratio < 1.0:
        seed = getattr(args, 'downsample_seed', 42)
        ds = downsample_dataset(ds, ratio, seed)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=args.batch_size, shuffle=True,
            num_workers=getattr(args, 'num_workers', 0), drop_last=True,
        )

    channels = getattr(args, 'channels', None)
    if channels is not None and getattr(args, 'univariate', False):
        ds = _channel_subset(ds, channels)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=args.batch_size, shuffle=(flag == 'train'),
            num_workers=getattr(args, 'num_workers', 0), drop_last=(flag == 'train'),
        )

    return ds, loader


# ---------------------------------------------------------------------------
# Loss-based guiding subselection
# ---------------------------------------------------------------------------

@torch.no_grad()
def _per_sample_loss(model: nn.Module, batch: tuple, pred_len: int, device) -> torch.Tensor:
    """Per-sample MSE loss for a batch, without disturbing model.training state."""
    was_train = model.training
    model.eval()

    bx, by, _, _ = batch
    bx = bx.float().to(device)
    by = by.float().to(device)

    out = model(bx)[:, -pred_len:, :]
    tgt = by[:, -pred_len:, :]
    loss = ((out - tgt) ** 2).mean(dim=tuple(range(1, out.dim())))   # [B]

    if was_train:
        model.train()
    return loss.cpu()


def _select_top_loss(batch: tuple, losses: torch.Tensor, k: int) -> tuple:
    """Keep the k samples with the highest loss."""
    k = min(k, losses.shape[0])
    idx = torch.topk(losses, k=k, largest=True).indices

    def _sel(t):
        return t[idx] if isinstance(t, torch.Tensor) else t

    bx, by, bxm, bym = batch
    return (_sel(bx), _sel(by), _sel(bxm), _sel(bym))


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(description='CATS — GREATS training with loss-based guiding subselection')
    # Data
    p.add_argument('--data',        type=str, nargs='+', default=['ETTh1'],
                   help='Training dataset(s), e.g. --data ETTh1 ETTh2')
    p.add_argument('--greats_data', type=str, nargs='+', default=['ETTh1'],
                   help='Dataset(s) to sample guiding batches from')
    p.add_argument('--features',    type=str,   default='M')
    p.add_argument('--target',      type=str,   default='OT')
    p.add_argument('--seq_len',     type=int,   default=96)
    p.add_argument('--label_len',   type=int,   default=48)
    p.add_argument('--pred_len',    type=int,   default=96)
    p.add_argument('--batch_size',  type=int,   default=32)
    p.add_argument('--num_workers', type=int,   default=0)
    p.add_argument('--cache_dir',    type=str,   default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--dataset_path', type=str,   default=None,
                   help='Directory containing CSV files. If set, load from here instead of downloading from thuml.')
    p.add_argument('--univariate',      action='store_true',
                   help='Expand each channel into an independent sample (enc_in=1). '
                        'Enables mixing datasets with different channel counts.')
    p.add_argument('--channels',        type=int, nargs='+', default=None,
                   help='Channel indices to keep (0-based). Default: all channels. '
                        'Example: --channels 0 3 6')
    p.add_argument('--downsample',      type=float, default=None,
                   help='Fraction of training samples to keep, e.g. 0.1 keeps 10%%. '
                        'Applied after univariate expansion. Val/test are unaffected.')
    p.add_argument('--downsample_seed', type=int,   default=42,
                   help='Random seed for downsampling (default: 42)')
    p.add_argument('--random',          action='store_true',
                   help='Globally shuffle the combined training dataset so samples from '
                        'all sources are interleaved, then use shuffle=True in the DataLoader.')
    p.add_argument('--select_ratio',    type=float, default=None,
                   help='Fraction of each batch to keep via random selection during warmup, '
                        'e.g. 0.5. Uses ceil so at least 1 sample is always kept. (0, 1]')
    # GREATS-specific
    p.add_argument('--guiding_size',       type=int,   default=32,
                   help='Size of the candidate guiding pool sampled each step, before loss filtering')
    p.add_argument('--final_guiding_size', type=int,   default=None,
                   help='Number of top-loss candidates (out of guiding_size) kept as the real '
                        'guiding batch passed to GREATS scoring. Default: same as guiding_size '
                        '(no filtering). Must be <= guiding_size.')
    p.add_argument('--selection_ratio',   type=float, default=0.5,
                   help='Fraction of training batch to keep after GREATS scoring')
    p.add_argument('--greats_start_step', type=int,   default=0,
                   help='Warm-up steps before GREATS activates (0 = from the start)')
    p.add_argument('--greats_pause',      type=int,   default=0,
                   help='Steps to skip between GREATS applications, after greats_start_step. '
                        '0 = every step, 1 = every other step, 2 = every third step, etc.')
    p.add_argument('--diversity_weight',  type=float, default=0.0,
                   help='Penalty multiplier for train-train gradient similarity (0 = plain GREATS topk).')
    p.add_argument('--guiding_fixed',     action='store_true',
                   help='Fix the candidate guiding pool at startup and reuse it every step '
                        '(default: cycle through the guiding dataset)')
    p.add_argument('--guiding_from_end',  action='store_true',
                   help='When --guiding_fixed, take the last guiding_size val samples '
                        '(closest to the test boundary) instead of the first batch')
    p.add_argument('--guiding_random',    action='store_true',
                   help='Draw a fresh random guiding_size batch each step instead of cycling '
                        'through it sequentially. Ignored if --guiding_fixed is set.')
    # Training
    p.add_argument('--train_epochs',   type=int,   default=10)
    p.add_argument('--learning_rate',  type=float, default=1e-4)
    p.add_argument('--patience',       type=int,   default=3)
    p.add_argument('--checkpoints',    type=str,   default=os.path.join(MODEL_DIR, 'checkpoints'))
    # Model (identical to train.py)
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
    # GPU
    p.add_argument('--gpu', type=int, default=0)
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
    print(f'  train samples : {len(train_ds):,}  ({len(train_loader)} batches)'
          + (f'  [downsampled to {args.downsample:.0%}]' if args.downsample else ''),
          flush=True)
    print('Building model ...', flush=True)
    model = build_model(args, train_ds.enc_in).to(device)
    print(f'  enc_in={train_ds.enc_in}  device={device}', flush=True)
    print(f'  guiding_size={args.guiding_size}  final_guiding_size={final_guiding_size}', flush=True)

    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = OneCycleLR(optimizer, max_lr=args.learning_rate,
                           steps_per_epoch=len(train_loader),
                           epochs=args.train_epochs)

    guiding_pool = _GuidingPool(args)

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f'Config saved → {cfg_path}', flush=True)
    tee = _Tee(os.path.join(args.checkpoints, 'log.txt'))

    global_step  = 0
    log_every    = max(1, len(train_loader) // 100)
    loss_records = []   # [{global_step, epoch, step, loss, greats_active}]
    steps_since_log  = 0
    active_since_log = 0

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, train_batch in enumerate(train_loader, 1):
                greats_active = (
                    global_step >= args.greats_start_step
                    and (global_step - args.greats_start_step) % (args.greats_pause + 1) == 0
                )
                if greats_active:
                    guide_pool_batch = guiding_pool.sample()
                    if final_guiding_size < guide_pool_batch[0].shape[0]:
                        pool_losses = _per_sample_loss(model, guide_pool_batch, args.pred_len, device)
                        guide_batch = _select_top_loss(guide_pool_batch, pool_losses, final_guiding_size)
                    else:
                        guide_batch = guide_pool_batch

                    _, train_batch = select_by_ghost(
                        model, train_batch, guide_batch,
                        pred_len=args.pred_len,
                        device=device,
                        selection_ratio=args.selection_ratio,
                        diversity_weight=args.diversity_weight,
                        lr=args.learning_rate,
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
                loss_val = loss.item()
                epoch_losses.append(loss_val)
                global_step += 1
                loss_records.append({'global_step': global_step, 'epoch': epoch,
                                     'step': step, 'loss': loss_val,
                                     'greats_active': greats_active})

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
            status = 'on' if global_step > args.greats_start_step else 'warmup'
            print(f'Epoch {epoch}/{args.train_epochs}  train={np.mean(epoch_losses):.4f}'
                  f'  [GREATS {status}]  -> {ckpt_path}', flush=True)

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
