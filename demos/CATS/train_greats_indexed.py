#!/usr/bin/env python3
"""GREATS training with exact guiding-sample indices and configurable batch reuse.

Three additions over train_greats.py:

  --guiding_indices  I [I ...]
        Exact integer indices into the validation split of --greats_data.
        When provided, the guide batch is always exactly these samples —
        ignores --guiding_size / --guiding_fixed / --guiding_from_end.

  --guide_reuse_steps  N  (default 1)
        Hold the same guiding batch for N consecutive GREATS-active steps
        before drawing a fresh one.  When --guiding_indices is set the batch
        never changes anyway, so this flag has no visible effect.
        N=1 reproduces the original train_greats.py behaviour.

  --greats_pause  N  (default 0)
        Apply GREATS only on every (N+1)-th step after --greats_start_step
        (0 = every step, 1 = every other step, ...).  Paused steps train on
        the full unfiltered batch and do NOT count toward --guide_reuse_steps.

Usage examples
--------------
  # Pin guide batch to val samples 0, 5, 12, 47; reuse each for 4 steps
  python train_greats_indexed.py \
      --data ETTh1 --greats_data ETTh1 \
      --guiding_indices 0 5 12 47 \
      --guide_reuse_steps 4 \
      --greats_start_step 100 --selection_ratio 0.5

  # Cycling pool with reuse (no pinned indices)
  python train_greats_indexed.py \
      --data ETTh1 --greats_data ETTh1 \
      --guiding_size 8 --guide_reuse_steps 8 \
      --greats_pause 1
"""

import sys
import os
import json
import argparse
import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from data_provider import multi_data_provider, univariate_data_provider
from train_greats import (
    _data_provider,
    _channel_subset,
    select_by_ghost,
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
# Fixed guide batch from explicit indices
# ---------------------------------------------------------------------------

def _build_indexed_guide(args):
    """Load the val split of --greats_data and return the batch at --guiding_indices.

    Returns a collated batch tuple (bx, by, bxm, bym) and the resolved indices.
    """
    guide_args      = argparse.Namespace(**vars(args))
    guide_args.data = args.greats_data

    if getattr(args, 'univariate', False):
        ds, _ = univariate_data_provider(guide_args, 'val')
    else:
        ds, _ = multi_data_provider(guide_args, 'val')

    n = len(ds)
    bad = [i for i in args.guiding_indices if i < 0 or i >= n]
    if bad:
        raise ValueError(
            f'--guiding_indices {bad} are out of range for val dataset (size {n})')

    batch = torch.utils.data.default_collate(
        [ds[i] for i in args.guiding_indices])
    print(f'  guide batch: {len(args.guiding_indices)} samples'
          f'  indices={args.guiding_indices}', flush=True)
    return batch


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(
        description='CATS — GREATS with pinned guide indices and batch reuse')

    # Data
    p.add_argument('--data',             type=str, nargs='+', default=['ETTh1'])
    p.add_argument('--greats_data',      type=str, nargs='+', default=['ETTh1'])
    p.add_argument('--features',         type=str,   default='M')
    p.add_argument('--target',           type=str,   default='OT')
    p.add_argument('--seq_len',          type=int,   default=96)
    p.add_argument('--label_len',        type=int,   default=48)
    p.add_argument('--pred_len',         type=int,   default=96)
    p.add_argument('--batch_size',       type=int,   default=32)
    p.add_argument('--num_workers',      type=int,   default=0)
    p.add_argument('--cache_dir',        type=str,
                   default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--dataset_path',     type=str,   default=None)
    p.add_argument('--univariate',       action='store_true')
    p.add_argument('--channels',         type=int,   nargs='+', default=None)
    p.add_argument('--downsample',       type=float, default=None)
    p.add_argument('--downsample_seed',  type=int,   default=42)
    p.add_argument('--random',           action='store_true')
    p.add_argument('--select_ratio',     type=float, default=None,
                   help='Random batch sub-selection ratio during warmup (0,1]')

    # GREATS
    p.add_argument('--guiding_indices',  type=int,   nargs='+', default=None,
                   help='Exact val-dataset indices for the guide batch '
                        '(e.g. --guiding_indices 0 5 12 47). '
                        'When set, --guiding_size / --guiding_fixed / '
                        '--guiding_from_end are ignored.')
    p.add_argument('--guiding_size',     type=int,   default=8,
                   help='Guide batch size when --guiding_indices is not set')
    p.add_argument('--guiding_fixed',    action='store_true',
                   help='Fix the guide batch to the first chunk at startup '
                        '(ignored when --guiding_indices is set)')
    p.add_argument('--guiding_from_end', action='store_true',
                   help='With --guiding_fixed, take the last guiding_size samples')
    p.add_argument('--guiding_random',   action='store_true',
                   help='Draw a fresh random guide batch each time '
                        '(ignored when --guiding_indices is set)')
    p.add_argument('--selection_ratio',  type=float, default=0.5,
                   help='Fraction of training batch to keep after GREATS scoring')
    p.add_argument('--greats_start_step', type=int,  default=0,
                   help='Warmup steps before GREATS activates (0 = from start)')
    p.add_argument('--greats_pause',     type=int,   default=0,
                   help='Skip N steps between GREATS applications after '
                        'greats_start_step (0=every step, 1=every other, …). '
                        'Paused steps train on the full batch and do not count '
                        'toward --guide_reuse_steps.')
    p.add_argument('--guide_reuse_steps', type=int,  default=1,
                   help='Hold the same guide batch for N GREATS-active steps '
                        'before drawing a fresh one (default 1 = fresh every step). '
                        'Has no visible effect when --guiding_indices is set.')
    p.add_argument('--diversity_weight', type=float, default=0.0,
                   help='GhostSuite diversity penalty multiplier '
                        '(0 = plain GREATS topk, 1.0 = GhostSuite default)')

    # Training
    p.add_argument('--train_epochs',   type=int,   default=10)
    p.add_argument('--learning_rate',  type=float, default=1e-4)
    p.add_argument('--patience',       type=int,   default=3)
    p.add_argument('--checkpoints',    type=str,
                   default=os.path.join(MODEL_DIR, 'checkpoints'))
    p.add_argument('--ckpt',           type=str,   default='best_e1')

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

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f'Config saved → {cfg_path}', flush=True)

    tee = _Tee(os.path.join(args.checkpoints, 'log.txt'))
    log_every = max(1, len(train_loader) // 100)

    # Guide batch source: pinned indices vs cycling pool
    if args.guiding_indices is not None:
        fixed_guide_batch = _build_indexed_guide(args)
        guiding_pool      = None
        print(f'  guide mode: pinned indices {args.guiding_indices}', flush=True)
    else:
        fixed_guide_batch = None
        guiding_pool      = _GuidingPool(args)
        print(f'  guide mode: pool  guiding_size={args.guiding_size}'
              f'  guide_reuse_steps={args.guide_reuse_steps}', flush=True)

    # Reuse state
    current_guide_batch = None  # None = must draw before next GREATS step
    steps_on_batch      = 0

    global_step  = 0
    loss_records = []

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, train_batch in enumerate(train_loader, 1):
                greats_active = (
                    global_step >= args.greats_start_step
                    and (global_step - args.greats_start_step)
                        % (args.greats_pause + 1) == 0
                )

                if greats_active:
                    # Refresh guide batch when the reuse window expires
                    if current_guide_batch is None:
                        if fixed_guide_batch is not None:
                            current_guide_batch = fixed_guide_batch
                        else:
                            current_guide_batch = guiding_pool.sample()
                        steps_on_batch = 0

                    _, train_batch = select_by_ghost(
                        model, train_batch, current_guide_batch,
                        pred_len         = args.pred_len,
                        device           = device,
                        selection_ratio  = args.selection_ratio,
                        diversity_weight = args.diversity_weight,
                        lr               = args.learning_rate,
                    )

                    steps_on_batch += 1
                    # When the window expires: allow refresh next active step
                    # (pinned-index mode: fixed_guide_batch is re-assigned, no real change)
                    if steps_on_batch >= args.guide_reuse_steps:
                        current_guide_batch = None

                else:
                    # Warmup or paused: optional random sub-selection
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
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  [GREATS {status}]', flush=True)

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
