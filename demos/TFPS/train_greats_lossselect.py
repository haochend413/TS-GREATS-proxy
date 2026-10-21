#!/usr/bin/env python3
"""TFPS — GREATS training with loss-based guiding subselection.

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
from utils.greats import select_by_ghost, _per_sample_loss, _select_top_loss


def _data_provider(args, flag, data_attr='data'):
    names = getattr(args, data_attr)
    if isinstance(names, str):
        names = [names]
    import argparse as _ap
    tmp = _ap.Namespace(**vars(args))
    tmp.data = names
    if getattr(args, 'univariate', False):
        ds, loader = univariate_data_provider(tmp, flag)
    else:
        ds, loader = multi_data_provider(tmp, flag)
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
    return ds, loader


class _GuidingPool:
    """Supplies guiding pool batches of size `guiding_size` from greats_data.

    Two modes (controlled by `guiding_fixed`):
      fixed=True  — draw one pool at startup and return the same tuple every call.
      fixed=False — cycle through the guiding DataLoader, drawing a fresh pool each
                    step (wraps around when the loader is exhausted).
    """

    def __init__(self, args):
        guide_args             = copy.copy(args)
        guide_args.data        = args.greats_data
        guide_args.batch_size  = args.guiding_size
        _, self.loader = _data_provider(guide_args, 'train', data_attr='data')

        self._fixed       = getattr(args, 'guiding_fixed', False)
        self._fixed_batch = None
        self._iter        = None

        if self._fixed:
            if getattr(args, 'guiding_from_end', False):
                ds = self.loader.dataset
                n  = len(ds)
                indices = list(range(max(0, n - args.guiding_size), n))
                sub = torch.utils.data.Subset(ds, indices)
                sub_loader = torch.utils.data.DataLoader(sub, batch_size=args.guiding_size, shuffle=False)
                self._fixed_batch = next(iter(sub_loader))
            else:
                self._fixed_batch = next(iter(self.loader))
        else:
            self._iter = iter(self.loader)

    def sample(self):
        if self._fixed:
            return self._fixed_batch
        try:
            return next(self._iter)
        except StopIteration:
            self._iter = iter(self.loader)
            return next(self._iter)


def _model_forward(args, device):
    pred_len = args.pred_len
    def _fwd(m, bx, by, bxm, bym):
        _, _, out = m(bx)
        return out[:, -pred_len:, :]
    return _fwd


def build_args():
    p = argparse.ArgumentParser(description='TFPS — GREATS training with loss-based guiding subselection')
    # Data
    p.add_argument('--data',            type=str,   nargs='+', default=['ETTh1'])
    p.add_argument('--features',        type=str,   default='M')
    p.add_argument('--target',          type=str,   default='OT')
    p.add_argument('--seq_len',         type=int,   default=96)
    p.add_argument('--label_len',       type=int,   default=48)
    p.add_argument('--pred_len',        type=int,   default=96)
    p.add_argument('--batch_size',      type=int,   default=32)
    p.add_argument('--num_workers',     type=int,   default=0)
    p.add_argument('--cache_dir',       type=str,   default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--dataset_path',    type=str,   default=None)
    p.add_argument('--univariate',      action='store_true')
    p.add_argument('--downsample',      type=float, default=None)
    p.add_argument('--downsample_seed', type=int,   default=42)
    p.add_argument('--random',          action='store_true',
                   help='Globally shuffle the combined training dataset so samples from '
                        'all sources are interleaved, then use shuffle=True in the DataLoader.')
    p.add_argument('--select_ratio',    type=float, default=None,
                   help='Fraction of each batch to keep via random selection during warmup, '
                        'e.g. 0.5. Uses ceil so at least 1 sample is always kept. (0, 1]')
    p.add_argument('--ckpt',            type=str,   default='best_e1',
                   help='Checkpoint name without .pth extension (default: best_e1)')
    # Training
    p.add_argument('--train_epochs',  type=int,   default=10)
    p.add_argument('--learning_rate', type=float, default=1e-4)
    p.add_argument('--patience',      type=int,   default=3)
    p.add_argument('--checkpoints',   type=str,   default=os.path.join(MODEL_DIR, 'checkpoints'))
    # Model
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
    # GREATS-specific
    p.add_argument('--greats_data',       type=str,   nargs='+', default=['ETTh1'],
                   help='Dataset(s) to sample guiding batches from')
    p.add_argument('--guiding_size',       type=int,   default=32,
                   help='Size of the candidate guiding pool sampled each step, before loss filtering')
    p.add_argument('--final_guiding_size', type=int,   default=None,
                   help='Number of top-loss candidates (out of guiding_size) kept as the real '
                        'guiding batch passed to GREATS scoring. Default: same as guiding_size '
                        '(no filtering). Must be <= guiding_size.')
    p.add_argument('--selection_ratio',   type=float, default=0.5,
                   help='Fraction of train batch to keep after GREATS scoring')
    p.add_argument('--greats_start_step', type=int,   default=0,
                   help='Global step at which GREATS selection activates')
    p.add_argument('--greats_pause',      type=int,   default=0,
                   help='Steps to skip between GREATS applications, after greats_start_step. '
                        '0 = every step, 1 = every other step, 2 = every third step, etc.')
    p.add_argument('--guiding_fixed',     action='store_true',
                   help='Fix the candidate guiding pool at startup and reuse it every step '
                        '(default: cycle through the guiding dataset)')
    p.add_argument('--guiding_from_end',  action='store_true',
                   help='When --guiding_fixed, take the last guiding_size samples of greats_data '
                        'instead of the first batch')
    # GPU
    p.add_argument('--gpu', type=int, default=0)
    return p.parse_args()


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

    guiding_pool  = _GuidingPool(args)
    model_forward = _model_forward(args, device)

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
                        pool_losses = _per_sample_loss(model, guide_pool_batch, args.pred_len, device, model_forward)
                        guide_batch = _select_top_loss(guide_pool_batch, pool_losses, final_guiding_size)
                    else:
                        guide_batch = guide_pool_batch

                    _, train_batch = select_by_ghost(
                        model, train_batch, guide_batch,
                        pred_len=args.pred_len,
                        device=device,
                        selection_ratio=args.selection_ratio,
                        model_forward=model_forward,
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
