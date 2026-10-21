#!/usr/bin/env python3
"""train_greats_lossselect_savematrix.py, but the filtered guiding batch is
reused across steps until its guide loss has "converged", instead of being
redrawn every active step.

Rationale: the loss-based filtering in train_greats_lossselect.py always picks
the *currently* hardest guiding samples. But redrawing every step means we
score against a different guiding batch every time, so we never see whether
GREATS-selected training actually drives the loss down on a fixed hard batch.
Here, once a final-guiding batch is selected, it's kept fixed across steps
(its per-step guide loss still recomputed fresh under the evolving model) and
only replaced once that guide loss has stopped moving — i.e. this batch has
been "learned" — at which point the next hardest batch is drawn.

Convergence is inherently fuzzy here, so it's defined pragmatically: track the
last --converge_window guide_loss_mean values recorded on the current batch's
active steps; consider it converged once (a) at least --converge_min_steps
have elapsed on this batch, (b) the window is full, and (c) the window's
relative range, (max - min) / (|mean| + eps), drops below --converge_tol —
i.e. the guide loss has flattened out. --converge_max_steps is a safety valve
that forces a resample regardless, in case the loss never flattens.

JSON schema is the same as train_greats_lossselect_savematrix.py's
s_matrix.json, with one extra per-record field:
  "batch_id": int   // increments each time a new final-guiding batch is drawn
"""

import sys
import os
import json
import argparse
import collections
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
from data_provider import (
    multi_data_provider, univariate_data_provider,
    downsample_dataset, shuffle_dataset,
)
from torch.utils.data import ConcatDataset, Subset
from train_greats import _channel_subset, _GuidingPool
from train_greats_lossselect import _per_sample_loss, _select_top_loss
from train_greats_savematrix import select_and_return_s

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
# Convergence tracking
# ---------------------------------------------------------------------------

class _ConvergenceTracker:
    """Tracks guide_loss_mean over steps on the current final-guiding batch and
    decides when it has "converged" (flattened out), or been used too long.
    """

    def __init__(self, window: int, tol: float, min_steps: int, max_steps: int):
        self.window    = window
        self.tol       = tol
        self.min_steps = min_steps
        self.max_steps = max_steps
        self.history   = collections.deque(maxlen=window)
        self.steps_on_batch = 0

    def reset(self):
        self.history.clear()
        self.steps_on_batch = 0

    def update(self, guide_loss_mean: float):
        self.steps_on_batch += 1
        self.history.append(guide_loss_mean)

    def should_resample(self) -> tuple:
        """Returns (should_resample, reason)."""
        if self.max_steps > 0 and self.steps_on_batch >= self.max_steps:
            return True, 'max_steps'
        if self.steps_on_batch < self.min_steps or len(self.history) < self.window:
            return False, None
        vals  = list(self.history)
        rng   = max(vals) - min(vals)
        denom = abs(sum(vals) / len(vals)) + 1e-8
        if (rng / denom) < self.tol:
            return True, 'converged'
        return False, None


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(description='CATS — GREATS + loss-based guiding subselection '
                                             '(reused until converged) + S-matrix logging')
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
    p.add_argument('--channels',         type=int,   nargs='+', default=None)
    p.add_argument('--downsample',       type=float, default=None)
    p.add_argument('--downsample_seed',  type=int,   default=42)
    p.add_argument('--random',           action='store_true')
    p.add_argument('--select_ratio',     type=float, default=None,
                   help='Fraction of each batch to keep via random selection during warmup, (0, 1]')
    p.add_argument('--guiding_size',       type=int,   default=32,
                   help='Size of the candidate guiding pool sampled each time a new batch is drawn')
    p.add_argument('--final_guiding_size', type=int,   default=None,
                   help='Number of top-loss candidates (out of guiding_size) kept as the real '
                        'guiding batch passed to GREATS scoring. Default: same as guiding_size '
                        '(no filtering). Must be <= guiding_size.')
    p.add_argument('--selection_ratio',   type=float, default=0.5)
    p.add_argument('--greats_start_step', type=int,   default=0)
    p.add_argument('--greats_pause',      type=int,   default=0,
                   help='Steps to skip between GREATS applications, after greats_start_step. '
                        '0 = every step, 1 = every other step, 2 = every third step, etc.')
    p.add_argument('--guiding_fixed',     action='store_true',
                   help='Fix the candidate pool at startup (every resample draws from the same '
                        'fixed pool). The top-loss subset picked from it can still change across '
                        'resamples as the model evolves. Default: cycle through the guiding dataset '
                        'each time a new batch is drawn.')
    p.add_argument('--guiding_from_end',  action='store_true')
    p.add_argument('--guiding_random',    action='store_true',
                   help='Draw a fresh random guiding_size batch each time a new batch is drawn, '
                        'instead of cycling sequentially. Ignored if --guiding_fixed is set.')
    # Convergence gating
    p.add_argument('--converge_window',    type=int,   default=5,
                   help='Number of most recent guide_loss_mean readings (on the current batch) '
                        'used to judge convergence')
    p.add_argument('--converge_tol',       type=float, default=0.02,
                   help='Relative range threshold, (max-min)/(|mean|+eps), below which the guide '
                        'loss on the current batch is considered flattened out (converged)')
    p.add_argument('--converge_min_steps', type=int,   default=None,
                   help='Minimum steps to keep a batch before convergence can trigger a resample. '
                        'Default: same as converge_window.')
    p.add_argument('--converge_max_steps', type=int,   default=50,
                   help='Force a resample after this many steps on one batch regardless of '
                        'convergence (safety valve). 0 = unlimited.')
    p.add_argument('--ckpt',             type=str,   default='best_e1')
    p.add_argument('--train_epochs',     type=int,   default=10)
    p.add_argument('--learning_rate',    type=float, default=1e-4)
    p.add_argument('--patience',         type=int,   default=3)
    p.add_argument('--checkpoints',      type=str,   default=os.path.join(MODEL_DIR, 'checkpoints'))
    p.add_argument('--d_model',          type=int,   default=256)
    p.add_argument('--d_ff',             type=int,   default=256)
    p.add_argument('--n_heads',          type=int,   default=16)
    p.add_argument('--d_layers',         type=int,   default=3)
    p.add_argument('--patch_len',        type=int,   default=24)
    p.add_argument('--stride',           type=int,   default=24)
    p.add_argument('--dropout',          type=float, default=0.2)
    p.add_argument('--QAM_start',        type=float, default=0.1)
    p.add_argument('--QAM_end',          type=float, default=0.2)
    p.add_argument('--query_independence', action='store_true')
    p.add_argument('--store_attn',       action='store_true')
    p.add_argument('--padding_patch',    type=str,   default='end')
    p.add_argument('--gpu',              type=int,   default=0)
    p.add_argument('--save_s_every',     type=int,   default=100,
                   help='Save S matrix + guide loss stats every this many global steps (default: 100)')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    final_guiding_size = args.final_guiding_size or args.guiding_size
    if final_guiding_size > args.guiding_size:
        raise ValueError('--final_guiding_size cannot exceed --guiding_size')
    converge_min_steps = args.converge_min_steps or args.converge_window

    print('Loading training data ...', flush=True)
    train_ds, train_loader = _data_provider(args, 'train')
    print(f'  train samples : {len(train_ds):,}  ({len(train_loader)} batches)', flush=True)

    print('Building model ...', flush=True)
    model = build_model(args, train_ds.enc_in).to(device)
    print(f'  enc_in={train_ds.enc_in}  device={device}', flush=True)
    print(f'  guiding_size={args.guiding_size}  final_guiding_size={final_guiding_size}  '
          f'converge_window={args.converge_window}  converge_tol={args.converge_tol}  '
          f'converge_min_steps={converge_min_steps}  converge_max_steps={args.converge_max_steps}',
          flush=True)

    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = OneCycleLR(optimizer, max_lr=args.learning_rate,
                           steps_per_epoch=len(train_loader),
                           epochs=args.train_epochs)

    guiding_pool = _GuidingPool(args)
    tracker      = _ConvergenceTracker(args.converge_window, args.converge_tol,
                                        converge_min_steps, args.converge_max_steps)
    current_guide_batch = None
    batch_id             = 0

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    tee         = _Tee(os.path.join(args.checkpoints, 'log.txt'))
    log_every   = max(1, len(train_loader) // 100)
    global_step = 0
    records     = []
    steps_since_log  = 0
    active_since_log = 0

    def _draw_new_guide_batch():
        pool_batch = guiding_pool.sample()
        if final_guiding_size < pool_batch[0].shape[0]:
            pool_losses = _per_sample_loss(model, pool_batch, args.pred_len, device)
            return _select_top_loss(pool_batch, pool_losses, final_guiding_size)
        return pool_batch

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
                if greats_active:
                    if current_guide_batch is None:
                        current_guide_batch = _draw_new_guide_batch()
                        tracker.reset()
                        batch_id += 1

                    (sel_idx, train_batch, S_matrix,
                     row_scores, guide_losses, guide_grad_norms) = select_and_return_s(
                        model, train_batch, current_guide_batch,
                        pred_len        = args.pred_len,
                        device          = device,
                        selection_ratio = args.selection_ratio,
                    )

                    guide_loss_mean = float(guide_losses.mean())
                    tracker.update(guide_loss_mean)
                    resample, reason = tracker.should_resample()
                    if resample:
                        print(f'  [converge] step {global_step}  batch {batch_id}  '
                              f'used for {tracker.steps_on_batch} steps  '
                              f'final guide_loss_mean={guide_loss_mean:.4f}  reason={reason}',
                              flush=True)
                        current_guide_batch = None   # next active step draws a fresh batch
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
                    records.append({
                        'global_step':      global_step,
                        'epoch':            epoch,
                        'batch_id':         batch_id,
                        'B_tr':             int(S_matrix.shape[0]),
                        'B_gu':             int(S_matrix.shape[1]),
                        'S':                S_matrix.cpu().tolist(),
                        'row_scores':       row_scores.cpu().tolist(),
                        'selected':         sel_idx.cpu().tolist(),
                        'guide_losses':     guide_losses.tolist(),
                        'guide_grad_norms': guide_grad_norms.tolist(),
                        'guide_loss_mean':  float(guide_losses.mean()),
                    })
                    print(f'  [S-matrix] step {global_step}  batch {batch_id}  '
                          f'guide_loss_mean={float(guide_losses.mean()):.4f}', flush=True)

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

    return model


if __name__ == '__main__':
    train(build_args())
