#!/usr/bin/env python3
"""Loss-norm batch selection training.

For each training batch:
  1. Run a no-grad forward pass on the full batch.
  2. Compute per-sample residual L2 norm: ||pred - target||_2.
  3. Keep the top selection_ratio fraction (highest loss = hardest samples).
  4. Train on the selected subset with the normal backward pass.

No validation data, no guiding pool, no gradient inner products.
"""

import sys
import os
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from data_provider import multi_data_provider, univariate_data_provider, downsample_dataset, shuffle_dataset
from torch.utils.data import ConcatDataset, Subset

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model   = _cats_train.build_model
training_step = _cats_train.training_step
_Tee          = _cats_train._Tee
_channel_subset = _cats_train._channel_subset


# ---------------------------------------------------------------------------
# Data provider
# ---------------------------------------------------------------------------

def _data_provider(args, flag):
    if getattr(args, 'univariate', False):
        ds, loader = univariate_data_provider(args, flag)
    else:
        ds, loader = multi_data_provider(args, flag)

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
# Loss-norm selection
# ---------------------------------------------------------------------------

@torch.no_grad()
def select_by_loss(model, batch, pred_len, device, selection_ratio):
    """Score each sample in the batch by its current residual L2 norm.
    Keep the top selection_ratio fraction (hardest samples).

    Returns (sel_idx, selected_batch) — both on CPU.
    """
    bx, by, bxm, bym = batch
    B = bx.shape[0]

    bx_dev = bx.float().to(device)
    by_dev = by.float().to(device)

    was_train = model.training
    model.eval()
    pred = model(bx_dev)[:, -pred_len:, :]
    tgt  = by_dev[:, -pred_len:, :]
    per_sample_norm = (pred - tgt).reshape(B, -1).norm(dim=1)   # [B]
    if was_train:
        model.train()

    k = max(1, min(int(round(selection_ratio * B)), B))
    sel_idx = torch.topk(per_sample_norm, k=k, largest=True).indices.cpu()

    def _sel(t):
        return t[sel_idx] if isinstance(t, torch.Tensor) else t

    return sel_idx, (_sel(bx), _sel(by), _sel(bxm), _sel(bym))


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(description='CATS — loss-norm batch selection')
    p.add_argument('--data',             type=str, nargs='+', default=['ETTh1'])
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
    p.add_argument('--selection_ratio',  type=float, default=0.5,
                   help='Fraction of each batch to keep by loss norm (default: 0.5)')
    p.add_argument('--start_step',       type=int,   default=0,
                   help='Warmup steps before selection activates (default: 0)')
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

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    tee       = _Tee(os.path.join(args.checkpoints, 'log.txt'))
    log_every = max(1, len(train_loader) // 100)
    global_step = 0

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, batch in enumerate(train_loader, 1):
                active = (global_step >= args.start_step)
                if active:
                    _, batch = select_by_loss(
                        model, batch,
                        pred_len        = args.pred_len,
                        device          = device,
                        selection_ratio = args.selection_ratio,
                    )

                optimizer.zero_grad()
                loss = training_step(model, batch, device, args)
                loss.backward()
                optimizer.step()
                scheduler.step()
                epoch_losses.append(loss.item())
                global_step += 1

                if step % log_every == 0 or step == len(train_loader):
                    status = 'on' if active else 'warmup'
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}  [loss-select {status}]',
                          flush=True)

            ckpt_path = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)
            print(f'Epoch {epoch}/{args.train_epochs}  train={np.mean(epoch_losses):.4f}'
                  f'  -> {ckpt_path}', flush=True)

        print('Done.', flush=True)
    finally:
        tee.close()

    return model


if __name__ == '__main__':
    train(build_args())
