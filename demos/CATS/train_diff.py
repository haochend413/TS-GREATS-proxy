#!/usr/bin/env python3
"""Plain training run that additionally saves the weight-space training diff.

Identical to train.py, except at the end of training it writes three extra
checkpoints to <checkpoints>/:

  original_model.pth  — state_dict() right after model construction (pre-training)
  trained_model.pth    — state_dict() after the final epoch (same weights as the
                          last best_e{N}.pth)
  diff_model.pth       — element-wise (trained - original) for every floating-point
                          tensor in the state dict; non-floating tensors are copied
                          from trained_model.pth unchanged.

diff_model.pth is the single alignment signal consumed by
train_greats_diffguide.py in place of a guiding batch.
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


def _channel_subset(ds, channels: list):
    """Return a Subset keeping only the specified channel indices.

    Works for both UnivariateTSFMDataset (single dataset) and ConcatDataset
    (multiple datasets). Each sub-dataset must have .C (original channel count)
    and .N (window count) attributes, which UnivariateTSFMDataset exposes.
    """
    # Channel selection now happens inside UnivariateTSFMDataset (see
    # data_provider/dataset.py), so it travels with the dataset and reaches
    # val.py too. This call is kept only so older scripts keep importing; when
    # the provider already filtered, filtering again would be wrong.
    if getattr(ds, "channels_applied", False):
        return ds
    if isinstance(ds, ConcatDataset):
        filtered = [_channel_subset(sub, channels) for sub in ds.datasets]
        result = ConcatDataset(filtered)
        result.enc_in = 1
        return result
    C, N = ds.C, ds.N
    valid = sorted(c for c in channels if 0 <= c < C)
    if not valid:
        raise ValueError(f'--channels {channels}: none are valid for a dataset with C={C} channels')
    indices = [w * C + c for w in range(N) for c in valid]
    result = Subset(ds, indices)
    result.enc_in = 1
    return result


class _Tee:
    """Mirror stdout to both terminal and a log file."""
    def __init__(self, log_path: str):
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self._file = open(log_path, 'w', buffering=1)
        self._stdout = sys.__stdout__
        sys.stdout = self

    def write(self, data):
        self._stdout.write(data)
        self._file.write(data)

    def flush(self):
        self._stdout.flush()
        self._file.flush()

    def close(self):
        sys.stdout = self._stdout
        self._file.close()


def _data_provider(args, flag, data_attr='data'):
    if getattr(args, 'univariate', False):
        ds, loader = univariate_data_provider(args, flag, data_attr)
    else:
        ds, loader = multi_data_provider(args, flag, data_attr)

    if flag == 'train' and getattr(args, 'random', False):
        seed = getattr(args, 'downsample_seed', 42)
        ds = shuffle_dataset(ds, seed)
        loader = torch.utils.data.DataLoader(
            ds,
            batch_size  = args.batch_size,
            shuffle     = True,
            num_workers = getattr(args, 'num_workers', 0),
            drop_last   = True,
        )

    ratio = getattr(args, 'downsample', None)
    if flag == 'train' and ratio is not None and ratio < 1.0:
        seed = getattr(args, 'downsample_seed', 42)
        ds = downsample_dataset(ds, ratio, seed)
        loader = torch.utils.data.DataLoader(
            ds,
            batch_size  = args.batch_size,
            shuffle     = True,
            num_workers = getattr(args, 'num_workers', 0),
            drop_last   = True,
        )

    channels = getattr(args, 'channels', None)
    if channels is not None and getattr(args, 'univariate', False):
        ds = _channel_subset(ds, channels)
        loader = torch.utils.data.DataLoader(
            ds,
            batch_size  = args.batch_size,
            shuffle     = (flag == 'train'),
            num_workers = getattr(args, 'num_workers', 0),
            drop_last   = (flag == 'train'),
        )

    return ds, loader


def build_args():
    p = argparse.ArgumentParser(description='CATS forecasting — train + save original/trained/diff weights')
    # Data
    p.add_argument('--data',        type=str,   nargs='+', default=['ETTh1'],
                   help='One or more dataset names (ETTh1 ETTh2 ETTm1 ETTm2 electricity weather …)')
    p.add_argument('--features',    type=str,   default='M',   help='M / S / MS')
    p.add_argument('--target',      type=str,   default='OT')
    p.add_argument('--seq_len',     type=int,   default=96)
    p.add_argument('--label_len',   type=int,   default=48)
    p.add_argument('--pred_len',    type=int,   default=96)
    p.add_argument('--batch_size',  type=int,   default=32)
    p.add_argument('--num_workers', type=int,   default=0)
    p.add_argument('--cache_dir',    type=str,   default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--dataset_path', type=str,   default=None,
                   help='Directory containing CSV files. If set, load from here instead of downloading from thuml.')
    p.add_argument('--univariate',     action='store_true',
                   help='Expand each channel into an independent sample (enc_in=1). '
                        'Enables mixing datasets with different channel counts.')
    p.add_argument('--channels',      type=int, nargs='+', default=None,
                   help='Channel indices to keep (0-based). Default: all channels. '
                        'Example: --channels 0 3 6')
    p.add_argument('--downsample',     type=float, default=None,
                   help='Fraction of training samples to keep, e.g. 0.1 keeps 10%%. '
                        'Applied after univariate expansion. Val/test are unaffected.')
    p.add_argument('--random',          action='store_true',
                   help='Globally shuffle the combined training dataset so samples from '
                        'all sources are interleaved, then use shuffle=True in the DataLoader.')
    p.add_argument('--downsample_seed', type=int,  default=42,
                   help='Random seed for downsampling (default: 42)')
    p.add_argument('--select_ratio',   type=float, default=None,
                   help='Fraction of each batch to keep via random selection, e.g. 0.5. '
                        'Uses ceil so at least 1 sample is always kept. (0, 1]')
    p.add_argument('--ckpt',           type=str,   default='best_e1',
                   help='Checkpoint name without .pth extension (default: best_e1)')
    # Training
    p.add_argument('--train_epochs',   type=int,   default=10)
    p.add_argument('--learning_rate',  type=float, default=1e-4)
    p.add_argument('--patience',       type=int,   default=3)
    p.add_argument('--checkpoints',    type=str,   default=os.path.join(MODEL_DIR, 'checkpoints'))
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
    # GPU
    p.add_argument('--gpu', type=int, default=0)
    return p.parse_args()


def build_model(args, enc_in: int) -> nn.Module:
    cfg = argparse.Namespace(
        dec_in           = enc_in,
        seq_len          = args.seq_len,
        pred_len         = args.pred_len,
        d_layers         = args.d_layers,
        n_heads          = args.n_heads,
        d_model          = args.d_model,
        d_ff             = args.d_ff,
        dropout          = args.dropout,
        query_independence = args.query_independence,
        patch_len        = args.patch_len,
        stride           = args.stride,
        padding_patch    = args.padding_patch,
        store_attn       = args.store_attn,
        QAM_start        = args.QAM_start,
        QAM_end          = args.QAM_end,
    )
    return Model(cfg)


def _random_select(batch, ratio: float):
    """Randomly keep ceil(ratio * B) samples from a batch tuple."""
    import math
    batch_x, batch_y, bxm, bym = batch
    B = batch_x.size(0)
    k = min(B, math.ceil(ratio * B))
    idx = torch.randperm(B)[:k]
    return batch_x[idx], batch_y[idx], bxm[idx], bym[idx]


def training_step(model: nn.Module, batch, device, args) -> torch.Tensor:
    """Single training step — customize this to change loss or forward logic."""
    batch_x, batch_y, _bxm, _bym = batch
    batch_x = batch_x.float().to(device)
    batch_y = batch_y.float().to(device)

    outputs = model(batch_x)                        # [B, pred_len, C]
    outputs = outputs[:, -args.pred_len:, :]
    targets = batch_y[:, -args.pred_len:, :]
    return nn.functional.mse_loss(outputs, targets)


@torch.no_grad()
def _val_loss(model: nn.Module, loader, device, args) -> float:
    model.eval()
    losses = []
    log_every = max(1, len(loader) // 10)
    print(f'  Validating ({len(loader)} batches) ...', flush=True)
    for step, (batch_x, batch_y, _bxm, _bym) in enumerate(loader, 1):
        batch_x = batch_x.float().to(device)
        batch_y = batch_y.float().to(device)
        outputs = model(batch_x)[:, -args.pred_len:, :]
        targets = batch_y[:, -args.pred_len:, :]
        losses.append(nn.functional.mse_loss(outputs, targets).item())
        if step % log_every == 0 or step == len(loader):
            print(f'    val step {step}/{len(loader)}', flush=True)
    model.train()
    return float(np.mean(losses))


def _cpu_state_dict(model: nn.Module) -> dict:
    """Detached CPU clone of model.state_dict(), safe to keep around while training continues."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _diff_state_dict(original: dict, trained: dict) -> dict:
    """Element-wise (trained - original) for floating tensors; copy trained value otherwise."""
    diff = {}
    for k, trained_v in trained.items():
        orig_v = original.get(k)
        if orig_v is not None and trained_v.is_floating_point() and orig_v.shape == trained_v.shape:
            diff[k] = trained_v - orig_v
        else:
            diff[k] = trained_v.clone()
    return diff


def train(args):
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    print('Loading training data ...', flush=True)
    train_ds, train_loader = _data_provider(args, 'train')
    print(f'  train samples : {len(train_ds):,}  ({len(train_loader)} batches)'
          + (f'  [downsampled to {getattr(args,"downsample",None):.0%}]'
             if getattr(args, 'downsample', None) else ''), flush=True)
    print('Building model ...', flush=True)
    model = build_model(args, train_ds.enc_in).to(device)
    print(f'  enc_in={train_ds.enc_in}  device={device}', flush=True)

    original_state = _cpu_state_dict(model)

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

    log_every = max(1, len(train_loader) // 100)  # print ~100 times per epoch
    loss_records = []   # [{global_step, epoch, step, loss}]
    global_step  = 0

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []
            for step, batch in enumerate(train_loader, 1):
                ratio = getattr(args, 'select_ratio', None)
                if ratio is not None and ratio < 1.0:
                    batch = _random_select(batch, ratio)
                optimizer.zero_grad()
                loss = training_step(model, batch, device, args)
                loss.backward()
                optimizer.step()
                scheduler.step()
                loss_val = loss.item()
                epoch_losses.append(loss_val)
                global_step += 1
                loss_records.append({'global_step': global_step, 'epoch': epoch,
                                     'step': step, 'loss': loss_val})
                if step % log_every == 0 or step == len(train_loader):
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}', flush=True)

            ckpt_path = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)
            print(f'Epoch {epoch}/{args.train_epochs}  train={np.mean(epoch_losses):.4f}'
                  f'  -> {ckpt_path}', flush=True)

        print('Done.', flush=True)
    finally:
        tee.close()

    loss_path = os.path.join(args.checkpoints, 'loss_log.json')
    with open(loss_path, 'w') as f:
        json.dump({'config': vars(args), 'steps': loss_records}, f)
    print(f'Loss log saved → {loss_path}', flush=True)

    trained_state = _cpu_state_dict(model)
    diff_state    = _diff_state_dict(original_state, trained_state)

    original_path = os.path.join(args.checkpoints, 'original_model.pth')
    trained_path  = os.path.join(args.checkpoints, 'trained_model.pth')
    diff_path     = os.path.join(args.checkpoints, 'diff_model.pth')
    torch.save(original_state, original_path)
    torch.save(trained_state, trained_path)
    torch.save(diff_state, diff_path)
    print(f'Original weights saved → {original_path}', flush=True)
    print(f'Trained weights saved  → {trained_path}', flush=True)
    print(f'Weight diff saved      → {diff_path}', flush=True)

    return model


if __name__ == '__main__':
    train(build_args())
