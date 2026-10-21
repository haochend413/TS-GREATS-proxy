#!/usr/bin/env python3
"""CATS training with per-decoder-layer gradient norm tracking.

After every training step, reads .grad from each decoder layer's parameters
and records the L2 norm. At the end of training, saves the data to a JSON
file and plots one graph per layer showing how gradient norms evolve.

Usage:
    python train_gradnorm.py \
        --data ETTh1 --dataset_path ../local_data \
        --univariate --features M \
        --seq_len 96 --label_len 48 --pred_len 96 \
        --batch_size 32 --train_epochs 3 \
        --checkpoints ./checkpoints_gradnorm \
        --grad_log_every 10 \
        --out gradnorm.png
"""

import sys
import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from model import Model
from data_provider import multi_data_provider, univariate_data_provider, downsample_dataset, shuffle_dataset


class _Tee:
    def __init__(self, log_path: str):
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self._file   = open(log_path, 'w', buffering=1)
        self._stdout = sys.__stdout__
        sys.stdout   = self

    def write(self, data):
        self._stdout.write(data)
        self._file.write(data)

    def flush(self):
        self._stdout.flush()
        self._file.flush()

    def close(self):
        sys.stdout = self._stdout
        self._file.close()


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

    return ds, loader


def build_model(args, enc_in: int) -> nn.Module:
    cfg = argparse.Namespace(
        dec_in             = enc_in,
        seq_len            = args.seq_len,
        pred_len           = args.pred_len,
        d_layers           = args.d_layers,
        n_heads            = args.n_heads,
        d_model            = args.d_model,
        d_ff               = args.d_ff,
        dropout            = args.dropout,
        query_independence = args.query_independence,
        patch_len          = args.patch_len,
        stride             = args.stride,
        padding_patch      = args.padding_patch,
        store_attn         = args.store_attn,
        QAM_start          = args.QAM_start,
        QAM_end            = args.QAM_end,
    )
    return Model(cfg)


def build_args():
    p = argparse.ArgumentParser(description='CATS — gradient norm tracking')
    # Data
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
    p.add_argument('--downsample',       type=float, default=None)
    p.add_argument('--downsample_seed',  type=int,   default=42)
    p.add_argument('--random',           action='store_true')
    p.add_argument('--select_ratio',     type=float, default=None)
    p.add_argument('--ckpt',             type=str,   default='best_e1')
    # Training
    p.add_argument('--train_epochs',     type=int,   default=10)
    p.add_argument('--learning_rate',    type=float, default=1e-4)
    p.add_argument('--patience',         type=int,   default=3)
    p.add_argument('--checkpoints',      type=str,   default=os.path.join(MODEL_DIR, 'checkpoints'))
    # Model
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
    # GPU
    p.add_argument('--gpu',              type=int,   default=0)
    # Gradient norm tracking
    p.add_argument('--grad_log_every',   type=int,   default=1,
                   help='Record gradient norms every this many steps (default: every step)')
    p.add_argument('--out',              type=str,   default=None,
                   help='Output path for the gradient norm plot (default: <checkpoints>/gradnorm.png)')
    return p.parse_args()


# ── Gradient norm collection ──────────────────────────────────────────────────

def _decoder_layer_grad_norm(model: nn.Module, layer_idx: int) -> float:
    """L2 norm of all gradients in decoder layer `layer_idx`."""
    layer = model.model.backbone.decoder.layers[layer_idx]
    grads = [p.grad.detach().flatten()
             for p in layer.parameters()
             if p.grad is not None]
    if not grads:
        return 0.0
    return torch.cat(grads).norm().item()


# ── Plot ──────────────────────────────────────────────────────────────────────

def _plot(steps: list, layer_norms: dict, out_path: str):
    n_layers = len(layer_norms)
    colors   = ['steelblue', 'crimson', 'forestgreen', 'darkorange', 'purple']

    fig, axes = plt.subplots(n_layers, 1,
                             figsize=(11, 3.2 * n_layers),
                             sharex=True)
    if n_layers == 1:
        axes = [axes]

    for li, ax in enumerate(axes):
        ax.plot(steps, layer_norms[li],
                color=colors[li % len(colors)], lw=1.5)
        ax.set_ylabel('Gradient L2 norm', fontsize=9)
        ax.set_title(f'Decoder Layer {li + 1}', fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel('Global training step', fontsize=9)
    fig.suptitle('Per-decoder-layer gradient norm during training',
                 fontsize=11, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'Plot saved → {out_path}', flush=True)


# ── Training loop ─────────────────────────────────────────────────────────────

def train(args):
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    print('Loading training data ...', flush=True)
    train_ds, train_loader = _data_provider(args, 'train')
    print(f'  train samples : {len(train_ds):,}  ({len(train_loader)} batches)', flush=True)

    print('Building model ...', flush=True)
    model = build_model(args, train_ds.enc_in).to(device)
    n_layers = args.d_layers
    print(f'  enc_in={train_ds.enc_in}  d_layers={n_layers}  device={device}', flush=True)

    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = OneCycleLR(optimizer, max_lr=args.learning_rate,
                           steps_per_epoch=len(train_loader),
                           epochs=args.train_epochs)

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    tee         = _Tee(os.path.join(args.checkpoints, 'log.txt'))
    log_every   = max(1, len(train_loader) // 100)
    global_step = 0

    # Per-layer gradient norm history: {layer_idx: [norm, ...]}
    recorded_steps = []
    layer_norms    = {li: [] for li in range(n_layers)}

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, batch in enumerate(train_loader, 1):
                batch_x, batch_y, _bxm, _bym = batch
                batch_x = batch_x.float().to(device)
                batch_y = batch_y.float().to(device)

                optimizer.zero_grad()
                outputs = model(batch_x)[:, -args.pred_len:, :]
                targets = batch_y[:, -args.pred_len:, :]
                loss    = nn.functional.mse_loss(outputs, targets)
                loss.backward()

                # Record gradient norms before the optimiser clears them
                global_step += 1
                if global_step % args.grad_log_every == 0:
                    recorded_steps.append(global_step)
                    for li in range(n_layers):
                        layer_norms[li].append(_decoder_layer_grad_norm(model, li))

                optimizer.step()
                scheduler.step()
                epoch_losses.append(loss.item())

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

    # Save raw data
    data_path = os.path.join(args.checkpoints, 'gradnorm.json')
    with open(data_path, 'w') as f:
        json.dump({'steps': recorded_steps, 'layer_norms': layer_norms}, f)
    print(f'Gradient norm data saved → {data_path}', flush=True)

    # Plot
    out_path = args.out or os.path.join(args.checkpoints, 'gradnorm.png')
    _plot(recorded_steps, layer_norms, out_path)

    return model


if __name__ == '__main__':
    train(build_args())
