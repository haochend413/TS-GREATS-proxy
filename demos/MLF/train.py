import sys
import os
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)
sys.path.insert(0, MODEL_DIR)

from model import Model
from data_provider import multi_data_provider, univariate_data_provider, downsample_dataset, shuffle_dataset


class _Tee:
    def __init__(self, log_path: str):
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


def _random_select(batch, ratio: float):
    batch_x, batch_y, bxm, bym = batch
    B = batch_x.size(0)
    k = min(B, math.ceil(ratio * B))
    idx = torch.randperm(B)[:k]
    return batch_x[idx], batch_y[idx], bxm[idx], bym[idx]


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


def build_args():
    p = argparse.ArgumentParser(description='MLF forecasting — train')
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
    p.add_argument('--select_ratio',    type=float, default=None)
    p.add_argument('--ckpt',            type=str,   default='best_e1',
                   help='Checkpoint name without .pth extension (default: best_e1)')
    # Training
    p.add_argument('--train_epochs',  type=int,   default=10)
    p.add_argument('--learning_rate', type=float, default=1e-4)
    p.add_argument('--patience',      type=int,   default=3)
    p.add_argument('--checkpoints',   type=str,   default=os.path.join(MODEL_DIR, 'checkpoints'))
    # Model
    p.add_argument('--d_model',             type=int,   default=128)
    p.add_argument('--d_ff',                type=int,   default=256)
    p.add_argument('--n_heads',             type=int,   default=16)
    p.add_argument('--e_layers',            type=int,   default=3)
    p.add_argument('--d_layers',            type=int,   default=1)
    p.add_argument('--dropout',             type=float, default=0.2)
    p.add_argument('--fc_dropout',          type=float, default=0.2)
    p.add_argument('--head_dropout',        type=float, default=0.0)
    p.add_argument('--fixed_patch_num',     type=int,   default=6)
    p.add_argument('--MAP_alpha',           type=int,   default=2)
    p.add_argument('--embed_dim',           type=int,   default=3)
    p.add_argument('--threshold_patch_num', type=int,   default=7)
    # GPU
    p.add_argument('--gpu', type=int, default=0)
    return p.parse_args()


def build_model(args, enc_in: int) -> nn.Module:
    scal_all = [args.seq_len // 2, args.seq_len]
    patchLen_stride_all = []
    equal_patch_len     = []
    for period_s in scal_all:
        patchLen_stride_all.append(
            [int(period_s / args.fixed_patch_num) * args.MAP_alpha,
             int(period_s / args.fixed_patch_num)])
        equal_patch_len.append(
            int(period_s / args.fixed_patch_num) * args.MAP_alpha)

    cfg = argparse.Namespace(
        enc_in              = enc_in,
        context_window      = None,
        pred_len            = args.pred_len,
        e_layers            = args.e_layers,
        d_layers            = args.d_layers,
        n_heads             = args.n_heads,
        d_model             = args.d_model,
        d_ff                = args.d_ff,
        dropout             = args.dropout,
        fc_dropout          = args.fc_dropout,
        head_dropout        = args.head_dropout,
        fixed_patch_num     = args.fixed_patch_num,
        MAP_alpha           = args.MAP_alpha,
        MAP                 = True,
        embed_dim           = args.embed_dim,
        redundancy_scaling  = True,
        scal_all            = scal_all,
        patchLen_stride_all = patchLen_stride_all,
        equal_patch_len     = equal_patch_len,
        max_patch_len       = patchLen_stride_all[-1][0],
        patch_squeeze       = False,
        squeeze_factor      = [4 for _ in scal_all],
        threshold_patch_num = args.threshold_patch_num,
        D_norm              = False,
        revin_norm          = True,
        patch_pad           = True,
        activation_tag      = True,
        LWI                 = True,
    )
    return Model(cfg)


def _make_dec_inp(batch_y, pred_len, label_len, device):
    dec_inp = torch.zeros_like(batch_y[:, -pred_len:, :]).float()
    dec_inp = torch.cat([batch_y[:, :label_len, :], dec_inp], dim=1).to(device)
    return dec_inp


def training_step(model: nn.Module, batch, device, args) -> torch.Tensor:
    """Single training step — customize this to change loss or auxiliary weights."""
    batch_x, batch_y, batch_x_mark, batch_y_mark = batch
    batch_x      = batch_x.float().to(device)
    batch_y      = batch_y.float().to(device)
    batch_x_mark = batch_x_mark.float().to(device)
    batch_y_mark = batch_y_mark.float().to(device)
    dec_inp      = _make_dec_inp(batch_y, args.pred_len, args.label_len, device)

    outputs, scale_rec, scale_patch = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
    outputs = outputs[:, -args.pred_len:, :]
    targets = batch_y[:, -args.pred_len:, :]
    return nn.functional.mse_loss(outputs, targets)


@torch.no_grad()
def _val_loss(model: nn.Module, loader, device, args) -> float:
    model.eval()
    losses = []
    log_every = max(1, len(loader) // 10)
    print(f'  Validating ({len(loader)} batches) ...', flush=True)
    for step, batch in enumerate(loader, 1):
        batch_x, batch_y, batch_x_mark, batch_y_mark = batch
        batch_x      = batch_x.float().to(device)
        batch_y      = batch_y.float().to(device)
        batch_x_mark = batch_x_mark.float().to(device)
        batch_y_mark = batch_y_mark.float().to(device)
        dec_inp      = _make_dec_inp(batch_y, args.pred_len, args.label_len, device)
        outputs, _, _ = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        outputs = outputs[:, -args.pred_len:, :]
        targets = batch_y[:, -args.pred_len:, :]
        losses.append(nn.functional.mse_loss(outputs, targets).item())
        if step % log_every == 0 or step == len(loader):
            print(f'    val step {step}/{len(loader)}', flush=True)
    model.train()
    return float(np.mean(losses))


def train(args):
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    print('Loading training data ...', flush=True)
    train_ds, train_loader = _data_provider(args, 'train')
    print(f'  train samples : {len(train_ds):,}  ({len(train_loader)} batches)'
          + (f'  [downsampled to {args.downsample:.0%}]' if args.downsample else ''),
          flush=True)
    print('Building model ...', flush=True)
    model = build_model(args, train_ds.enc_in).to(device)
    print(f'  enc_in={train_ds.enc_in}  device={device}', flush=True)

    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = OneCycleLR(optimizer, max_lr=args.learning_rate,
                           steps_per_epoch=len(train_loader), epochs=args.train_epochs)

    os.makedirs(args.checkpoints, exist_ok=True)
    tee = _Tee(os.path.join(args.checkpoints, 'log.txt'))
    log_every = max(1, len(train_loader) // 100)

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
    return model


if __name__ == '__main__':
    train(build_args())
