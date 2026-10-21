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
    p = argparse.ArgumentParser(description='SEMixer forecasting — train')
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
    p.add_argument('--d_model',                type=int,   default=128)
    p.add_argument('--d_ff',                   type=int,   default=256)
    p.add_argument('--n_heads',                type=int,   default=16)
    p.add_argument('--maximum_patch_num',      type=int,   default=16)
    p.add_argument('--reduce_dim',             type=int,   default=64)
    p.add_argument('--eib_num',                type=int,   default=1)
    p.add_argument('--eib_num_1scale',         type=int,   default=1)
    p.add_argument('--sample_num',             type=int,   default=5)
    p.add_argument('--connection_probability', type=float, default=0.85)
    p.add_argument('--dropout',                type=float, default=0.2)
    p.add_argument('--fc_dropout',             type=float, default=0.2)
    p.add_argument('--head_dropout',           type=float, default=0.0)
    p.add_argument('--affine',                 type=int,   default=0)
    p.add_argument('--subtract_last',          type=int,   default=0)
    p.add_argument('--padding_patch',          type=str,   default='end')
    # GPU
    p.add_argument('--gpu', type=int, default=0)
    return p.parse_args()


def build_model(args, enc_in: int) -> nn.Module:
    stride    = max(1, args.seq_len // args.maximum_patch_num)
    patch_len = stride

    cfg = argparse.Namespace(
        c_in            = enc_in,
        enc_in          = enc_in,
        seq_len         = args.seq_len,
        pred_len        = args.pred_len,
        d_model         = args.d_model,
        d_ff            = args.d_ff,
        n_heads         = args.n_heads,
        patch_len       = patch_len,
        stride          = stride,
        reduce_dim      = args.reduce_dim,
        multi_scale     = True,
        eib_num         = args.eib_num,
        eib_num_1scale  = args.eib_num_1scale,
        scale_factors   = [1, 2, 4, 8],
        sample_num      = args.sample_num,
        Random_Attention_Mechanism = True,
        self_attn       = False,
        prob_attn       = False,
        logsparse       = False,
        peformer_attn   = False,
        reformer_attn   = False,
        autocorrelation = False,
        fed_fourier_attn = False,
        Self_Attention_Mechanism = False,
        connection_probability = args.connection_probability,
        var_individual  = False,
        var_decomp      = False,
        individual      = False,
        dropout         = args.dropout,
        fc_dropout      = args.fc_dropout,
        head_dropout    = args.head_dropout,
        affine          = args.affine,
        subtract_last   = args.subtract_last,
        padding_patch   = args.padding_patch,
        test            = False,
    )
    return Model(cfg)


def training_step(model: nn.Module, batch, device, args) -> torch.Tensor:
    """Single training step — customize this to change loss or forward logic."""
    batch_x, batch_y, _bxm, _bym = batch
    batch_x = batch_x.float().to(device)
    batch_y = batch_y.float().to(device)

    model.configs.test = False
    outputs = model(batch_x)
    outputs = outputs[:, -args.pred_len:, :]
    targets = batch_y[:, -args.pred_len:, :]
    return nn.functional.mse_loss(outputs, targets)


@torch.no_grad()
def _val_loss(model: nn.Module, loader, device, args) -> float:
    model.eval()
    model.configs.test = True
    losses = []
    log_every = max(1, len(loader) // 10)
    print(f'  Validating ({len(loader)} batches) ...', flush=True)
    for step, batch in enumerate(loader, 1):
        batch_x, batch_y, _bxm, _bym = batch
        batch_x = batch_x.float().to(device)
        batch_y = batch_y.float().to(device)
        outputs = model(batch_x)[:, -args.pred_len:, :]
        targets = batch_y[:, -args.pred_len:, :]
        losses.append(nn.functional.mse_loss(outputs, targets).item())
        if step % log_every == 0 or step == len(loader):
            print(f'    val step {step}/{len(loader)}', flush=True)
    model.configs.test = False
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
