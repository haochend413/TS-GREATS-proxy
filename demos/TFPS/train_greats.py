import sys
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)
sys.path.insert(0, MODEL_DIR)

from model import Model
from data_provider import multi_data_provider, univariate_data_provider, downsample_dataset, shuffle_dataset
from train import build_model, training_step, _Tee
from utils.greats import select_by_ghost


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
    def __init__(self, args):
        _, self.loader = _data_provider(args, 'train', data_attr='greats_data')
        self._iter = iter(self.loader)
        self._fixed = None
        if getattr(args, 'guiding_fixed', False):
            self._fixed = next(self._iter)

    def sample(self):
        if self._fixed is not None:
            return self._fixed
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
    p = argparse.ArgumentParser(description='TFPS forecasting — train with GREATS')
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
                   help='Dataset(s) for the guiding pool')
    p.add_argument('--greats_start_step', type=int,   default=0,
                   help='Global step at which GREATS selection activates')
    p.add_argument('--guiding_fixed',     action='store_true',
                   help='Fix the guiding batch (sample once, reuse every step)')
    p.add_argument('--selection_ratio',   type=float, default=0.5,
                   help='Fraction of train batch to keep after GREATS scoring')
    # GPU
    p.add_argument('--gpu', type=int, default=0)
    return p.parse_args()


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
    guiding_pool = _GuidingPool(args)

    os.makedirs(args.checkpoints, exist_ok=True)
    tee = _Tee(os.path.join(args.checkpoints, 'log.txt'))

    global_step = 0
    log_every = max(1, len(train_loader) // 100)

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []
            for step, train_batch in enumerate(train_loader, 1):
                if global_step >= args.greats_start_step:
                    guide_batch = guiding_pool.sample()
                    _, train_batch = select_by_ghost(
                        model, train_batch, guide_batch,
                        pred_len=args.pred_len, device=device,
                        selection_ratio=args.selection_ratio,
                        model_forward=_model_forward(args, device),
                    )
                optimizer.zero_grad()
                loss = training_step(model, train_batch, device, args)
                loss.backward()
                optimizer.step()
                scheduler.step()
                epoch_losses.append(loss.item())
                global_step += 1
                if step % log_every == 0 or step == len(train_loader):
                    status = 'on' if global_step > args.greats_start_step else 'warmup'
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}  [GREATS {status}]', flush=True)

            ckpt_path = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)
            status = 'on' if global_step > args.greats_start_step else 'warmup'
            print(f'Epoch {epoch}/{args.train_epochs}  train={np.mean(epoch_losses):.4f}'
                  f'  [GREATS {status}]  -> {ckpt_path}', flush=True)

        print('Done.', flush=True)
    finally:
        tee.close()
    return model


if __name__ == '__main__':
    train(build_args())
