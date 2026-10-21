#!/usr/bin/env python3
"""
Training script for all demo models: CATS, LSINet, MLF, PDF, SEMixer, TFPS, TimeXer.

Data is loaded from CSV files. If a CSV is not found, it is downloaded from HuggingFace
automatically.  You can also pre-download everything with:

    python -c "
    from datasets import load_dataset
    names = ['ETTh1','ETTh2','ETTm1','ETTm2','electricity','exchange_rate',
             'national_illness','traffic','weather']
    for name in names:
        ds = load_dataset('thuml/Time-Series-Library', name)
        ds['train'].to_pandas().to_csv(f'{name}.csv', index=False)
    "

Usage:
    python train.py --model CATS    --dataset ETTh1 --seq_len 512 --pred_len 96
    python train.py --model SEMixer --dataset weather --pred_len 336
    python train.py --model TimeXer --dataset electricity --pred_len 720
    python train.py --model LSINet  --dataset ETTm2 --seq_len 336 --pred_len 192
    python train.py --model TFPS   --dataset traffic --seq_len 512 --pred_len 96
    python train.py --model MLF    --dataset ETTh2  --pred_len 720
    python train.py --model PDF    --dataset exchange_rate --pred_len 96
"""

import sys, os, argparse, time as _time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

# ── make project-level imports work ──────────────────────────────────────────
DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DEMO_DIR)

from models import LSINet, SEMixer, MLF, TimeXer, CATS, PDF
from models.TFPS import PatchTST_MoE_cluster as TFPS
from run_demo import (
    make_base_args,
    config_lsinet, config_semixer, config_mlf,
    config_timexer, config_cats, config_pdf, config_tfps,
)

# ═══════════════════════════════════════════════════════════════════════════════
# Dataset utilities
# ═══════════════════════════════════════════════════════════════════════════════

# Number of variates (channels) per standard benchmark dataset
DATASET_CHANNELS = {
    'ETTh1': 7,  'ETTh2': 7,  'ETTm1': 7,  'ETTm2': 7,
    'electricity': 321, 'exchange_rate': 8,
    'national_illness': 7, 'traffic': 862, 'weather': 21,
}


def time_features(dates: pd.DatetimeIndex) -> np.ndarray:
    """Return float32 array [T, 4]: (month, day, weekday, hour) in [-0.5, 0.5]."""
    return np.stack([
        dates.month.values      / 12.0 - 0.5,
        dates.day.values        / 31.0 - 0.5,
        dates.dayofweek.values  /  6.0 - 0.5,
        dates.hour.values       / 23.0 - 0.5,
    ], axis=1).astype(np.float32)


def load_csv(name: str, data_dir: str = '.'):
    """Load dataset CSV, downloading from HuggingFace if needed.

    Returns
    -------
    values    : float32 ndarray [T, C]
    time_feats: float32 ndarray [T, 4]
    """
    csv_path = os.path.join(data_dir, f'{name}.csv')
    if not os.path.isfile(csv_path):
        print(f'[data] {name}.csv not found – downloading from HuggingFace …')
        from datasets import load_dataset
        ds = load_dataset('thuml/Time-Series-Library', name)
        df = ds['train'].to_pandas()
        df.to_csv(csv_path, index=False)
        print(f'[data] Saved to {csv_path}')
    else:
        df = pd.read_csv(csv_path)

    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    dates = pd.DatetimeIndex(df[date_col])

    values = df.drop(columns=[date_col]).values.astype(np.float32)
    return values, time_features(dates)


class TimeSeriesDataset(Dataset):
    """Sliding-window dataset for multivariate time series forecasting.

    Parameters
    ----------
    data      : float32 ndarray [T, C]  (already scaled)
    time_enc  : float32 ndarray [T, 4]
    seq_len   : encoder input length
    pred_len  : forecast horizon
    label_len : decoder context from the past (overlaps with seq_len tail)
    """

    def __init__(self, data: np.ndarray, time_enc: np.ndarray,
                 seq_len: int, pred_len: int, label_len: int = 0):
        self.data = data
        self.time_enc = time_enc
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.label_len = label_len

    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx):
        s_end   = idx + self.seq_len
        r_begin = s_end - self.label_len
        r_end   = r_begin + self.label_len + self.pred_len

        return (
            torch.from_numpy(self.data[idx:s_end]),          # batch_x
            torch.from_numpy(self.data[r_begin:r_end]),      # batch_y
            torch.from_numpy(self.time_enc[idx:s_end]),      # batch_x_mark
            torch.from_numpy(self.time_enc[r_begin:r_end]),  # batch_y_mark
        )


def build_datasets(name: str, seq_len: int, pred_len: int,
                   label_len: int, data_dir: str = '.'):
    """Load, normalise (fit on train), and split into train/val/test."""
    values, time_feats = load_csv(name, data_dir)
    T = len(values)
    n_train = int(T * 0.7)
    n_val   = int(T * 0.1)

    scaler = StandardScaler()
    train_vals = scaler.fit_transform(values[:n_train]).astype(np.float32)
    val_vals   = scaler.transform(values[n_train:n_train + n_val]).astype(np.float32)
    test_vals  = scaler.transform(values[n_train + n_val:]).astype(np.float32)

    make = lambda d, te: TimeSeriesDataset(d, te, seq_len, pred_len, label_len)

    return (
        make(train_vals, time_feats[:n_train]),
        make(val_vals,   time_feats[n_train:n_train + n_val]),
        make(test_vals,  time_feats[n_train + n_val:]),
        scaler,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Per-model forward wrappers
# ═══════════════════════════════════════════════════════════════════════════════

def model_forward(model, model_name: str,
                  batch_x, batch_x_mark, batch_y, batch_y_mark,
                  pred_len: int, label_len: int) -> torch.Tensor:
    """Run the forward pass for any supported model.

    Handles different call signatures and return-value structures so
    ``training_step`` and ``evaluate`` stay model-agnostic.

    Returns
    -------
    pred : Tensor [B, pred_len, C]
    """
    # Decoder input: historical context + zero-filled future
    dec_inp = torch.zeros_like(batch_y[:, -pred_len:, :])
    dec_inp = torch.cat([batch_y[:, :label_len, :], dec_inp], dim=1)

    if model_name == 'CATS':
        # forward(x) → [B, pred_len, C]
        out = model(batch_x)

    elif model_name == 'PDF':
        # forward(x) → [B, pred_len, C]
        out = model(batch_x)

    elif model_name == 'SEMixer':
        # forward(z) → [B, pred_len, C]
        out = model(batch_x)

    elif model_name == 'LSINet':
        # forward(z) → ([B, pred_len, C], loss_dict)
        out, _ = model(batch_x)

    elif model_name == 'MLF':
        # forward(x, x_mark_enc, x_dec, x_mark_dec)
        # → ([B, pred_len, C], scale_rec, scale_patch)
        out, _, _ = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

    elif model_name == 'TimeXer':
        # forward(x_enc, x_mark_enc, x_dec, x_mark_dec) → [B, pred_len, C]
        out = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

    elif model_name == 'TFPS':
        # forward(x) → (s_time, s_frequency, [B, pred_len, C])
        _, _, out = model(batch_x)

    else:
        raise ValueError(f'Unknown model: {model_name}')

    return out[:, -pred_len:, :]


# ═══════════════════════════════════════════════════════════════════════════════
# training_step  ←  customise this function
# ═══════════════════════════════════════════════════════════════════════════════

def training_step(model: nn.Module, batch: tuple,
                  configs: argparse.Namespace) -> torch.Tensor:
    """Compute the training loss for one mini-batch.

    This is the main function to override when you want a different loss,
    auxiliary regularisation, or curriculum strategy.

    Parameters
    ----------
    model   : PyTorch model (already on the correct device, in train mode)
    batch   : tuple of (batch_x, batch_y, batch_x_mark, batch_y_mark)
                - batch_x       [B, seq_len, C]   encoder input
                - batch_y       [B, label_len+pred_len, C]  decoder target
                - batch_x_mark  [B, seq_len, 4]   encoder time features
                - batch_y_mark  [B, label_len+pred_len, 4]  decoder time features
    configs : Namespace with at least:
                - configs.model     (str) model name
                - configs.pred_len  (int)
                - configs.label_len (int)

    Returns
    -------
    loss : scalar Tensor  (call .backward() on this)

    Example – swap MSE for MAE:
        def training_step(model, batch, configs):
            batch_x, batch_y, batch_x_mark, batch_y_mark = batch
            device = next(model.parameters()).device
            ...move tensors to device...
            pred = model_forward(...)
            target = batch_y[:, -configs.pred_len:, :].to(device)
            return nn.L1Loss()(pred, target)
    """
    batch_x, batch_y, batch_x_mark, batch_y_mark = batch
    device = next(model.parameters()).device

    batch_x      = batch_x.to(device)
    batch_y      = batch_y.to(device)
    batch_x_mark = batch_x_mark.to(device)
    batch_y_mark = batch_y_mark.to(device)

    pred = model_forward(
        model, configs.model,
        batch_x, batch_x_mark, batch_y, batch_y_mark,
        configs.pred_len, configs.label_len,
    )

    target = batch_y[:, -configs.pred_len:, :].to(device)
    return nn.MSELoss()(pred, target)


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation (MSE + MAE, no gradient)
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader,
             configs: argparse.Namespace) -> dict:
    """Compute MSE and MAE over a full split."""
    model.eval()
    configs.test = True   # SEMixer uses configs.test to switch dropout ensemble

    mse_sum = mae_sum = 0.0
    n = 0
    device = next(model.parameters()).device

    for batch_x, batch_y, batch_x_mark, batch_y_mark in loader:
        batch_x      = batch_x.to(device)
        batch_y      = batch_y.to(device)
        batch_x_mark = batch_x_mark.to(device)
        batch_y_mark = batch_y_mark.to(device)

        pred   = model_forward(
            model, configs.model,
            batch_x, batch_x_mark, batch_y, batch_y_mark,
            configs.pred_len, configs.label_len,
        )
        target = batch_y[:, -configs.pred_len:, :].to(device)

        mse_sum += nn.MSELoss(reduction='sum')(pred, target).item()
        mae_sum += nn.L1Loss(reduction='sum')(pred, target).item()
        n       += pred.numel()

    configs.test = False  # restore to training mode
    model.train()
    return {'mse': mse_sum / n, 'mae': mae_sum / n}


# ═══════════════════════════════════════════════════════════════════════════════
# Model registry
# ═══════════════════════════════════════════════════════════════════════════════

MODEL_REGISTRY: dict[str, tuple] = {
    'CATS':    (CATS,    config_cats),
    'LSINet':  (LSINet,  config_lsinet),
    'MLF':     (MLF,     config_mlf),
    'PDF':     (PDF,     config_pdf),
    'SEMixer': (SEMixer, config_semixer),
    'TFPS':    (TFPS,    config_tfps),
    'TimeXer': (TimeXer, config_timexer),
}


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description='Train any demo TSFM model on standard benchmarks.')

    # Required
    p.add_argument('--model', required=True, choices=sorted(MODEL_REGISTRY),
                   help='Model to train')
    p.add_argument('--dataset', required=True,
                   choices=sorted(DATASET_CHANNELS),
                   help='Benchmark dataset')

    # Data
    p.add_argument('--data_dir', default='.',
                   help='Directory to store / load CSV files (default: .)')
    p.add_argument('--seq_len',   type=int, default=512,
                   help='Encoder input length (default: 512)')
    p.add_argument('--pred_len',  type=int, default=96,
                   help='Forecast horizon (default: 96)')
    p.add_argument('--label_len', type=int, default=48,
                   help='Decoder past-context length (default: 48)')

    # Training
    p.add_argument('--batch_size',   type=int,   default=32)
    p.add_argument('--lr',           type=float, default=1e-4)
    p.add_argument('--epochs',       type=int,   default=10)
    p.add_argument('--patience',     type=int,   default=3,
                   help='Early-stopping patience (default: 3)')
    p.add_argument('--num_workers',  type=int,   default=0)

    # Hardware / output
    p.add_argument('--gpu',        type=int, default=0)
    p.add_argument('--output_dir', default='./checkpoints',
                   help='Directory to save best checkpoints')

    return p.parse_args()


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    cli = parse_args()

    device = torch.device(
        f'cuda:{cli.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f'Device : {device}')

    # ── Build model config ───────────────────────────────────────────────────
    enc_in = DATASET_CHANNELS[cli.dataset]
    configs = make_base_args(
        cli.model,
        seq_len=cli.seq_len,
        pred_len=cli.pred_len,
        enc_in=enc_in,
        label_len=cli.label_len,
    )
    configs.batch_size    = cli.batch_size
    configs.learning_rate = cli.lr
    configs.train_epochs  = cli.epochs
    configs.patience      = cli.patience
    configs.device        = device
    configs.test          = False  # SEMixer: train mode

    _, config_fn = MODEL_REGISTRY[cli.model]
    configs = config_fn(configs)
    configs.test = False  # re-set after config_fn (run_demo sets test=True)

    # ── Data ─────────────────────────────────────────────────────────────────
    print(f'Dataset: {cli.dataset}  (enc_in={enc_in})')
    train_ds, val_ds, test_ds, scaler = build_datasets(
        cli.dataset, cli.seq_len, cli.pred_len, cli.label_len, cli.data_dir)
    print(f'  train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}')

    kw = dict(num_workers=cli.num_workers, pin_memory=(device.type == 'cuda'))
    train_loader = DataLoader(train_ds, batch_size=cli.batch_size,
                              shuffle=True,  drop_last=True,  **kw)
    val_loader   = DataLoader(val_ds,   batch_size=cli.batch_size,
                              shuffle=False, drop_last=False, **kw)
    test_loader  = DataLoader(test_ds,  batch_size=cli.batch_size,
                              shuffle=False, drop_last=False, **kw)

    # ── Model ────────────────────────────────────────────────────────────────
    module, _ = MODEL_REGISTRY[cli.model]
    model = module.Model(configs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model  : {cli.model}  params={n_params:,}')

    optimizer = torch.optim.Adam(model.parameters(), lr=cli.lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cli.lr,
        steps_per_epoch=len(train_loader),
        epochs=cli.epochs,
    )

    os.makedirs(cli.output_dir, exist_ok=True)
    ckpt_path = os.path.join(
        cli.output_dir, f'{cli.model}_{cli.dataset}_pl{cli.pred_len}_best.pt')

    # ── Training loop ────────────────────────────────────────────────────────
    best_val_mse = float('inf')
    no_improve   = 0

    print(f'\n{"="*60}')
    print(f' Training {cli.model} on {cli.dataset}  pred_len={cli.pred_len}')
    print(f'{"="*60}')

    for epoch in range(1, cli.epochs + 1):
        model.train()
        configs.test = False
        t0 = _time.time()
        total_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()

            loss = training_step(model, batch, configs)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        avg_train = total_loss / len(train_loader)
        val_m     = evaluate(model, val_loader, configs)
        elapsed   = _time.time() - t0

        print(
            f'Epoch {epoch:3d}/{cli.epochs}  '
            f'train_loss={avg_train:.4f}  '
            f'val_mse={val_m["mse"]:.4f}  val_mae={val_m["mae"]:.4f}  '
            f'({elapsed:.1f}s)'
        )

        if val_m['mse'] < best_val_mse:
            best_val_mse = val_m['mse']
            torch.save(model.state_dict(), ckpt_path)
            no_improve = 0
            print(f'  ✓ checkpoint saved → {ckpt_path}')
        else:
            no_improve += 1
            if no_improve >= cli.patience:
                print(f'  Early stopping (patience={cli.patience}).')
                break

    # ── Test evaluation ──────────────────────────────────────────────────────
    print(f'\nLoading best checkpoint …')
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_m = evaluate(model, test_loader, configs)
    print(f'Test MSE={test_m["mse"]:.4f}  MAE={test_m["mae"]:.4f}')
    print(f'Done.  Best checkpoint: {ckpt_path}')


if __name__ == '__main__':
    main()
