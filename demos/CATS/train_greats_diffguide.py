#!/usr/bin/env python3
"""GREATS training that scores against a fixed weight-space diff instead of a guiding batch.

Normally GREATS scores each training sample's per-layer gradient against a
guiding batch's gradient (a forward+backward pass on real guide samples).
Here there is no guiding batch: instead we load a diff_model.pth produced by
train_diff.py (the element-wise difference between a trained model's weights
and its pre-training weights) and use it directly as the "alignment
direction" — each training sample's per-layer gradient is scored by its dot
product with the corresponding layer's diff tensor, summed across all scored
layers.

Requires --diff_ckpt to come from a model with the *same architecture*
(d_model, d_ff, n_heads, d_layers, patch_len, stride, ...) as this script's
model, since parameters are matched by name.
"""

import sys
import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from model import Model
from data_provider import multi_data_provider, univariate_data_provider, downsample_dataset, shuffle_dataset
from torch.utils.data import ConcatDataset, Subset
from train_greats import (
    _channel_subset,
    _register_scoring_hooks,
    _to_bth,
    _compute_s_tr_tr,
    _greedy_diverse_topk,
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
# Diff-vector scoring
# ---------------------------------------------------------------------------

def _build_param_diff_map(model: nn.Module, diff_state: dict, device) -> dict:
    """Map id(parameter tensor) -> diff tensor (on device), matched by parameter name.

    diff_state comes from torch.load(diff_ckpt) — a state_dict-shaped mapping of
    name -> (trained - original) tensor, produced by train_diff.py. Only
    parameters present in both model.named_parameters() and diff_state are mapped;
    everything else falls back to contributing nothing to the score.
    """
    diff_by_id = {}
    missing = []
    for name, p in model.named_parameters():
        if name in diff_state:
            diff_by_id[id(p)] = diff_state[name].to(device)
        else:
            missing.append(name)
    if missing:
        print(f'  [diffguide] {len(missing)} model parameters have no matching '
              f'entry in --diff_ckpt (architecture mismatch?) — they will not be scored.',
              flush=True)
    return diff_by_id


@torch.no_grad()
def _compute_scores_vs_diff(
    caches: dict,
    B_tr:   int,
    n_vars: int,
    diff_by_id: dict,
) -> torch.Tensor | None:
    """Dot each training sample's per-layer gradient against the fixed diff tensor.

    Same per-layer construction as train_greats._compute_scores, but instead of
    an inner product against a guide sample's gradient, it's an inner product
    against a single fixed weight-space vector (the diff). Returns [B_tr] row
    scores summed across all scored layers, or None if no scored layer had a
    matching diff tensor.
    """
    row_scores: torch.Tensor | None = None

    for cache in caches.values():
        mod = cache.module

        w_diff = diff_by_id.get(id(mod.weight)) if getattr(mod, 'weight', None) is not None else None
        b_diff = diff_by_id.get(id(mod.bias))   if getattr(mod, 'bias', None) is not None else None
        if w_diff is None and b_diff is None:
            continue

        b_by_ci: dict = {ci: B for ci, B in cache.B_pairs}

        for ci, A in enumerate(cache.A_list):
            if A is None:
                continue
            B = b_by_ci.get(ci)
            if B is None:
                continue

            A_n, ok_a = _to_bth(A, B_tr, n_vars)
            B_n, ok_b = _to_bth(B, B_tr, n_vars)
            if not (ok_a and ok_b):
                continue

            s = None
            if isinstance(mod, nn.Linear):
                if w_diff is not None:
                    # C[b] = einsum('th,tk->hk', A[b], B[b]) -> [B_tr, in, out]
                    C = torch.einsum('bth,btk->bhk', A_n, B_n)
                    s_w = torch.einsum('bhk,hk->b', C, w_diff.T)   # weight is [out, in]
                    s = s_w if s is None else s + s_w
                if b_diff is not None:
                    s_b = B_n.sum(1) @ b_diff
                    s = s_b if s is None else s + s_b

            elif isinstance(mod, nn.LayerNorm):
                def _xhat(X, _eps=mod.eps):
                    m = X.mean(-1, keepdim=True)
                    v = X.var(-1, unbiased=False, keepdim=True)
                    return (X - m) / (v + _eps).sqrt()

                if w_diff is not None:
                    G = (B_n * _xhat(A_n)).sum(1)   # [B_tr, H]
                    s_w = G @ w_diff
                    s = s_w if s is None else s + s_w
                if b_diff is not None:
                    s_b = B_n.sum(1) @ b_diff
                    s = s_b if s is None else s + s_b

            else:
                continue

            if s is not None:
                row_scores = s if row_scores is None else (row_scores + s)

    return row_scores


def select_by_diff(
    model:            nn.Module,
    train_batch:      tuple,
    diff_by_id:       dict,
    pred_len:         int,
    device:           torch.device,
    selection_ratio:  float,
    diversity_weight: float = 0.0,
    lr:               float = 1e-4,
):
    """1-pass scoring: forward+backward on the train batch only, dot each
    sample's per-layer gradient with the fixed diff tensor, select top-k.

    Returns:
        sel_idx:         LongTensor of selected sample indices
        selected_batch:  subset of train_batch indexed by sel_idx (tensors on CPU)
    """
    was_train = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    bx_tr, by_tr, bxm_tr, bym_tr = train_batch
    B_tr   = bx_tr.shape[0]
    n_vars = bx_tr.shape[2]

    bx_tr = bx_tr.float().to(device)
    by_tr = by_tr.float().to(device)

    handles, caches = _register_scoring_hooks(model)
    out_tr = model(bx_tr)[:, -pred_len:, :]
    tgt_tr = by_tr[:, -pred_len:, :]
    F.mse_loss(out_tr, tgt_tr).backward()
    for h in handles:
        h.remove()
    model.zero_grad(set_to_none=True)

    row_scores = _compute_scores_vs_diff(caches, B_tr, n_vars, diff_by_id)
    k = max(1, min(int(round(selection_ratio * B_tr)), B_tr))

    if row_scores is None:
        sel_idx = torch.arange(B_tr, device=device)
    elif diversity_weight > 0.0:
        S_tr_tr = _compute_s_tr_tr(caches, B_tr, 0, n_vars)
        if S_tr_tr is not None:
            sel_idx = _greedy_diverse_topk(row_scores, S_tr_tr, k, lr, diversity_weight)
        else:
            sel_idx = torch.topk(row_scores, k=k, largest=True).indices
    else:
        sel_idx = torch.topk(row_scores, k=k, largest=True).indices

    if was_train:
        model.train()

    def _sel(t):
        return t[sel_idx.cpu()] if isinstance(t, torch.Tensor) else t

    selected_batch = (_sel(bx_tr.cpu()), _sel(by_tr.cpu()), _sel(bxm_tr), _sel(bym_tr))
    return sel_idx, selected_batch


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(description='CATS — GREATS training scored against a fixed weight diff')
    # Data
    p.add_argument('--data',        type=str, nargs='+', default=['ETTh1'],
                   help='Training dataset(s), e.g. --data ETTh1 ETTh2')
    p.add_argument('--features',    type=str,   default='M')
    p.add_argument('--target',      type=str,   default='OT')
    p.add_argument('--seq_len',     type=int,   default=96)
    p.add_argument('--label_len',   type=int,   default=48)
    p.add_argument('--pred_len',    type=int,   default=96)
    p.add_argument('--batch_size',  type=int,   default=32)
    p.add_argument('--num_workers', type=int,   default=0)
    p.add_argument('--cache_dir',    type=str,   default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--dataset_path', type=str,   default=None,
                   help='Directory containing CSV files. If set, load from here instead of downloading from thuml.')
    p.add_argument('--univariate',      action='store_true',
                   help='Expand each channel into an independent sample (enc_in=1). '
                        'Enables mixing datasets with different channel counts.')
    p.add_argument('--channels',        type=int, nargs='+', default=None,
                   help='Channel indices to keep (0-based). Default: all channels. '
                        'Example: --channels 0 3 6')
    p.add_argument('--downsample',      type=float, default=None,
                   help='Fraction of training samples to keep, e.g. 0.1 keeps 10%%. '
                        'Applied after univariate expansion. Val/test are unaffected.')
    p.add_argument('--downsample_seed', type=int,   default=42,
                   help='Random seed for downsampling (default: 42)')
    p.add_argument('--random',          action='store_true',
                   help='Globally shuffle the combined training dataset so samples from '
                        'all sources are interleaved, then use shuffle=True in the DataLoader.')
    p.add_argument('--select_ratio',    type=float, default=None,
                   help='Fraction of each batch to keep via random selection during warmup, '
                        'e.g. 0.5. Uses ceil so at least 1 sample is always kept. (0, 1]')
    # GREATS-specific
    p.add_argument('--diff_ckpt',         type=str,   required=True,
                   help='Path to diff_model.pth produced by train_diff.py — the fixed '
                        'weight-space alignment signal used instead of a guiding batch.')
    p.add_argument('--selection_ratio',   type=float, default=0.5,
                   help='Fraction of training batch to keep after GREATS scoring')
    p.add_argument('--greats_start_step', type=int,   default=0,
                   help='Warm-up steps before GREATS activates (0 = from the start)')
    p.add_argument('--greats_pause',      type=int,   default=0,
                   help='Steps to skip between GREATS applications, after greats_start_step. '
                        '0 = every step, 1 = every other step, 2 = every third step, etc.')
    p.add_argument('--diversity_weight',  type=float, default=0.0,
                   help='Penalty multiplier for train-train gradient similarity (0 = plain GREATS topk).')
    # Training
    p.add_argument('--train_epochs',   type=int,   default=10)
    p.add_argument('--learning_rate',  type=float, default=1e-4)
    p.add_argument('--patience',       type=int,   default=3)
    p.add_argument('--checkpoints',    type=str,   default=os.path.join(MODEL_DIR, 'checkpoints'))
    # Model (identical to train.py — must match the architecture that produced --diff_ckpt)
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


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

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

    print(f'Loading diff checkpoint ← {args.diff_ckpt}', flush=True)
    diff_state = torch.load(args.diff_ckpt, map_location=device)
    diff_by_id = _build_param_diff_map(model, diff_state, device)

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
                    _, train_batch = select_by_diff(
                        model, train_batch, diff_by_id,
                        pred_len=args.pred_len,
                        device=device,
                        selection_ratio=args.selection_ratio,
                        diversity_weight=args.diversity_weight,
                        lr=args.learning_rate,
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
