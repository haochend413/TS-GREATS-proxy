#!/usr/bin/env python3
"""GREATS training with cosine-similarity scoring.

Identical to train_greats.py except for how the importance score is computed.

Original train_greats:
    score[i, j] = <G_train_i, G_guide_j>   (raw dot product)

This script:
    score[i, j] = <G_train_i / ||G_train_i||, G_guide_j / ||G_guide_j||>  (cosine similarity)

The normalization is applied to the *full* gradient vector for each sample
(concatenated across all scored layers), not per-layer. This means the score
measures pure directional alignment, independent of gradient magnitude.

Motivation: if training samples differ mainly in gradient norm rather than
direction, the raw dot product gives an unfair advantage to high-norm samples.
The cosine variant removes that bias.
"""

import sys
import os
import copy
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
from data_provider import (
    multi_data_provider, univariate_data_provider,
    downsample_dataset, shuffle_dataset,
)
from torch.utils.data import ConcatDataset, Subset

# Re-use all shared infrastructure from train_greats
from train_greats import (
    _channel_subset,
    _LayerCache,
    _is_param_input,
    _register_scoring_hooks,
    _to_bth,
    _GuidingPool,
)

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model   = _cats_train.build_model
training_step = _cats_train.training_step
_Tee          = _cats_train._Tee


# ---------------------------------------------------------------------------
# Data provider (same as train_greats.py)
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
# Cosine-similarity score computation
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_cosine_scores(
    caches: dict,
    B_tr:   int,
    B_gu:   int,
    n_vars: int,
    eps:    float = 1e-8,
) -> torch.Tensor | None:
    """Collect full gradient vectors across all layers, normalize, then score.

    For each sample (train or guide) the gradient vector is the concatenation
    of per-parameter gradient contributions across every scored layer:
        [Linear weight grad (flattened), Linear bias grad, LN weight grad, LN bias grad, ...]

    Each vector is L2-normalized to unit length, giving a score in [-1, 1]
    that reflects pure directional alignment rather than gradient magnitude.

    Returns [B_tr, B_gu] cosine-similarity matrix, or None if no layers scored.
    """
    B_total = B_tr + B_gu
    G_tr_parts: list[torch.Tensor] = []
    G_gu_parts: list[torch.Tensor] = []

    for cache in caches.values():
        mod = cache.module

        b_by_ci: dict = {}
        for ci, B in cache.B_pairs:
            b_by_ci[ci] = B

        for ci, A in enumerate(cache.A_list):
            if A is None:
                continue
            B = b_by_ci.get(ci)
            if B is None:
                continue

            A_n, ok_a = _to_bth(A, B_total, n_vars)
            B_n, ok_b = _to_bth(B, B_total, n_vars)
            if not (ok_a and ok_b):
                continue

            A_tr, A_gu = A_n[:B_tr].float(), A_n[B_tr:].float()
            B_tr_, B_gu_ = B_n[:B_tr].float(), B_n[B_tr:].float()

            if isinstance(mod, nn.Linear):
                # Weight gradient: C[b] = sum_t(A[b,t] ⊗ B[b,t]) → [B, d_in * d_out]
                C_tr = torch.einsum('bth,btk->bhk', A_tr, B_tr_).reshape(B_tr, -1)
                C_gu = torch.einsum('bth,btk->bhk', A_gu, B_gu_).reshape(B_gu, -1)
                G_tr_parts.append(C_tr)
                G_gu_parts.append(C_gu)

                if mod.bias is not None:
                    # Bias gradient: sum over seq → [B, d_out]
                    G_tr_parts.append(B_tr_.sum(1))
                    G_gu_parts.append(B_gu_.sum(1))

            elif isinstance(mod, nn.LayerNorm):
                def _xhat(X, eps=mod.eps):
                    m = X.mean(-1, keepdim=True)
                    v = X.var(-1, unbiased=False, keepdim=True)
                    return (X - m) / (v + eps).sqrt()

                xh_tr = _xhat(A_tr)
                xh_gu = _xhat(A_gu)

                # Weight gradient: (B * xhat).sum(T) → [B, H]
                G_tr_parts.append((B_tr_ * xh_tr).sum(1))
                G_gu_parts.append((B_gu_ * xh_gu).sum(1))

                if mod.bias is not None:
                    # Bias gradient: B.sum(T) → [B, H]
                    G_tr_parts.append(B_tr_.sum(1))
                    G_gu_parts.append(B_gu_.sum(1))

    if not G_tr_parts:
        return None

    # Concatenate across all layers → full gradient vector per sample
    G_tr = torch.cat(G_tr_parts, dim=1)  # [B_tr, D_total]
    G_gu = torch.cat(G_gu_parts, dim=1)  # [B_gu, D_total]

    # L2-normalize each sample's gradient independently
    G_tr = G_tr / G_tr.norm(dim=1, keepdim=True).clamp(min=eps)
    G_gu = G_gu / G_gu.norm(dim=1, keepdim=True).clamp(min=eps)

    # Cosine similarity matrix: [B_tr, B_gu], values in [-1, 1]
    return G_tr @ G_gu.T


# ---------------------------------------------------------------------------
# Selection entry point (replaces select_by_ghost from train_greats)
# ---------------------------------------------------------------------------

def select_by_cosine(
    model:           nn.Module,
    train_batch:     tuple,
    guide_batch:     tuple,
    pred_len:        int,
    device:          torch.device,
    selection_ratio: float,
):
    """1-pass cosine-similarity GREATS: same as select_by_ghost but with
    L2-normalized gradient vectors so the score reflects alignment only."""
    was_train = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    bx_tr, by_tr, bxm_tr, bym_tr = train_batch
    bx_gu, by_gu, _,      _      = guide_batch

    B_tr   = bx_tr.shape[0]
    B_gu   = bx_gu.shape[0]
    n_vars = bx_tr.shape[2]

    bx_tr = bx_tr.float().to(device)
    by_tr = by_tr.float().to(device)
    bx_gu = bx_gu.float().to(device)
    by_gu = by_gu.float().to(device)

    bx_all = torch.cat([bx_tr, bx_gu], dim=0)
    by_all = torch.cat([by_tr, by_gu], dim=0)

    handles, caches = _register_scoring_hooks(model)
    out_all = model(bx_all)[:, -pred_len:, :]
    tgt_all = by_all[:, -pred_len:, :]
    F.mse_loss(out_all, tgt_all).backward()
    for h in handles:
        h.remove()
    model.zero_grad(set_to_none=True)

    S = _compute_cosine_scores(caches, B_tr, B_gu, n_vars)
    if S is None:
        sel_idx = torch.arange(B_tr, device=device)
    else:
        k = max(1, min(int(round(selection_ratio * B_tr)), B_tr))
        sel_idx = torch.topk(S.mean(dim=1), k=k, largest=True).indices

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
    p = argparse.ArgumentParser(description='CATS — GREATS cosine-similarity training')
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
    p.add_argument('--guiding_size',      type=int,   default=8)
    p.add_argument('--selection_ratio',   type=float, default=0.5)
    p.add_argument('--greats_start_step', type=int,   default=0)
    p.add_argument('--guiding_fixed',     action='store_true')
    p.add_argument('--guiding_from_end',  action='store_true')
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

    guiding_pool = _GuidingPool(args)

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    tee         = _Tee(os.path.join(args.checkpoints, 'log.txt'))
    log_every   = max(1, len(train_loader) // 100)
    global_step = 0

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, train_batch in enumerate(train_loader, 1):
                if global_step >= args.greats_start_step:
                    guide_batch = guiding_pool.sample()
                    _, train_batch = select_by_cosine(
                        model, train_batch, guide_batch,
                        pred_len        = args.pred_len,
                        device          = device,
                        selection_ratio = args.selection_ratio,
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
                          f'  loss={np.mean(epoch_losses):.4f}  [cosine {status}]',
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
