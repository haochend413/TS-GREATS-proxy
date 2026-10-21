#!/usr/bin/env python3
"""train_greats_lossselect_savematrix.py, but scored by cosine similarity
instead of raw GREATS inner product.

Guiding batch selection is the same two-stage process as
train_greats_lossselect_savematrix.py:
  1. Sample a `guiding_size` candidate pool from the guiding dataset.
  2. Forward-pass the pool (no grad), compute per-sample loss.
  3. Keep the top `final_guiding_size` candidates by loss — this filtered
     batch is the real guiding batch used for GREATS scoring.

The only thing that changes is the scoring step itself. Regular GREATS scores
S[i, j] = <grad_i, grad_j> — the raw (unnormalized) inner product between a
training sample's gradient and a guiding sample's gradient, so magnitude
matters: a training sample with a huge gradient scores high just from size,
regardless of direction. Here, S[i, j] is instead the cosine similarity —
the inner product "normalized by size" (each side divided by its own L2
norm):

    S_cos[i, j] = <grad_i, grad_j> / (||grad_i|| * ||grad_j||)   in [-1, 1]

This measures *directional alignment* only — does training on sample i push
the model the same way as sample j would want — independent of how large
either gradient is. This script only ever computes/selects on this cosine
score; the raw inner product is never materialized.

Everything else — loss-based guiding subselection, S-matrix logging,
guide-index logging, full validation-set loss/gradnorm snapshots — is
identical to train_greats_lossselect_savematrix.py. "S" in s_matrix.json now
holds cosine values (range [-1, 1]) instead of raw inner products; all other
JSON schemas and visualizers (inspect_s_matrix.py, visualize_guide_overlap.py,
visualize_val_loss.py) work unchanged.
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
from data_provider import (
    multi_data_provider, univariate_data_provider,
    downsample_dataset, shuffle_dataset,
)
from torch.utils.data import ConcatDataset, Subset
from train_greats import (
    _channel_subset,
    _GuidingPool,
    _register_scoring_hooks,
    _to_bth,
)
from train_greats_lossselect import _per_sample_loss
from train_greats_savematrix import _guide_raw_grad_norms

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
# Cosine-similarity scoring
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_cosine_scores(caches: dict, B_tr: int, B_gu: int, n_vars: int) -> torch.Tensor | None:
    """Cosine-similarity variant of train_greats._compute_scores.

    Same per-layer construction (every scored layer's per-sample gradient
    piece is treated as if concatenated into one big per-sample vector), but
    the accumulated dot-product matrix is normalized by each sample's full
    gradient-vector norm ("size"):

        S_cos[i, j] = <grad_i, grad_j> / (||grad_i|| * ||grad_j||)

    Per-sample squared norms are accumulated layer-by-layer alongside the raw
    dot products (one extra `.pow(2).sum(dim=1)` per layer piece — cheap,
    no extra concatenation), then divided out at the end.

    Returns [B_tr, B_gu] cosine similarity matrix in [-1, 1], or None if no
    compatible layers were found.
    """
    B_total = B_tr + B_gu
    S:     torch.Tensor | None = None
    tr_sq: torch.Tensor | None = None
    gu_sq: torch.Tensor | None = None

    def _acc_tr(part: torch.Tensor):
        nonlocal tr_sq
        s = part.pow(2).sum(dim=1)
        tr_sq = s if tr_sq is None else tr_sq + s

    def _acc_gu(part: torch.Tensor):
        nonlocal gu_sq
        s = part.pow(2).sum(dim=1)
        gu_sq = s if gu_sq is None else gu_sq + s

    for cache in caches.values():
        mod = cache.module
        b_by_ci: dict = {ci: B for ci, B in cache.B_pairs}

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

            A_tr, A_gu   = A_n[:B_tr], A_n[B_tr:]
            B_tr_, B_gu_ = B_n[:B_tr], B_n[B_tr:]

            if isinstance(mod, nn.Linear):
                C_tr = torch.einsum('bth,btk->bhk', A_tr, B_tr_).reshape(B_tr, -1)
                C_gu = torch.einsum('bth,btk->bhk', A_gu, B_gu_).reshape(B_gu, -1)
                S_l  = C_tr @ C_gu.T
                _acc_tr(C_tr)
                _acc_gu(C_gu)

                if mod.bias is not None:
                    b_tr = B_tr_.sum(1)
                    b_gu = B_gu_.sum(1)
                    S_l  = S_l + b_tr @ b_gu.T
                    _acc_tr(b_tr)
                    _acc_gu(b_gu)

            elif isinstance(mod, nn.LayerNorm):
                def _xhat(X, _eps=mod.eps):
                    m = X.mean(-1, keepdim=True)
                    v = X.var(-1, unbiased=False, keepdim=True)
                    return (X - m) / (v + _eps).sqrt()

                xh_tr = _xhat(A_tr)
                xh_gu = _xhat(A_gu)
                G_tr  = (B_tr_ * xh_tr).sum(1)
                G_gu  = (B_gu_ * xh_gu).sum(1)
                S_l   = G_tr @ G_gu.T
                _acc_tr(G_tr)
                _acc_gu(G_gu)

                if mod.bias is not None:
                    b_tr = B_tr_.sum(1)
                    b_gu = B_gu_.sum(1)
                    S_l  = S_l + b_tr @ b_gu.T
                    _acc_tr(b_tr)
                    _acc_gu(b_gu)

            else:
                continue

            S = S_l if S is None else (S + S_l)

    if S is None:
        return None

    norm_tr = tr_sq.clamp_min(1e-12).sqrt()   # [B_tr]
    norm_gu = gu_sq.clamp_min(1e-12).sqrt()   # [B_gu]
    return S / (norm_tr.unsqueeze(1) * norm_gu.unsqueeze(0))


def select_and_return_s(
    model, train_batch, guide_batch, pred_len, device, selection_ratio
):
    """Like train_greats_savematrix.select_and_return_s, but scores via
    cosine similarity (_compute_cosine_scores) instead of the raw inner
    product. row_scores/topk selection work exactly the same way, just on
    cosine values instead of raw dot products."""
    was_train = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    bx_tr, by_tr, bxm_tr, bym_tr = train_batch
    bx_gu, by_gu, _, _            = guide_batch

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

    with torch.no_grad():
        out_gu = out_all[B_tr:].detach()
        tgt_gu = tgt_all[B_tr:].detach()
        guide_losses = ((out_gu - tgt_gu) ** 2).mean(dim=(1, 2))   # [B_gu]

    guide_grad_norms = _guide_raw_grad_norms(caches, B_tr, B_gu, n_vars)

    S = _compute_cosine_scores(caches, B_tr, B_gu, n_vars)
    if S is None:
        sel_idx    = torch.arange(B_tr, device=device)
        row_scores = torch.zeros(B_tr, device=device)
    else:
        k          = max(1, min(int(round(selection_ratio * B_tr)), B_tr))
        row_scores = S.mean(dim=1)
        sel_idx    = torch.topk(row_scores, k=k, largest=True).indices

    if was_train:
        model.train()

    def _sel(t):
        return t[sel_idx.cpu()] if isinstance(t, torch.Tensor) else t

    selected_batch = (_sel(bx_tr.cpu()), _sel(by_tr.cpu()), _sel(bxm_tr), _sel(bym_tr))
    return sel_idx, selected_batch, S, row_scores, guide_losses, guide_grad_norms




@torch.no_grad()
def _full_dataset_losses(model: nn.Module, dataset, pred_len: int, device, batch_size: int = 256) -> torch.Tensor:
    """Per-sample MSE loss for every sample in `dataset` (e.g. the whole guiding/
    validation split), in dataset-index order.

    Uses its own shuffle=False DataLoader so the returned tensor's position i
    corresponds directly to dataset index i — needed to line up with
    guide_indices highlighting. Independent of guiding_size / final_guiding_size:
    this always covers the full dataset, not just the sampled pool.
    """
    was_train = model.training
    model.eval()

    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    losses = []
    for bx, by, _, _ in loader:
        bx = bx.float().to(device)
        by = by.float().to(device)
        out = model(bx)[:, -pred_len:, :]
        tgt = by[:, -pred_len:, :]
        l = ((out - tgt) ** 2).mean(dim=tuple(range(1, out.dim())))
        losses.append(l.cpu())

    if was_train:
        model.train()
    return torch.cat(losses)


def _batch_grad_norms(model: nn.Module, bx: torch.Tensor, by: torch.Tensor,
                       pred_len: int, device) -> torch.Tensor:
    """Per-sample raw gradient norm for one batch, considered on its own (no
    train-side comparison — just this batch's own per-sample gradients).

    Same layer-wise construction as train_greats._compute_scores, but
    accumulates a running sum-of-squares per layer instead of concatenating
    every layer's [B, H*K] piece into one [B, D_total] tensor before taking
    the norm (see train_greats_lossselect_fullgradwarm_savematrix.py for why
    that matters at scale — same fix applied here from the start).
    """
    was_train = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    B      = bx.shape[0]
    n_vars = bx.shape[2]
    bx = bx.float().to(device)
    by = by.float().to(device)

    handles, caches = _register_scoring_hooks(model)
    out = model(bx)[:, -pred_len:, :]
    tgt = by[:, -pred_len:, :]
    F.mse_loss(out, tgt).backward()
    for h in handles:
        h.remove()
    model.zero_grad(set_to_none=True)

    sq_sum: torch.Tensor | None = None

    def _accumulate(part: torch.Tensor):
        nonlocal sq_sum
        s = part.pow(2).sum(dim=1)
        sq_sum = s if sq_sum is None else sq_sum + s

    with torch.no_grad():
        for cache in caches.values():
            mod     = cache.module
            b_by_ci = {ci: Bg for ci, Bg in cache.B_pairs}

            for ci, A in enumerate(cache.A_list):
                if A is None:
                    continue
                Bg = b_by_ci.get(ci)
                if Bg is None:
                    continue
                A_n, ok_a = _to_bth(A, B, n_vars)
                B_n, ok_b = _to_bth(Bg, B, n_vars)
                if not (ok_a and ok_b):
                    continue

                A_f = A_n.float()
                B_f = B_n.float()

                if isinstance(mod, nn.Linear):
                    _accumulate(torch.einsum('bth,btk->bhk', A_f, B_f).reshape(B, -1))
                    if mod.bias is not None:
                        _accumulate(B_f.sum(1))
                elif isinstance(mod, nn.LayerNorm):
                    def _xhat(X, _eps=mod.eps):
                        m = X.mean(-1, keepdim=True)
                        v = X.var(-1, unbiased=False, keepdim=True)
                        return (X - m) / (v + _eps).sqrt()
                    _accumulate((B_f * _xhat(A_f)).sum(1))
                    if mod.bias is not None:
                        _accumulate(B_f.sum(1))

    if was_train:
        model.train()
    if sq_sum is None:
        return torch.zeros(B)
    return sq_sum.sqrt().cpu()


def _full_dataset_grad_norms(model: nn.Module, dataset, pred_len: int, device,
                              batch_size: int = 64) -> torch.Tensor:
    """Per-sample raw gradient norm for every sample in `dataset`, in dataset-
    index order. Much heavier than _full_dataset_losses: needs a forward+
    backward pass with hook-based activation caching per chunk, hence the
    smaller default batch_size.
    """
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    norms = []
    for bx, by, _, _ in loader:
        norms.append(_batch_grad_norms(model, bx, by, pred_len, device))
    return torch.cat(norms)


def _select_top_loss_with_idx(batch: tuple, losses, k: int):
    """Like train_greats_lossselect._select_top_loss, but also returns the
    (local, within-pool) positions that were selected — needed to map back to
    underlying dataset indices via guiding_pool.last_indices."""
    k = min(k, losses.shape[0])
    idx = torch.topk(losses, k=k, largest=True).indices

    def _sel(t):
        return t[idx] if isinstance(t, torch.Tensor) else t

    bx, by, bxm, bym = batch
    return (_sel(bx), _sel(by), _sel(bxm), _sel(bym)), idx


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(description='CATS — GREATS scored by cosine similarity + loss-based guiding subselection + S-matrix logging')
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
                   help='Size of the candidate guiding pool sampled each step, before loss filtering')
    p.add_argument('--final_guiding_size', type=int,   default=None,
                   help='Number of top-loss candidates (out of guiding_size) kept as the real '
                        'guiding batch passed to GREATS scoring. Default: same as guiding_size '
                        '(no filtering). Must be <= guiding_size.')
    p.add_argument('--selection_ratio',   type=float, default=0.5)
    p.add_argument('--greats_start_step', type=int,   default=0)
    p.add_argument('--greats_pause',      type=int,   default=0,
                   help='Steps to skip between GREATS applications, after greats_start_step. '
                        '0 = every step, 1 = every other step, 2 = every third step, etc.')
    p.add_argument('--guiding_fixed',     action='store_true')
    p.add_argument('--guiding_from_end',  action='store_true')
    p.add_argument('--guiding_random',    action='store_true',
                   help='Draw a fresh random guiding_size batch each step instead of cycling '
                        'through it sequentially. Ignored if --guiding_fixed is set.')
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
    p.add_argument('--guide_index_every', type=int,  default=1,
                   help='Log the selected final-guiding sample indices every this many GREATS-active '
                        'steps (default: 1 = every active step, needed to compare adjacent steps).')
    p.add_argument('--val_loss_batch_size', type=int, default=256,
                   help='Batch size used for the full guiding/validation-dataset forward pass '
                        'saved every --save_s_every steps to val_loss_snapshots.json (default: 256). '
                        'Independent of guiding_size/final_guiding_size — this always covers the '
                        'whole dataset.')
    p.add_argument('--val_gradnorm_batch_size', type=int, default=64,
                   help='Batch size used for the full guiding/validation-dataset forward+backward '
                        'pass saved every --save_s_every steps to val_gradnorm_snapshots.json '
                        '(default: 64). Smaller than --val_loss_batch_size since this needs '
                        'per-layer activation/gradient caching, not just a plain forward pass.')
    p.add_argument('--no_val_gradnorms', action='store_true',
                   help='Skip the full-dataset gradient-norm snapshot (val_gradnorm_snapshots.json). '
                        'It is considerably more expensive than the loss snapshot (forward+backward '
                        'with hooks over the whole guiding dataset, every --save_s_every steps).')
    p.add_argument('--no_step_ckpts', action='store_true',
                   help='Skip saving a model checkpoint at every --save_s_every step '
                        '(<checkpoints>/step_ckpts/step_<N>.pth). These let visualize_val_loss.py\'s '
                        '--mode examples show the model\'s *actual* prediction at that exact step, '
                        'rather than approximating from the nearest epoch-end checkpoint.')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    final_guiding_size = args.final_guiding_size or args.guiding_size
    if final_guiding_size > args.guiding_size:
        raise ValueError('--final_guiding_size cannot exceed --guiding_size')

    print('Loading training data ...', flush=True)
    train_ds, train_loader = _data_provider(args, 'train')
    print(f'  train samples : {len(train_ds):,}  ({len(train_loader)} batches)', flush=True)

    print('Building model ...', flush=True)
    model = build_model(args, train_ds.enc_in).to(device)
    print(f'  enc_in={train_ds.enc_in}  device={device}', flush=True)
    print(f'  guiding_size={args.guiding_size}  final_guiding_size={final_guiding_size}  [cosine scoring]', flush=True)

    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = OneCycleLR(optimizer, max_lr=args.learning_rate,
                           steps_per_epoch=len(train_loader),
                           epochs=args.train_epochs)

    guiding_pool = _GuidingPool(args)

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    step_ckpt_dir = os.path.join(args.checkpoints, 'step_ckpts')
    if not args.no_step_ckpts:
        os.makedirs(step_ckpt_dir, exist_ok=True)

    guide_dataset = guiding_pool.loader.dataset
    print(f'  guiding/validation dataset size: {len(guide_dataset):,}', flush=True)

    tee         = _Tee(os.path.join(args.checkpoints, 'log.txt'))
    log_every   = max(1, len(train_loader) // 100)
    global_step = 0
    records     = []
    guide_index_records = []
    val_loss_records     = []
    val_gradnorm_records = []
    steps_since_log  = 0
    active_since_log = 0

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
                guide_dataset_indices = None
                if greats_active:
                    guide_pool_batch = guiding_pool.sample()
                    pool_size    = guide_pool_batch[0].shape[0]
                    pool_indices = guiding_pool.last_indices

                    if final_guiding_size < pool_size:
                        pool_losses = _per_sample_loss(model, guide_pool_batch, args.pred_len, device)
                        guide_batch, local_idx = _select_top_loss_with_idx(
                            guide_pool_batch, pool_losses, final_guiding_size)
                    else:
                        guide_batch = guide_pool_batch
                        local_idx   = torch.arange(pool_size)
                    guide_dataset_indices = [pool_indices[i] for i in local_idx.tolist()]

                    (sel_idx, train_batch, S_matrix,
                     row_scores, guide_losses, guide_grad_norms) = select_and_return_s(
                        model, train_batch, guide_batch,
                        pred_len        = args.pred_len,
                        device          = device,
                        selection_ratio = args.selection_ratio,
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
                epoch_losses.append(loss.item())
                global_step += 1

                # Save S matrix + guide stats at requested interval
                if greats_active and S_matrix is not None and global_step % args.save_s_every == 0:
                    if not args.no_step_ckpts:
                        torch.save(model.state_dict(),
                                   os.path.join(step_ckpt_dir, f'step_{global_step}.pth'))

                    guide_loss_mean = float(guide_losses.mean())
                    records.append({
                        'global_step':      global_step,
                        'epoch':            epoch,
                        'B_tr':             int(S_matrix.shape[0]),
                        'B_gu':             int(S_matrix.shape[1]),
                        'S':                S_matrix.cpu().tolist(),
                        'row_scores':       row_scores.cpu().tolist(),
                        'selected':         sel_idx.cpu().tolist(),
                        'guide_losses':     guide_losses.tolist(),
                        'guide_grad_norms': guide_grad_norms.tolist(),
                        'guide_loss_mean':  guide_loss_mean,
                    })
                    print(f'  [S-matrix] step {global_step}  '
                          f'guide_loss_mean={guide_loss_mean:.4f}', flush=True)

                    # Full validation-set loss snapshot, with the selected final
                    # guiding samples highlighted (see visualize_val_loss.py)
                    full_val_losses = _full_dataset_losses(
                        model, guide_dataset, args.pred_len, device,
                        batch_size=args.val_loss_batch_size,
                    )
                    val_loss_records.append({
                        'global_step':      global_step,
                        'epoch':            epoch,
                        'val_losses':       full_val_losses.tolist(),
                        'selected_indices': guide_dataset_indices or [],
                    })

                    # Full validation-set gradient-norm snapshot (expensive: forward+
                    # backward with hooks over the whole dataset)
                    if not args.no_val_gradnorms:
                        full_val_gradnorms = _full_dataset_grad_norms(
                            model, guide_dataset, args.pred_len, device,
                            batch_size=args.val_gradnorm_batch_size,
                        )
                        val_gradnorm_records.append({
                            'global_step':      global_step,
                            'epoch':            epoch,
                            'val_gradnorms':    full_val_gradnorms.tolist(),
                            'selected_indices': guide_dataset_indices or [],
                        })

                # Log selected final-guiding sample indices (for overlap analysis)
                if (greats_active and guide_dataset_indices is not None
                        and global_step % args.guide_index_every == 0):
                    guide_index_records.append({
                        'global_step':    global_step,
                        'epoch':          epoch,
                        'guide_indices':  guide_dataset_indices,
                    })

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

    # Write guide-index log (for overlap analysis)
    gi_path = os.path.join(args.checkpoints, 'guide_indices.json')
    with open(gi_path, 'w') as f:
        json.dump({
            'config':             vars(args),
            'final_guiding_size': final_guiding_size,
            'steps':              guide_index_records,
        }, f)
    print(f'Guide index log saved → {gi_path}  ({len(guide_index_records)} steps)', flush=True)

    # Write full validation-loss snapshot log
    vl_path = os.path.join(args.checkpoints, 'val_loss_snapshots.json')
    with open(vl_path, 'w') as f:
        json.dump({
            'config':      vars(args),
            'dataset_len': len(guide_dataset),
            'snapshots':   val_loss_records,
        }, f)
    print(f'Val-loss snapshot log saved → {vl_path}  ({len(val_loss_records)} snapshots)', flush=True)

    # Write full validation-gradnorm snapshot log
    if not args.no_val_gradnorms:
        vg_path = os.path.join(args.checkpoints, 'val_gradnorm_snapshots.json')
        with open(vg_path, 'w') as f:
            json.dump({
                'config':      vars(args),
                'dataset_len': len(guide_dataset),
                'snapshots':   val_gradnorm_records,
            }, f)
        print(f'Val-gradnorm snapshot log saved → {vg_path}  ({len(val_gradnorm_records)} snapshots)', flush=True)

    return model


if __name__ == '__main__':
    train(build_args())
