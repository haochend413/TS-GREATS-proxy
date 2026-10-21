#!/usr/bin/env python3
"""train_greats_reuseguide_savematrix.py, plus a third batch: the "anti-guiding
batch" — samples the guiding process has already squeezed the most out of —
used to down-weight future guiding samples that would just re-teach the same
thing.

Recap of train_greats_reuseguide_savematrix.py: a guiding batch is held fixed
for --guide_reuse_steps consecutive GREATS-active steps, and its per-sample
loss is retraced after every step's model update.

New here: every time a guiding batch's reuse window finishes, look at how much
each of its samples' loss dropped over the window (baseline loss when the
batch was drawn, minus its loss at the window's end). The single sample whose
loss dropped the most — i.e. the one the model just got the most "free"
improvement on from this window's training — is added to a running
anti-guiding batch, capped at --anti_guide_max_size. Once full, adding a new
sample doesn't evict the oldest one (FIFO) — it evicts whichever *current*
anti-guiding sample has the largest loss under the *current* model (recomputed
fresh each time). A sample that's drifted back up in loss is no longer
"already easy," so it's the weakest member of the anti-guiding collection —
evicting that one keeps the batch curated to samples that are still genuinely
easy for the model right now, rather than just whichever has been sitting
there longest.

From then on, every time GREATS scores a (new) guiding batch against the
training batch, each guiding sample's gradient is also compared against the
anti-guiding batch's aggregate gradient direction (a single vector — see "one
dot product" note below). The more a guiding sample's gradient points the same
way as that aggregate direction, the more it is presumed to be "more of the
same" as what the model has already been milking via the guiding process, so
its influence on training-sample selection is scaled down:

    alignment_j = cosine( grad(guide_j), sum_k grad(anti_guide_k) )   in [-1, 1]
    weight_j    = 1 / (1 + anti_guide_strength * relu(alignment_j))   in (0, 1]

    row_scores[i] = mean_j( weight_j * S[i, j] )

Two implementation notes:
  - The anti-guiding batch's gradients are aggregated by summing them into one
    vector *before* comparing against anything (not by averaging pairwise
    dot products against each anti-guide sample individually) — this is exact,
    not an approximation, because the dot product is linear:
    grad_j . (sum_k grad_k) == sum_k (grad_j . grad_k). It also means the cost
    of the anti-guide comparison doesn't grow with how many samples have
    accumulated in the anti-guiding batch, only with --anti_guide_max_size in
    terms of the one extra forward+backward pass needed to compute that sum
    fresh each step (the aggregate depends on the current model weights).
  - alignment is a *cosine* similarity (normalized by both sides' gradient
    norms), not a raw dot product, so that --anti_guide_strength has a
    consistent, scale-independent meaning regardless of model size or how
    large the anti-guiding batch is.

--no_anti_guide disables all of this (weight_j == 1 always), reproducing
train_greats_reuseguide_savematrix.py's behavior exactly, for direct A/B
comparison.

JSON logging — same three outputs as train_greats_reuseguide_savematrix.py,
each with new fields:

  guide_traces/trace_batch<NNNN>_step<NNNNNN>.json gains:
    "anti_guide_added_index": 1560,   // dataset index moved into the anti-guiding batch this window
    "anti_guide_delta":       0.42,   // its baseline-minus-final loss drop
    "anti_guide_size_after":  3       // anti-guiding batch size after adding it

  s_matrix.json records gain (null if the anti-guiding batch was empty that step):
    "guide_alignment": [...],   // [B_gu] cosine alignment of each guide sample vs the anti-guide direction
    "guide_weight":    [...]    // [B_gu] weight actually applied before averaging into row_scores

step_ckpts/ (window-aligned checkpoints) work exactly as in
train_greats_reuseguide_savematrix.py; see --no_step_ckpts.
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
    _register_scoring_hooks,
    _to_bth,
    _GuidingPool,
)
from train_greats_lossselect import _per_sample_loss

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model   = _cats_train.build_model
training_step = _cats_train.training_step
_Tee          = _cats_train._Tee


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
# Guide gradient norm helper (unweighted diagnostic, same as train_greats_savematrix)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _guide_raw_grad_norms(caches, B_tr, B_gu, n_vars):
    """Compute the L2 norm of each guide sample's raw (un-normalised) gradient vector.
    Returns a CPU FloatTensor of shape [B_gu], or zeros if no layers captured.
    """
    B_total = B_tr + B_gu
    gu_parts: list = []

    for cache in caches.values():
        mod     = cache.module
        b_by_ci = {ci: B for ci, B in cache.B_pairs}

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

            A_gu_ = A_n[B_tr:].float()
            B_gu_ = B_n[B_tr:].float()

            if isinstance(mod, nn.Linear):
                gu_parts.append(
                    torch.einsum('bth,btk->bhk', A_gu_, B_gu_).reshape(B_gu, -1))
                if mod.bias is not None:
                    gu_parts.append(B_gu_.sum(1))
            elif isinstance(mod, nn.LayerNorm):
                def _xhat(X, _eps=mod.eps):
                    m = X.mean(-1, keepdim=True)
                    v = X.var(-1, unbiased=False, keepdim=True)
                    return (X - m) / (v + _eps).sqrt()
                gu_parts.append((B_gu_ * _xhat(A_gu_)).sum(1))
                if mod.bias is not None:
                    gu_parts.append(B_gu_.sum(1))

    if not gu_parts:
        return torch.zeros(B_gu)
    G_gu = torch.cat(gu_parts, dim=1)   # [B_gu, D] — raw, un-normalised
    return G_gu.norm(dim=1).cpu()        # [B_gu]


# ---------------------------------------------------------------------------
# Anti-guiding batch: aggregate gradient direction
# ---------------------------------------------------------------------------

@torch.no_grad()
def _layer_aggregate_vectors(caches: dict, B: int, n_vars: int) -> dict:
    """For a forward+backward pass over a standalone batch of size B (not
    concatenated with anything else), sum every scored layer's per-sample
    gradient representation across the batch — i.e. the single vector that
    represents "the sum of this batch's gradients," per layer.

    Returns {id(module): {'weight': [D] tensor or None, 'bias': [K] tensor or None}}.
    Keyed by id(module) so it can be matched up against a *different* forward
    pass's caches over the same live model (ids of the same submodules are
    stable across forward calls within one training step).
    """
    agg: dict = {}

    for cache in caches.values():
        mod     = cache.module
        b_by_ci = {ci: B_ for ci, B_ in cache.B_pairs}
        w_sum = None
        b_sum = None

        for ci, A in enumerate(cache.A_list):
            if A is None:
                continue
            Bt = b_by_ci.get(ci)
            if Bt is None:
                continue
            A_n, ok_a = _to_bth(A, B, n_vars)
            B_n, ok_b = _to_bth(Bt, B, n_vars)
            if not (ok_a and ok_b):
                continue

            A_f = A_n.float()
            B_f = B_n.float()

            if isinstance(mod, nn.Linear):
                C = torch.einsum('bth,btk->bhk', A_f, B_f).reshape(B, -1)   # [B, D]
                w_sum = C.sum(0) if w_sum is None else w_sum + C.sum(0)
                if mod.bias is not None:
                    bterm = B_f.sum(1)                                      # [B, K]
                    b_sum = bterm.sum(0) if b_sum is None else b_sum + bterm.sum(0)
            elif isinstance(mod, nn.LayerNorm):
                def _xhat(X, _eps=mod.eps):
                    m = X.mean(-1, keepdim=True)
                    v = X.var(-1, unbiased=False, keepdim=True)
                    return (X - m) / (v + _eps).sqrt()
                G = (B_f * _xhat(A_f)).sum(1)                                # [B, H]
                w_sum = G.sum(0) if w_sum is None else w_sum + G.sum(0)
                if mod.bias is not None:
                    bterm = B_f.sum(1)
                    b_sum = bterm.sum(0) if b_sum is None else b_sum + bterm.sum(0)
            else:
                continue

        if w_sum is not None or b_sum is not None:
            agg[id(mod)] = {'weight': w_sum, 'bias': b_sum}

    return agg


def _compute_anti_guide_aggregate(model, anti_batch, pred_len, device):
    """One forward+backward pass over the anti-guiding batch alone, returning
    its per-layer aggregate gradient direction (see _layer_aggregate_vectors).
    Independent of, and sequenced before, the main train+guide scoring pass.
    """
    was_train = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    bx, by, _, _ = anti_batch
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

    agg = _layer_aggregate_vectors(caches, B, n_vars)

    if was_train:
        model.train()
    return agg


def _agg_norm(anti_agg: dict) -> float:
    """||sum_k grad(anti_guide_k)|| across all layers, as a plain float."""
    total = 0.0
    for v in anti_agg.values():
        if v['weight'] is not None:
            total += float(v['weight'].double().pow(2).sum())
        if v['bias'] is not None:
            total += float(v['bias'].double().pow(2).sum())
    return max(total, 1e-12) ** 0.5


# ---------------------------------------------------------------------------
# Scoring: raw S matrix (train x guide) + each guide sample's alignment with
# the anti-guiding direction, in one pass over the same caches
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_scores_and_alignment(caches: dict, B_tr: int, B_gu: int, n_vars: int,
                                   anti_agg: dict | None, anti_norm: float):
    """Same per-layer construction as train_greats._compute_scores, but also
    accumulates each guide sample's (unnormalized) dot product against the
    anti-guiding aggregate direction, then normalizes it into a cosine
    similarity using each side's own gradient norm.

    A module invoked more than once per forward pass (e.g. a shared weight)
    has its per-sample gradient equal to the *sum* of its per-call
    contributions — not a separate term per call. So for each module, every
    valid call's contribution is summed into one vector per sample *before*
    anything is squared or dotted (S_l, the guide-side squared norm, and the
    anti-guide alignment all derive from that same summed vector). Mixing
    "sum-then-square" with "square-then-sum" across calls would make the
    numerator and denominator describe different vectors and could push the
    result outside [-1, 1] — not an issue for any module in this codebase's
    model (every Linear/LayerNorm has at most one non-excluded call per
    forward pass), but this keeps the computation correct in general.

    Returns (S, align) where S is [B_tr, B_gu] (raw GREATS scores, unchanged)
    and align is [B_gu] cosine alignment with the anti-guide direction, or
    None if anti_agg is None/empty.
    """
    B_total = B_tr + B_gu
    S:      torch.Tensor | None = None
    gu_sq:  torch.Tensor | None = None
    align:  torch.Tensor | None = None

    for cache in caches.values():
        mod = cache.module
        if not isinstance(mod, (nn.Linear, nn.LayerNorm)):
            continue
        b_by_ci: dict = {ci: B for ci, B in cache.B_pairs}

        # Sum every valid call's contribution into one vector per sample first.
        w_tr_sum = w_gu_sum = b_tr_sum = b_gu_sum = None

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
            else:
                def _xhat(X, _eps=mod.eps):
                    m = X.mean(-1, keepdim=True)
                    v = X.var(-1, unbiased=False, keepdim=True)
                    return (X - m) / (v + _eps).sqrt()
                C_tr = (B_tr_ * _xhat(A_tr)).sum(1)
                C_gu = (B_gu_ * _xhat(A_gu)).sum(1)

            w_tr_sum = C_tr if w_tr_sum is None else w_tr_sum + C_tr
            w_gu_sum = C_gu if w_gu_sum is None else w_gu_sum + C_gu

            if mod.bias is not None:
                b_tr = B_tr_.sum(1)
                b_gu = B_gu_.sum(1)
                b_tr_sum = b_tr if b_tr_sum is None else b_tr_sum + b_tr
                b_gu_sum = b_gu if b_gu_sum is None else b_gu_sum + b_gu

        if w_tr_sum is None:
            continue   # no valid (non-parameter-input) call for this module

        S_l     = w_tr_sum @ w_gu_sum.T
        gu_l_sq = w_gu_sum.pow(2).sum(1)
        if b_tr_sum is not None:
            S_l     = S_l + b_tr_sum @ b_gu_sum.T
            gu_l_sq = gu_l_sq + b_gu_sum.pow(2).sum(1)

        S     = S_l if S is None else S + S_l
        gu_sq = gu_l_sq if gu_sq is None else gu_sq + gu_l_sq

        anti_w = anti_agg.get(id(mod), {}).get('weight') if anti_agg else None
        anti_b = anti_agg.get(id(mod), {}).get('bias')   if anti_agg else None
        if anti_w is not None:
            a_l = w_gu_sum.to(anti_w.dtype) @ anti_w
            if anti_b is not None and b_gu_sum is not None:
                a_l = a_l + b_gu_sum.to(anti_b.dtype) @ anti_b
            align = a_l if align is None else align + a_l

    if align is not None:
        gu_norm = gu_sq.clamp_min(1e-12).sqrt()
        align   = align / (gu_norm * max(anti_norm, 1e-12))   # cosine, in [-1, 1]

    return S, align


# ---------------------------------------------------------------------------
# Selection — same as train_greats_reuseguide_savematrix, but row_scores are
# reweighted by each guide sample's anti-guide alignment
# ---------------------------------------------------------------------------

def select_and_return_s(
    model, train_batch, guide_batch, pred_len, device, selection_ratio,
    anti_agg=None, anti_norm=0.0, anti_guide_strength=1.0,
):
    """Like train_greats_savematrix.select_and_return_s, but each guide
    sample's contribution to row_scores is scaled down the more it aligns
    with the anti-guiding batch's aggregate gradient direction:

        weight_j = 1 / (1 + anti_guide_strength * relu(alignment_j))
        row_scores[i] = mean_j( weight_j * S[i, j] )

    anti_agg=None (or empty) reproduces plain, unweighted GREATS exactly
    (weight_j == 1 for all j).
    """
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

    # Per-guide-sample MSE loss (pre-update, i.e. before this step's optimizer.step())
    with torch.no_grad():
        out_gu  = out_all[B_tr:].detach()
        tgt_gu  = tgt_all[B_tr:].detach()
        guide_losses = ((out_gu - tgt_gu) ** 2).mean(dim=(1, 2))   # [B_gu]

    guide_grad_norms = _guide_raw_grad_norms(caches, B_tr, B_gu, n_vars)

    S, guide_alignment = _compute_scores_and_alignment(
        caches, B_tr, B_gu, n_vars, anti_agg, anti_norm)

    if S is None:
        sel_idx         = torch.arange(B_tr, device=device)
        row_scores       = torch.zeros(B_tr, device=device)
        guide_weight     = None
    else:
        if guide_alignment is not None:
            guide_weight = 1.0 / (1.0 + anti_guide_strength * guide_alignment.clamp_min(0.0))
        else:
            guide_weight = torch.ones(B_gu, device=S.device)

        k          = max(1, min(int(round(selection_ratio * B_tr)), B_tr))
        row_scores = (S * guide_weight.unsqueeze(0)).mean(dim=1)
        sel_idx    = torch.topk(row_scores, k=k, largest=True).indices

    if was_train:
        model.train()

    def _sel(t):
        return t[sel_idx.cpu()] if isinstance(t, torch.Tensor) else t

    selected_batch = (_sel(bx_tr.cpu()), _sel(by_tr.cpu()), _sel(bxm_tr), _sel(bym_tr))
    return (sel_idx, selected_batch, S, row_scores, guide_losses, guide_grad_norms,
            guide_alignment, guide_weight)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(description='CATS — GREATS with guiding-batch reuse tracing + anti-guiding weighting')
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
    p.add_argument('--greats_pause',      type=int,   default=0,
                   help='Steps to skip between GREATS applications, after greats_start_step. '
                        '0 = every step, 1 = every other step, 2 = every third step, etc.')
    p.add_argument('--guide_reuse_steps', type=int,   default=1,
                   help='Number of consecutive GREATS-active steps to reuse the same guiding '
                        'batch before drawing a new one (default: 1 = fresh batch every active '
                        'step). Only active steps count toward this.')
    p.add_argument('--guiding_fixed',     action='store_true')
    p.add_argument('--guiding_from_end',  action='store_true')
    p.add_argument('--guiding_random',    action='store_true',
                   help='Draw a fresh random guiding_size batch each time a new batch is drawn, '
                        'instead of cycling through it sequentially. Ignored if --guiding_fixed is set.')
    p.add_argument('--no_anti_guide',     action='store_true',
                   help='Disable the anti-guiding mechanism entirely (guide_weight == 1 always). '
                        'Reproduces train_greats_reuseguide_savematrix.py exactly, for A/B comparison.')
    p.add_argument('--anti_guide_max_size', type=int, default=64,
                   help='Cap on the anti-guiding batch size (default: 64). One sample is added per '
                        'completed reuse window; once full, the current highest-loss anti-guiding '
                        'sample (under the current model) is evicted to make room, not the oldest.')
    p.add_argument('--anti_guide_strength', type=float, default=1.0,
                   help='Strength of the anti-guide penalty: weight_j = 1 / (1 + strength * '
                        'relu(alignment_j)). Higher = more aggressive down-weighting of guide '
                        'samples that align with the anti-guiding direction (default: 1.0).')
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
                   help='Save S matrix every this many global steps (default: 100)')
    p.add_argument('--no_step_ckpts', action='store_true',
                   help='Skip saving the reuse-window-aligned checkpoints '
                        '(<checkpoints>/step_ckpts/step_<N>.pth).')
    return p.parse_args()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def _extract_sample(batch, idx):
    """Pull sample `idx` out of a (bx, by, bxm, bym) batch as its own
    batch-of-1, cloned so it survives independently of the original batch."""
    bx, by, bxm, bym = batch
    return (bx[idx:idx + 1].clone(), by[idx:idx + 1].clone(),
            bxm[idx:idx + 1].clone(), bym[idx:idx + 1].clone())


def _concat_samples(samples: list):
    """Concatenate a list of single-sample (bx, by, bxm, bym) tuples into one
    batch of the same shape _GuidingPool.sample() would produce."""
    return tuple(torch.cat(t, dim=0) for t in zip(*samples))


def train(args):
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    anti_guide_enabled = not args.no_anti_guide

    print('Loading training data ...', flush=True)
    train_ds, train_loader = _data_provider(args, 'train')
    print(f'  train samples : {len(train_ds):,}  ({len(train_loader)} batches)', flush=True)

    print('Building model ...', flush=True)
    model = build_model(args, train_ds.enc_in).to(device)
    print(f'  enc_in={train_ds.enc_in}  device={device}', flush=True)
    print(f'  guiding_size={args.guiding_size}  guide_reuse_steps={args.guide_reuse_steps}  '
          f'anti_guide={"on" if anti_guide_enabled else "off"}'
          + (f'  anti_guide_max_size={args.anti_guide_max_size}  '
             f'anti_guide_strength={args.anti_guide_strength}' if anti_guide_enabled else ''),
          flush=True)

    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = OneCycleLR(optimizer, max_lr=args.learning_rate,
                           steps_per_epoch=len(train_loader),
                           epochs=args.train_epochs)

    guiding_pool = _GuidingPool(args)

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    trace_dir = os.path.join(args.checkpoints, 'guide_traces')
    os.makedirs(trace_dir, exist_ok=True)

    step_ckpt_dir = os.path.join(args.checkpoints, 'step_ckpts')
    if not args.no_step_ckpts:
        os.makedirs(step_ckpt_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(step_ckpt_dir, 'step_000000.pth'))

    tee         = _Tee(os.path.join(args.checkpoints, 'log.txt'))
    log_every   = max(1, len(train_loader) // 100)
    global_step = 0
    records     = []
    steps_since_log  = 0
    active_since_log = 0

    # Guiding-batch reuse-window state
    current_guide_batch   = None
    current_guide_indices = None
    baseline_loss         = None
    window_steps          = []
    window_start_step     = None
    steps_on_batch        = 0
    batch_id              = 0
    n_traces_saved        = 0

    # Anti-guiding batch state (a list of single-sample (bx,by,bxm,bym) tuples)
    anti_guide_samples: list = []
    anti_guide_indices: list = []
    anti_added_this_window   = None   # (dataset_index, delta) once this window's pick is known

    def _flush_window(complete: bool):
        nonlocal n_traces_saved
        if not window_steps:
            return
        end_step = window_steps[-1]['global_step']
        trace = {
            'batch_id':          batch_id,
            'guide_indices':     current_guide_indices,
            'start_global_step': window_start_step,
            'end_global_step':   end_step,
            'guide_reuse_steps': args.guide_reuse_steps,
            'complete':          complete,
            'baseline_loss':     baseline_loss,
            'steps':             window_steps,
            'anti_guide_added_index': anti_added_this_window[0] if anti_added_this_window else None,
            'anti_guide_delta':       anti_added_this_window[1] if anti_added_this_window else None,
            'anti_guide_size_after':  len(anti_guide_samples),
        }
        trace_path = os.path.join(
            trace_dir, f'trace_batch{batch_id:04d}_step{end_step:06d}.json')
        with open(trace_path, 'w') as f:
            json.dump(trace, f)
        n_traces_saved += 1

        if not args.no_step_ckpts:
            torch.save(model.state_dict(), os.path.join(step_ckpt_dir, f'step_{end_step:06d}.pth'))

    def _add_anti_guide_sample():
        """Pick this (just-completed) window's most-improved sample (baseline
        loss minus its loss at window end, maximized) and add it to the
        anti-guiding batch.

        Once the anti-guiding batch is at its size cap, the new sample
        doesn't evict the oldest entry (FIFO) — instead, every current
        anti-guiding sample's loss is recomputed under the *current* model,
        and whichever one now has the largest loss is evicted. That sample
        has drifted away from "already easy" (loss is no longer low), so it's
        the weakest member of the anti-guiding batch's "already mastered"
        collection — evicting it (rather than whichever happens to be
        oldest) keeps the batch curated to samples that are still actually
        easy for the model, which is what the anti-guide direction is
        supposed to represent.
        """
        nonlocal anti_added_this_window
        deltas = [b - f for b, f in zip(baseline_loss, window_steps[-1]['guide_losses'])]
        pick   = int(np.argmax(deltas))
        new_sample = _extract_sample(current_guide_batch, pick)
        new_index  = current_guide_indices[pick]

        if len(anti_guide_samples) >= args.anti_guide_max_size:
            cur_losses = _per_sample_loss(
                model, _concat_samples(anti_guide_samples), args.pred_len, device).tolist()
            evict_pos = int(np.argmax(cur_losses))
            anti_guide_samples.pop(evict_pos)
            anti_guide_indices.pop(evict_pos)

        anti_guide_samples.append(new_sample)
        anti_guide_indices.append(new_index)
        anti_added_this_window = (new_index, float(deltas[pick]))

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
                guide_alignment  = None
                guide_weight     = None
                if greats_active:
                    if current_guide_batch is None:
                        current_guide_batch   = guiding_pool.sample()
                        current_guide_indices = list(guiding_pool.last_indices)
                        batch_id      += 1
                        steps_on_batch = 0
                        window_steps   = []
                        baseline_loss  = None
                        anti_added_this_window = None

                    anti_agg  = None
                    anti_norm = 0.0
                    if anti_guide_enabled and anti_guide_samples:
                        anti_batch = _concat_samples(anti_guide_samples)
                        anti_agg   = _compute_anti_guide_aggregate(model, anti_batch, args.pred_len, device)
                        anti_norm  = _agg_norm(anti_agg)

                    (sel_idx, train_batch, S_matrix, row_scores, guide_losses, guide_grad_norms,
                     guide_alignment, guide_weight) = select_and_return_s(
                        model, train_batch, current_guide_batch,
                        pred_len            = args.pred_len,
                        device              = device,
                        selection_ratio     = args.selection_ratio,
                        anti_agg            = anti_agg,
                        anti_norm           = anti_norm,
                        anti_guide_strength = args.anti_guide_strength,
                    )
                    if baseline_loss is None:
                        baseline_loss = guide_losses.detach().cpu().tolist()

                optimizer.zero_grad()
                loss = training_step(model, train_batch, device, args)
                loss.backward()
                optimizer.step()
                scheduler.step()
                epoch_losses.append(loss.item())
                global_step += 1

                if greats_active:
                    # Recompute the SAME guiding batch's loss under the model we
                    # just updated — this is the per-step trace point.
                    post_loss = _per_sample_loss(
                        model, current_guide_batch, args.pred_len, device).tolist()
                    steps_on_batch += 1
                    if not window_steps:
                        window_start_step = global_step
                    window_steps.append({
                        'global_step':    global_step,
                        'step_in_window': steps_on_batch,
                        'guide_losses':   post_loss,
                    })

                    if steps_on_batch >= args.guide_reuse_steps:
                        if anti_guide_enabled:
                            _add_anti_guide_sample()
                        _flush_window(complete=True)
                        current_guide_batch = None   # next active step draws a fresh one

                # Save S matrix + guide stats at requested interval
                if greats_active and S_matrix is not None and global_step % args.save_s_every == 0:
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
                        'guide_alignment':  guide_alignment.cpu().tolist() if guide_alignment is not None else None,
                        'guide_weight':     guide_weight.cpu().tolist() if guide_weight is not None else None,
                    })

                steps_since_log  += 1
                active_since_log += int(greats_active)
                if step % log_every == 0 or step == len(train_loader):
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  [GREATS {active_since_log}/{steps_since_log} on]'
                          f'  [anti-guide size={len(anti_guide_samples)}]',
                          flush=True)
                    steps_since_log  = 0
                    active_since_log = 0

            ckpt_path = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)
            print(f'Epoch {epoch}/{args.train_epochs}  train={np.mean(epoch_losses):.4f}'
                  f'  -> {ckpt_path}', flush=True)

        # Flush a final, partial trailing window (if training stopped mid-window;
        # a window that already completed normally reset current_guide_batch to
        # None, so this correctly skips re-writing it).
        if current_guide_batch is not None and window_steps:
            if anti_guide_enabled:
                _add_anti_guide_sample()
            _flush_window(complete=False)

        print('Done.', flush=True)
    finally:
        tee.close()

    # Write S-matrix log
    log_path = os.path.join(args.checkpoints, 's_matrix.json')
    with open(log_path, 'w') as f:
        json.dump({'config': vars(args), 'records': records}, f)
    print(f'S-matrix log saved → {log_path}  ({len(records)} snapshots)', flush=True)
    print(f'Guide-reuse traces saved → {trace_dir}  ({n_traces_saved} windows)', flush=True)
    if not args.no_step_ckpts:
        print(f'Window-aligned checkpoints saved → {step_ckpt_dir}  '
              f'({n_traces_saved + 1} files, incl. step_000000.pth)', flush=True)
    if anti_guide_enabled:
        print(f'Final anti-guiding batch: {len(anti_guide_samples)} samples, '
              f'dataset indices {anti_guide_indices}', flush=True)

    return model


if __name__ == '__main__':
    train(build_args())
