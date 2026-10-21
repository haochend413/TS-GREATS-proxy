#!/usr/bin/env python3
"""B1 — Adam-preconditioned GREATS scoring.

RESEARCH_IDEAS.md §B1 (rank 1, "port / defensive — now urgent").

The problem
-----------
GREATS scores a candidate window by the raw gradient inner product
``<g_i, g_val>``.  That is the correct first-order influence *only if the
optimizer takes the step ``Δθ = -η g``* — i.e. plain SGD.  We train with
Adam + OneCycleLR, whose step is

    Δθ = -η · m̂ / (√v̂ + ε)     with   m̂ = m/(1-β₁ˢ),  v̂ = v/(1-β₂ˢ)

so the *actual* one-step change in validation loss caused by including
sample i is

    ΔL_val ≈ -<g_val, Δθ_i> ≈ η · <g_val, a ⊙ g_i> = η · <a ⊙ g_val, g_i>

with the diagonal preconditioner

    a = 1 / ( (1-β₁ˢ) · ( √(v/(1-β₂ˢ)) + ε ) )                    (tier 1 of §B1)

Three papers ([03] OPUS, [15] Influence Distillation, [19] Faithful TDA) call
the raw-gradient version a geometry error; [19] measures the fix at +10% to
+500% Spearman ρ against a retraining oracle, and shows the mismatch share
*grows* as η falls — i.e. worst in exactly the online-selection regime here.

What this script does
---------------------
Implements tiers 1–2 of §B1 (they yield the same object: a frozen diagonal
preconditioner read out of the live Adam state).  The preconditioner is folded
into the ghost inner product *without ever materialising a per-sample
gradient*: for a Linear layer the per-sample weight gradient is the outer
product ``C_b = Σ_t A_b,t ⊗ B_b,t``, so

    <a ⊙ g_i, g_j> = Σ_{h,k} a[h,k] · C_i[h,k] · C_j[h,k]
                   = ( C_i ⊙ a ) · C_j

which is one extra elementwise multiply on the already-computed [B, d_in·d_out]
matrix.  Cost is negligible; memory is unchanged.

``--precond_power p`` controls how many factors of ``a`` enter:

    p = 0   raw GREATS (exactly reproduces train_greats.py)
    p = 1   Adam influence,  <g_i, diag(a) g_val>            ← the derivation above
    p = 2   symmetric whitening, <a^½⊙g_i, a^½⊙g_val> scaled — treats `a` as a
            metric on both sides (this is what [15]'s "row scaling" does when
            both the train and validation gradients are scaled before use)

Free diagnostic
---------------
Every scoring step also computes the *raw* score vector and logs
``cos(score_raw, score_adam)`` together with the current OneCycleLR learning
rate.  §B1's falsifiable prediction is that the disagreement is largest in the
middle of training (where OneCycle puts η at its peak) — plot the logged
``precond_cos`` against ``lr`` / ``global_step`` from ``loss_log.json`` to test
the U-shape.  ``--precond_mode none`` gives the A/B baseline arm.

Usage
-----
    # main arm: frozen preconditioner snapshotted when GREATS turns on
    python train_greats_B1.py --data ETTh1 --greats_data ETTh1 \
        --greats_start_step 100 --selection_ratio 0.5 \
        --precond_mode frozen --precond_power 1

    # re-snapshot every 200 steps (tracks the drifting Adam state)
    python train_greats_B1.py ... --precond_mode frozen --precond_refresh 200

    # tier-2 variant: read the preconditioner fresh at every scoring step
    python train_greats_B1.py ... --precond_mode live

    # baseline arm (identical code path, no preconditioning)
    python train_greats_B1.py ... --precond_mode none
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

from train_greats import (
    _data_provider,
    _to_bth,
    _register_scoring_hooks,
    _compute_s_tr_tr,
    _greedy_diverse_topk,
    _GuidingPool,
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
# Adam diagonal preconditioner
# ---------------------------------------------------------------------------

class _AdamPreconditioner:
    """Diagonal Adam preconditioner ``a`` read out of the live optimizer state.

        a = 1 / ( (1 - β₁ˢ) · ( √(v / (1 - β₂ˢ)) + ε ) )

    so that ``Δθ ≈ -η · a ⊙ g`` for the current Adam state (m is replaced by g,
    which is the standard one-step-lookahead approximation of [03]/[15]).

    Modes:
      none    — disabled; `get()` always returns (None, None) and callers fall
                back to raw gradient inner products.
      frozen  — snapshot once at `freeze_step` and reuse (optionally
                re-snapshotted every `refresh` steps).  This is the discipline
                [15] recommends: the scoring metric must not move while scores
                are being compared across steps.
      live    — recompute at every scoring step from the current state.

    `normalize=True` rescales `a` to unit mean over all preconditioned entries.
    This is a global scalar on every score, so it cannot change a top-k
    ordering; it exists so that score magnitudes stay comparable to the raw
    ones and `--diversity_weight` keeps its meaning across arms.
    """

    def __init__(self, mode: str = 'frozen', power: float = 1.0,
                 normalize: bool = True, freeze_step: int = 0, refresh: int = 0):
        self.mode        = mode
        self.power       = float(power)
        self.normalize   = normalize
        self.freeze_step = int(freeze_step)
        self.refresh     = int(refresh)

        self._a          = {}     # id(param) -> a tensor (same shape as param)
        self._snapped_at = None   # global_step of the last snapshot
        self.n_params    = 0

    # -- construction --------------------------------------------------------

    @torch.no_grad()
    def _build(self, optimizer) -> dict:
        a_map, total, wsum = {}, 0, 0.0
        for group in optimizer.param_groups:
            b1, b2 = group['betas']
            eps    = group['eps']
            for p in group['params']:
                st = optimizer.state.get(p, None)
                if not st or 'exp_avg_sq' not in st:
                    continue                      # Adam has not stepped yet
                s = st['step']
                s = float(s.item()) if torch.is_tensor(s) else float(s)
                if s < 1:
                    continue
                v_hat = st['exp_avg_sq'] / (1.0 - b2 ** s)
                a     = 1.0 / ((1.0 - b1 ** s) * (v_hat.sqrt() + eps))
                a_map[id(p)] = a
                total += a.numel()
                wsum  += float(a.sum().item())

        if self.normalize and total > 0 and wsum > 0:
            mean = wsum / total
            for k in a_map:
                a_map[k] = a_map[k] / mean

        self.n_params = total
        return a_map

    @torch.no_grad()
    def maybe_update(self, optimizer, global_step: int) -> bool:
        """Refresh the cached preconditioner if the mode/schedule calls for it.

        Returns True when a (re)snapshot happened this step.
        """
        if self.mode == 'none':
            return False
        if self.mode == 'live':
            self._a = self._build(optimizer)
            self._snapped_at = global_step
            return True

        # frozen
        if global_step < self.freeze_step:
            return False
        due = (self._snapped_at is None) or (
            self.refresh > 0 and global_step - self._snapped_at >= self.refresh)
        if not due:
            return False
        a = self._build(optimizer)
        if not a:
            return False                          # optimizer state not ready yet
        self._a, self._snapped_at = a, global_step
        return True

    # -- lookup --------------------------------------------------------------

    @property
    def active(self) -> bool:
        return self.mode != 'none' and self.power != 0.0 and bool(self._a)

    def get(self, module: nn.Module):
        """Return (a_weight, a_bias) for a scored module, either possibly None."""
        if not self.active:
            return None, None
        w = getattr(module, 'weight', None)
        b = getattr(module, 'bias',   None)
        a_w = self._a.get(id(w)) if w is not None else None
        a_b = self._a.get(id(b)) if b is not None else None
        if a_w is not None and self.power != 1.0:
            a_w = a_w ** self.power
        if a_b is not None and self.power != 1.0:
            a_b = a_b ** self.power
        return a_w, a_b


# ---------------------------------------------------------------------------
# Preconditioned score computation
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_scores_precond(
    caches:  dict,
    B_tr:    int,
    B_gu:    int,
    n_vars:  int,
    precond: _AdamPreconditioner,
    want_raw: bool = True,
):
    """GREATS scores with a diagonal metric folded into the inner product.

    Mirrors train_greats._compute_scores exactly, except each per-layer inner
    product ``Σ_{h,k} C_tr[h,k]·C_gu[h,k]`` becomes ``Σ_{h,k} a[h,k]·C_tr·C_gu``.

    Returns (S_precond [B_tr, B_gu], S_raw [B_tr, B_gu] or None).  S_raw is the
    unmodified GREATS score, kept for the cos(raw, adam) diagnostic.
    """
    B_total = B_tr + B_gu
    S_p: torch.Tensor | None = None
    S_r: torch.Tensor | None = None

    for cache in caches.values():
        mod     = cache.module
        b_by_ci = {ci: B for ci, B in cache.B_pairs}
        a_w, a_b = precond.get(mod)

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
                # C[b] = Σ_t A[b,t,:] ⊗ B[b,t,:]  ->  [B, d_in, d_out] = (dL/dW)ᵀ
                C_tr = torch.einsum('bth,btk->bhk', A_tr, B_tr_)
                C_gu = torch.einsum('bth,btk->bhk', A_gu, B_gu_)
                Cf_tr, Cf_gu = C_tr.reshape(B_tr, -1), C_gu.reshape(B_gu, -1)

                if want_raw:
                    R_l = Cf_tr @ Cf_gu.T
                    if mod.bias is not None:
                        R_l = R_l + B_tr_.sum(1) @ B_gu_.sum(1).T
                    S_r = R_l if S_r is None else (S_r + R_l)

                if a_w is not None:
                    # weight is [d_out, d_in]; C is [d_in, d_out] -> transpose a
                    aw = a_w.t().reshape(-1).to(Cf_tr.dtype)
                    P_l = (Cf_tr * aw) @ Cf_gu.T
                else:
                    P_l = Cf_tr @ Cf_gu.T

                if mod.bias is not None:
                    Btr_s, Bgu_s = B_tr_.sum(1), B_gu_.sum(1)
                    if a_b is not None:
                        P_l = P_l + (Btr_s * a_b.to(Btr_s.dtype)) @ Bgu_s.T
                    else:
                        P_l = P_l + Btr_s @ Bgu_s.T

            elif isinstance(mod, nn.LayerNorm):
                def _xhat(X):
                    m = X.mean(-1, keepdim=True)
                    v = X.var(-1, unbiased=False, keepdim=True)
                    return (X - m) / (v + mod.eps).sqrt()

                G_tr = (B_tr_ * _xhat(A_tr)).sum(1)     # [B, H] = dL/dγ
                G_gu = (B_gu_ * _xhat(A_gu)).sum(1)

                if want_raw:
                    R_l = G_tr @ G_gu.T
                    if mod.bias is not None:
                        R_l = R_l + B_tr_.sum(1) @ B_gu_.sum(1).T
                    S_r = R_l if S_r is None else (S_r + R_l)

                if a_w is not None:
                    P_l = (G_tr * a_w.to(G_tr.dtype)) @ G_gu.T
                else:
                    P_l = G_tr @ G_gu.T

                if mod.bias is not None:
                    Btr_s, Bgu_s = B_tr_.sum(1), B_gu_.sum(1)
                    if a_b is not None:
                        P_l = P_l + (Btr_s * a_b.to(Btr_s.dtype)) @ Bgu_s.T
                    else:
                        P_l = P_l + Btr_s @ Bgu_s.T
            else:
                continue

            S_p = P_l if S_p is None else (S_p + P_l)

    return S_p, S_r


def _cos(u: torch.Tensor, v: torch.Tensor) -> float:
    nu, nv = u.norm(), v.norm()
    if nu == 0 or nv == 0:
        return float('nan')
    return float((u @ v / (nu * nv)).item())


# ---------------------------------------------------------------------------
# Selection entry point
# ---------------------------------------------------------------------------

def select_by_ghost_precond(
    model:            nn.Module,
    train_batch:      tuple,
    guide_batch:      tuple,
    pred_len:         int,
    device:           torch.device,
    selection_ratio:  float,
    precond:          _AdamPreconditioner,
    diversity_weight: float = 0.0,
    lr:               float = 1e-4,
    log_cos:          bool  = True,
):
    """1-pass GREATS scoring under the Adam metric.

    Identical in structure to train_greats.select_by_ghost — one forward +
    backward over concat(train, guide), scores read off the cached activations
    — but the inner product is taken in the diagonal Adam geometry.

    Returns (sel_idx, selected_batch, info) where info carries the
    cos(raw, preconditioned) diagnostic and the top-k overlap between the two
    rankings.
    """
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

    want_raw = log_cos and precond.active
    S, S_raw = _compute_scores_precond(caches, B_tr, B_gu, n_vars,
                                       precond, want_raw=want_raw)

    k    = max(1, min(int(round(selection_ratio * B_tr)), B_tr))
    info = {'precond_active': bool(precond.active), 'k': k}

    if S is None:
        sel_idx = torch.arange(B_tr, device=device)
    else:
        row_scores = S.mean(dim=1)

        if want_raw and S_raw is not None:
            raw_rows = S_raw.mean(dim=1)
            info['precond_cos'] = _cos(row_scores, raw_rows)
            top_p = set(torch.topk(row_scores, k=k).indices.tolist())
            top_r = set(torch.topk(raw_rows,   k=k).indices.tolist())
            info['topk_overlap'] = len(top_p & top_r) / float(k)

        if diversity_weight > 0.0:
            S_tr_tr = _compute_s_tr_tr(caches, B_tr, B_gu, n_vars)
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
    return sel_idx, selected_batch, info


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(
        description='CATS — GREATS with Adam-preconditioned scoring (idea B1)')
    # Data
    p.add_argument('--data',        type=str, nargs='+', default=['ETTh1'])
    p.add_argument('--greats_data', type=str, nargs='+', default=['ETTh1'])
    p.add_argument('--features',    type=str,   default='M')
    p.add_argument('--target',      type=str,   default='OT')
    p.add_argument('--seq_len',     type=int,   default=96)
    p.add_argument('--label_len',   type=int,   default=48)
    p.add_argument('--pred_len',    type=int,   default=96)
    p.add_argument('--batch_size',  type=int,   default=32)
    p.add_argument('--num_workers', type=int,   default=0)
    p.add_argument('--cache_dir',    type=str,  default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--dataset_path', type=str,  default=None)
    p.add_argument('--univariate',      action='store_true')
    p.add_argument('--channels',        type=int, nargs='+', default=None)
    p.add_argument('--downsample',      type=float, default=None)
    p.add_argument('--downsample_seed', type=int,   default=42)
    p.add_argument('--random',          action='store_true')
    p.add_argument('--select_ratio',    type=float, default=None)
    # GREATS
    p.add_argument('--guiding_size',      type=int,   default=8)
    p.add_argument('--selection_ratio',   type=float, default=0.5)
    p.add_argument('--greats_start_step', type=int,   default=0)
    p.add_argument('--greats_pause',      type=int,   default=0)
    p.add_argument('--diversity_weight',  type=float, default=0.0)
    p.add_argument('--guiding_fixed',     action='store_true')
    p.add_argument('--guiding_from_end',  action='store_true')
    p.add_argument('--guiding_random',    action='store_true')
    # --- B1: Adam preconditioning ---
    p.add_argument('--precond_mode', type=str, default='frozen',
                   choices=['none', 'frozen', 'live'],
                   help="none   = raw GREATS (baseline arm, reproduces train_greats.py); "
                        "frozen = snapshot the Adam state once at --precond_freeze_step "
                        "(optionally re-snapshotted every --precond_refresh steps); "
                        "live   = rebuild the preconditioner at every scoring step.")
    p.add_argument('--precond_power', type=float, default=1.0,
                   help='Number of factors of the preconditioner a in the inner product. '
                        '0 = raw, 1 = Adam influence <g_i, diag(a) g_val> (default), '
                        '2 = both sides scaled ([15]-style row scaling of train and val).')
    p.add_argument('--precond_freeze_step', type=int, default=None,
                   help='Step at which to snapshot the frozen preconditioner. '
                        'Default: --greats_start_step (i.e. as soon as scoring begins).')
    p.add_argument('--precond_refresh', type=int, default=0,
                   help='Re-snapshot the frozen preconditioner every N steps '
                        '(0 = never; the metric stays fixed for the whole run).')
    p.add_argument('--precond_no_normalize', action='store_true',
                   help='Do not rescale a to unit mean. Ordering is unaffected either '
                        'way; normalization only keeps score magnitudes (and hence the '
                        'meaning of --diversity_weight) comparable to the raw arm.')
    p.add_argument('--no_precond_cos', action='store_true',
                   help='Skip the cos(score_raw, score_adam) diagnostic (saves one '
                        'matmul per scored layer per step).')
    # Training
    p.add_argument('--train_epochs',  type=int,   default=10)
    p.add_argument('--learning_rate', type=float, default=1e-4)
    p.add_argument('--patience',      type=int,   default=3)
    p.add_argument('--checkpoints',   type=str,   default=os.path.join(MODEL_DIR, 'checkpoints'))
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
    p.add_argument('--gpu', type=int, default=0)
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

    freeze_step = (args.precond_freeze_step if args.precond_freeze_step is not None
                   else args.greats_start_step)
    precond = _AdamPreconditioner(
        mode        = args.precond_mode,
        power       = args.precond_power,
        normalize   = not args.precond_no_normalize,
        freeze_step = freeze_step,
        refresh     = args.precond_refresh,
    )
    print(f'  preconditioner: mode={args.precond_mode}  power={args.precond_power}'
          f'  freeze_step={freeze_step}  refresh={args.precond_refresh or "never"}',
          flush=True)

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f'Config saved → {cfg_path}', flush=True)
    tee = _Tee(os.path.join(args.checkpoints, 'log.txt'))

    global_step  = 0
    log_every    = max(1, len(train_loader) // 100)
    loss_records = []
    steps_since_log, active_since_log = 0, 0
    cos_since_log = []

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, train_batch in enumerate(train_loader, 1):
                greats_active = (
                    global_step >= args.greats_start_step
                    and (global_step - args.greats_start_step) % (args.greats_pause + 1) == 0
                )

                rec = {'global_step': global_step + 1, 'epoch': epoch, 'step': step,
                       'lr': float(scheduler.get_last_lr()[0]),
                       'greats_active': greats_active}

                if greats_active:
                    snapped = precond.maybe_update(optimizer, global_step)
                    if snapped and precond.mode == 'frozen':
                        print(f'  [B1] preconditioner snapshotted at step {global_step}'
                              f'  ({precond.n_params:,} entries)', flush=True)

                    guide_batch = guiding_pool.sample()
                    _, train_batch, info = select_by_ghost_precond(
                        model, train_batch, guide_batch,
                        pred_len         = args.pred_len,
                        device           = device,
                        selection_ratio  = args.selection_ratio,
                        precond          = precond,
                        diversity_weight = args.diversity_weight,
                        lr               = args.learning_rate,   # scales the diversity
                        log_cos          = not args.no_precond_cos,
                    )
                    rec.update(info)
                    if 'precond_cos' in info and not np.isnan(info['precond_cos']):
                        cos_since_log.append(info['precond_cos'])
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
                rec['loss'] = loss_val
                loss_records.append(rec)

                steps_since_log  += 1
                active_since_log += int(greats_active)
                if step % log_every == 0 or step == len(train_loader):
                    cos_str = (f'  cos(raw,adam)={np.mean(cos_since_log):.3f}'
                               if cos_since_log else '')
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  [GREATS {active_since_log}/{steps_since_log} on]{cos_str}',
                          flush=True)
                    steps_since_log, active_since_log = 0, 0
                    cos_since_log = []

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

    return model


if __name__ == '__main__':
    train(build_args())
