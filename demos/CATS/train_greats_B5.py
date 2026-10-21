#!/usr/bin/env python3
"""B5 — Damping *is* a horizon: K-step truncated unrolling as the scoring rule.

RESEARCH_IDEAS.md §B5 (rank 4 for v1, rank 18 for v2 — "the most principled
reformulation of our method available").

The argument
------------
[19] shows attribution error accumulates with the look-ahead horizon K, that
K = 0 is GREATS and K = T−t is offline selection, and that the optimal K grows
as the learning rate shrinks (best K = 5 at η=1e-2, 10 at 1e-3, 25 at 1e-4).

Meanwhile solving ``(H + λI) v = g_val`` is, via the Neumann series

    v = η Σ_{k=0}^{K} (I − η(H + λI))^k g_val  →  (H + λI)⁻¹ g_val   as K → ∞

the K → ∞ end of exactly the axis [19] analyses, and **damping truncates that
series**: the λ term contracts each additional Neumann step by (1 − ηλ), so a
damped solve behaves like an undamped unrolling of effective length

    K_eff ≈ 1 / (η λ)        ⟺        λ_eff ≈ 1 / (η (K+1))

So λ and K are two parameterisations of one knob, and [19]'s law translates to
"optimal λ shrinks as η shrinks" — a *diagonal* ridge in the (λ, η) plane, not
two independent optima.

What this script does
---------------------
Implements **v2** — the explicit K-step unrolling — and gets **v1** (the
λ × η sweep) for free as a special case, because both parameters are exposed
and the implied correspondence is logged every step.

    score_i = <g_i, v_K>,   v_0 = 0,   v_{k+1} = (1 − ηλ) v_k − η H v_k + η g_val

    --unroll_K 0                  v = η·g_val  ⇒ exactly plain GREATS
    --unroll_K 10 --unroll_damping 0     pure horizon parameterisation
    --unroll_K 200 --unroll_damping λ    damping-dominated ⇒ ≈ the (H+λI)⁻¹ solve
    2-D sweep over (--unroll_damping × --learning_rate)  ⇒ §B5 v1

How the curvature is applied without materialising gradients
------------------------------------------------------------
H is the empirical Fisher / Gauss-Newton surrogate over the scoring batch,

    H = (1/N_H) Σ_{j ∈ H-set} g_j g_jᵀ

which lives entirely in the span of the batch gradients.  Writing
``v = Σ_j c_j g_j`` turns the whole recursion into arithmetic on the
coefficient vector c and the **Gram matrix** ``K[i,j] = <g_i, g_j>`` that the
ghost machinery already computes for free:

    H v = Σ_j g_j · [ (1/N_H) (K c)_j ]      ⇒   c ← (1−ηλ)c + η·u − (η/N_H)·K_H c
    score_i = <g_i, v> = (K c)_i

so the entire unrolling is a handful of (B+G)×(B+G) matmuls — no per-sample
gradient is ever stored, and the cost over plain GREATS is one extra
Gram computation per scoring step.

Two numerical points, both logged
---------------------------------
1. **Gradient scale.** The scoring backward takes the *mean* loss over the
   concatenated batch, so each cached row is (1/N_total)·∇ℓ_b.  The Gram is
   rescaled by N_total² so that η in the recursion is the real per-sample
   learning rate and the (λ, η) sweep means what the theory says it means.
   ``--no_gram_rescale`` turns this off.
2. **Stability.** The recursion converges only for η·(λ_max(H) + λ) < 2.  The
   spectrum of H is available exactly and cheaply: the nonzero eigenvalues of
   (1/N_H)·GᵀG equal those of the (B×B) matrix (1/N_H)·K_H.  With
   ``--unroll_auto_eta`` (default on) η is clamped to
   ``safety/(λ_max + λ)`` when needed, and both λ_max and the clamped η are
   written to the log so a sweep can be read in terms of the *effective*
   horizon rather than the requested one.

Logged per scoring step
-----------------------
``lambda_max``, ``eta_eff``, ``eta_clamped``, ``unroll_cos`` (cosine between
the K-step score and the K=0 GREATS score), ``unroll_topk_overlap``,
``horizon_equiv`` = 1/(η_eff·λ) and ``damping_equiv`` = 1/(η_eff·(K+1)) — the
two sides of the B5 correspondence, so the diagonal ridge can be plotted
directly from ``loss_log.json``.

Usage
-----
    # v2: horizon as the hyperparameter
    for K in 0 1 2 5 10 25 50; do
        python train_greats_B5.py --data ETTh1 --greats_data ETTh1 \
            --greats_start_step 100 --selection_ratio 0.5 \
            --unroll_K $K --unroll_damping 0 --checkpoints ckpt/B5_K$K
    done

    # v1: the 2-D damping × learning-rate sweep (predicts a diagonal optimum)
    for lr in 1e-3 1e-4 1e-5; do
      for lam in 1e-1 1e-2 1e-3 1e-4; do
        python train_greats_B5.py ... --learning_rate $lr --unroll_damping $lam \
            --unroll_K 100 --checkpoints ckpt/B5_lr${lr}_lam${lam}
      done
    done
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
# Full Gram matrix over the scoring batch
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_gram(caches: dict, B_total: int, n_vars: int) -> torch.Tensor | None:
    """[B_total, B_total] pairwise per-sample gradient inner products.

    Same per-layer algebra as train_greats._compute_scores / _compute_s_tr_tr,
    but over the whole concatenated batch instead of one block, so the result
    contains the train-train, train-guide and guide-guide blocks at once.  The
    unrolling needs all three.
    """
    K: torch.Tensor | None = None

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

            if isinstance(mod, nn.Linear):
                C   = torch.einsum('bth,btk->bhk', A_n, B_n).reshape(B_total, -1)
                K_l = C @ C.T
                if mod.bias is not None:
                    Bs  = B_n.sum(1)
                    K_l = K_l + Bs @ Bs.T
            elif isinstance(mod, nn.LayerNorm):
                m  = A_n.mean(-1, keepdim=True)
                v  = A_n.var(-1, unbiased=False, keepdim=True)
                xh = (A_n - m) / (v + mod.eps).sqrt()
                G  = (B_n * xh).sum(1)
                K_l = G @ G.T
                if mod.bias is not None:
                    Bs  = B_n.sum(1)
                    K_l = K_l + Bs @ Bs.T
            else:
                continue

            K = K_l if K is None else (K + K_l)

    return K


# ---------------------------------------------------------------------------
# K-step unrolled scoring in coefficient space
# ---------------------------------------------------------------------------

@torch.no_grad()
def _unrolled_scores(
    gram:      torch.Tensor,
    B_tr:      int,
    B_gu:      int,
    K:         int,
    eta:       float,
    damping:   float,
    hessian:   str   = 'train',
    auto_eta:  bool  = True,
    safety:    float = 0.9,
):
    """Score every train row by <g_i, v_K> for the K-step unrolled v.

        v_0     = 0
        v_{k+1} = (1 − η λ) v_k − η H v_k + η ĝ_val
        H       = (1/N_H) Σ_{j∈H-set} g_j g_jᵀ            (empirical Fisher)
        ĝ_val   = mean of the guide rows

    Everything is done on the coefficient vector c with v = Σ_j c_j g_j, so
    only the Gram matrix is ever touched.  K = 0 returns η·<g_i, ĝ_val>, i.e.
    plain GREATS, which is the baseline arm.

    Returns (scores [B_tr], scores_K0 [B_tr], info dict).
    """
    device = gram.device
    N      = B_tr + B_gu
    Kd     = gram.double()
    Kd     = 0.5 * (Kd + Kd.T)                    # symmetrise away fp noise

    # guide-mean indicator: ĝ_val = Σ_j u_j g_j
    u = torch.zeros(N, dtype=torch.float64, device=device)
    u[B_tr:] = 1.0 / max(1, B_gu)

    h_idx = (torch.arange(B_tr, device=device) if hessian == 'train'
             else torch.arange(N, device=device))
    N_H   = max(1, h_idx.numel())
    K_H   = Kd[h_idx]                              # [N_H, N] rows of the Gram

    # Exact spectrum: eig((1/N_H) GᵀG) = eig((1/N_H) G Gᵀ) on the nonzero part.
    lam_max = float(torch.linalg.eigvalsh(K_H[:, h_idx] / N_H).max().clamp(min=0).item())

    eta_eff, clamped = float(eta), False
    if auto_eta:
        bound = safety / max(lam_max + damping, 1e-30)
        if eta_eff > bound:
            eta_eff, clamped = bound, True

    # OneCycleLR anneals to (essentially) zero at the end of training. eta=0
    # would make v identically zero and the ranking arbitrary, so floor it:
    # as eta -> 0 the recursion tends to (K+1)·eta·ĝ_val, i.e. the K=0 ranking,
    # which is the right limit to fall back to.
    floored = eta_eff <= 1e-12
    if floored:
        eta_eff = 1e-12

    c = torch.zeros(N, dtype=torch.float64, device=device)
    diverged = False
    for _ in range(int(K) + 1):
        Hc      = (K_H @ c) / N_H                  # [N_H]
        c_next  = (1.0 - eta_eff * damping) * c + eta_eff * u
        c_next[h_idx] -= eta_eff * Hc
        if not torch.isfinite(c_next).all():
            diverged = True
            break
        c = c_next

    scores    = (Kd @ c)[:B_tr].to(torch.float32)          # <g_i, v_K>
    scores_k0 = (eta_eff * (Kd @ u))[:B_tr].to(torch.float32)  # K = 0 (GREATS)

    if diverged or not torch.isfinite(scores).all():
        scores   = scores_k0
        diverged = True

    info = {
        'lambda_max':      lam_max,
        'eta_eff':         eta_eff,
        'eta_clamped':     bool(clamped),
        'eta_floored':     bool(floored),
        'unroll_diverged': bool(diverged),
        # the two sides of the B5 correspondence: the horizon this damping
        # implies, and the damping this horizon implies
        'horizon_equiv': (1.0 / (eta_eff * damping)) if damping > 0 else None,
        'damping_equiv': 1.0 / (eta_eff * (int(K) + 1)),
    }
    return scores, scores_k0, info


def _cos(u: torch.Tensor, v: torch.Tensor) -> float:
    den = u.norm() * v.norm()
    if den == 0:
        return float('nan')
    return float((u @ v / den).item())


# ---------------------------------------------------------------------------
# Selection entry point
# ---------------------------------------------------------------------------

def select_by_ghost_unrolled(
    model:            nn.Module,
    train_batch:      tuple,
    guide_batch:      tuple,
    pred_len:         int,
    device:           torch.device,
    selection_ratio:  float,
    unroll_K:         int   = 10,
    damping:          float = 0.0,
    eta:              float = 1e-4,
    hessian:          str   = 'train',
    auto_eta:         bool  = True,
    eta_safety:       float = 0.9,
    gram_rescale:     bool  = True,
    diversity_weight: float = 0.0,
    div_lr:           float = 1e-4,
):
    """One forward+backward, then K-step unrolled scoring on the Gram matrix.

    Returns (sel_idx, selected_batch, info).
    """
    was_train = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    bx_tr, by_tr, bxm_tr, bym_tr = train_batch
    bx_gu, by_gu, _,      _      = guide_batch

    B_tr    = bx_tr.shape[0]
    B_gu    = bx_gu.shape[0]
    B_total = B_tr + B_gu
    n_vars  = bx_tr.shape[2]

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

    gram = _compute_gram(caches, B_total, n_vars)
    k    = max(1, min(int(round(selection_ratio * B_tr)), B_tr))
    info = {'k': k, 'unroll_K': int(unroll_K), 'damping': float(damping)}

    if gram is None:
        sel_idx = torch.arange(B_tr, device=device)
    else:
        if gram_rescale:
            # cached rows are (1/B_total)·∇ℓ_b because the backward used the
            # batch-mean loss; undo it so eta is a real per-sample step size.
            gram = gram * float(B_total) ** 2

        row_scores, row_k0, u_info = _unrolled_scores(
            gram, B_tr, B_gu,
            K        = unroll_K,
            eta      = eta,
            damping  = damping,
            hessian  = hessian,
            auto_eta = auto_eta,
            safety   = eta_safety,
        )
        info.update(u_info)
        info['unroll_cos'] = _cos(row_scores, row_k0)

        if diversity_weight > 0.0:
            S_tr_tr = gram[:B_tr, :B_tr]
            sel_idx = _greedy_diverse_topk(row_scores, S_tr_tr, k, div_lr, diversity_weight)
        else:
            sel_idx = torch.topk(row_scores, k=k, largest=True).indices

        top_k0 = set(torch.topk(row_k0, k=k).indices.tolist())
        info['unroll_topk_overlap'] = len(set(sel_idx.tolist()) & top_k0) / float(k)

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
        description='CATS — GREATS with K-step unrolled (damping-as-horizon) scoring (idea B5)')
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
    # --- B5: unrolling horizon / damping ---
    p.add_argument('--unroll_K', type=int, default=10,
                   help='Look-ahead horizon: number of extra Neumann/unrolling steps. '
                        '0 = plain GREATS (single-step inner product). Large K with '
                        'damping > 0 approaches the damped inverse-Hessian solve.')
    p.add_argument('--unroll_damping', type=float, default=0.0,
                   help='λ in (H + λI). Truncates the series with contraction (1−ηλ), '
                        'i.e. acts as a soft horizon of ≈1/(ηλ) steps. Sweep jointly '
                        'with --learning_rate: B5 predicts a diagonal optimum.')
    p.add_argument('--unroll_eta', type=float, default=None,
                   help='η used inside the unrolling. Default: the current OneCycleLR '
                        'learning rate, i.e. the step size the model is actually taking.')
    p.add_argument('--unroll_hessian', type=str, default='train',
                   choices=['train', 'all'],
                   help="Rows forming the empirical-Fisher H: 'train' (the candidate "
                        "batch — the training curvature, default) or 'all' (candidates "
                        'plus guide).')
    p.add_argument('--no_unroll_auto_eta', action='store_true',
                   help='Do not clamp η to the stability bound safety/(λ_max+λ). '
                        'Without the clamp a large η·λ_max diverges; divergence is '
                        'detected and the step falls back to the K=0 score.')
    p.add_argument('--unroll_eta_safety', type=float, default=0.9,
                   help='Safety factor in the η clamp (must be < 2; default 0.9).')
    p.add_argument('--no_gram_rescale', action='store_true',
                   help='Do not undo the 1/B_total from the batch-mean scoring loss. '
                        'Ordering at K=0 is unaffected, but η stops being comparable '
                        'to the training learning rate.')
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

    print(f'  unrolling: K={args.unroll_K}  damping={args.unroll_damping}'
          f'  hessian={args.unroll_hessian}'
          f'  eta={"lr(t)" if args.unroll_eta is None else args.unroll_eta}'
          f'  auto_eta={not args.no_unroll_auto_eta}', flush=True)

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
    cos_since_log, clamp_since_log = [], 0

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, train_batch in enumerate(train_loader, 1):
                greats_active = (
                    global_step >= args.greats_start_step
                    and (global_step - args.greats_start_step) % (args.greats_pause + 1) == 0
                )

                cur_lr = float(scheduler.get_last_lr()[0])
                rec = {'global_step': global_step + 1, 'epoch': epoch, 'step': step,
                       'lr': cur_lr, 'greats_active': greats_active}

                if greats_active:
                    guide_batch = guiding_pool.sample()
                    _, train_batch, info = select_by_ghost_unrolled(
                        model, train_batch, guide_batch,
                        pred_len         = args.pred_len,
                        device           = device,
                        selection_ratio  = args.selection_ratio,
                        unroll_K         = args.unroll_K,
                        damping          = args.unroll_damping,
                        eta              = (args.unroll_eta if args.unroll_eta is not None
                                            else cur_lr),
                        hessian          = args.unroll_hessian,
                        auto_eta         = not args.no_unroll_auto_eta,
                        eta_safety       = args.unroll_eta_safety,
                        gram_rescale     = not args.no_gram_rescale,
                        diversity_weight = args.diversity_weight,
                        div_lr           = args.learning_rate,
                    )
                    rec.update(info)
                    if 'unroll_cos' in info and not np.isnan(info['unroll_cos']):
                        cos_since_log.append(info['unroll_cos'])
                    clamp_since_log += int(info.get('eta_clamped', False))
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
                    diag = (f'  cos(K,K0)={np.mean(cos_since_log):.3f}'
                            f'  eta_clamped={clamp_since_log}/{active_since_log}'
                            if cos_since_log else '')
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  [GREATS {active_since_log}/{steps_since_log} on]{diag}',
                          flush=True)
                    steps_since_log, active_since_log = 0, 0
                    cos_since_log, clamp_since_log = [], 0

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
