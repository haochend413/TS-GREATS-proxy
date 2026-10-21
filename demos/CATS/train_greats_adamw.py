#!/usr/bin/env python3
"""Faithful K=0 AdamW-influence scoring for GREATS.

Implements the one-step (K=0) case of AdamW-influence from [19] "How Faithful Is
Trajectory-Based Data Attribution?" (Deng et al., arXiv 2605.18814), §3.1 and
Appendix B, together with the exact-GGN redundancy term that replaces GREATS'
`H_val ≈ I`.

Why this exists
---------------
Plain GREATS scores a candidate by the raw inner product `<g_i, g_val>`, which is
the influence of `z_i` *if the optimizer were SGD*. Two papers correct that by
folding Adam's diagonal preconditioner into the score ([03] OPUS §2.2, [15]
Influence Distillation), but both keep only the term flowing through the *first*
moment and freeze `(m, v)`. [19] shows that is incomplete even at horizon zero:
AdamW's update is nonlinear in the gradient through `v`, so the perturbation also
flows through the *second* moment, and a parameter-level perturbation is no
longer equivalent to removing the sample from the batch.

Their fix is to inject the perturbation at the gradient level,
`g_t(ε) = g_t − ε·g_{t,z}` (ε=0 keeps the sample, ε=1 removes it), and
differentiate the whole Adam system. At the injection step (their Eqs. 7–9):

    ṁ_t = −(1−β₁)·g_z
    v̇_t = −2(1−β₂)·diag(g_t)·g_z
    θ̇_{t+1} = η·[ (1−β₁)·D_t/(1−β₁^{t+1}) − 2(1−β₂)·S_t·diag(g_t)/(1−β₂^{t+1}) ]·g_z

    D_t = diag( 1 / (√v̂_t + ε) )                      ∂U/∂m̂ — the preconditioner
    S_t = diag( m̂_t / (2√v̂_t (√v̂_t + ε)²) )           ∂U/∂v̂ — the second-moment term

The score is that contracted with the validation gradient, `s_i = <g_val, θ̇>`.
Because both bracket terms are *diagonal* operators acting on the same pair
`(g_val, g_i)`, they collapse into a single diagonal `A_t`:

    s_i ∝ < A_t ⊙ g_val , g_i >
    A_t = (1−β₁)·D_t/(1−β₁^{t+1}) − s_weight·2(1−β₂)·S_t·diag(g_t)/(1−β₂^{t+1})

so the faithful score costs exactly one elementwise multiply more than raw
GREATS — the same cost as the D-only version. Setting `--s_weight 0` recovers
OPUS/[15] (`--geometry d_only`), and `--geometry raw` recovers plain GREATS, so
all three arms run through one code path.

Note on Eq. 9. As printed in the paper, Eq. 9 omits the `(1−β₁)` and `(1−β₂)`
numerators that follow from its own Eqs. (7)–(8); the derivation
`U̇ = η(D·m̂̇ − S·v̂̇)` with `θ̇ = −U̇` puts them back. That is not cosmetic —
with the usual `β₁=0.9, β₂=0.999` the ratio `(1−β₁)/(1−β₂) = 100`, so the printed
form over-weights the S term by two orders of magnitude relative to the derived
one. This file implements the derived version; `--s_weight` scales the S term if
you want to sweep that choice (`--s_weight 100` approximates the printed form).

Redundancy: dropping H_val ≈ I, for free
----------------------------------------
GREATS/GhostSuite penalise a candidate by its gradient similarity to what is
already selected, `S_tr_tr[i,j] = <g_i, g_j>` — which is the OPUS batch-utility
interaction term `<u_i, H_val u_j>` under the isotropic shortcut `H_val ≈ I`.
Taking `H_val` as the GGN over the guide batch instead,

    <u_i, H_val u_j> = (1/B_gu) Σ_v <u_i, g_v><g_v, u_j> = (1/B_gu) (S Sᵀ)_{ij}

where `S[i,v] = <A ⊙ g_i, g_v>` is **the score matrix already computed**. So the
exact-GGN redundancy is one [B_tr, B_gu] @ [B_gu, B_tr] matmul, whereas the
isotropic version needs a second full ghost pass over every scored layer. The
correct term is therefore *cheaper* than the approximate one. It is also a
better object: it measures redundancy inside the validation gradient subspace,
so two candidates that duplicate each other only in directions the guide does
not care about are not penalised. Its rank is capped at `B_gu`, which is where a
large `--guiding_size` pays off.

    --redundancy none        plain top-k (default)
    --redundancy isotropic   GhostSuite / H_val ≈ I
    --redundancy ggn         exact GGN, (1/B_gu)·S Sᵀ
    (all gated by --diversity_weight > 0)

What this does NOT do
---------------------
K = 0. The perturbation is not propagated past the injection step, so the
`ṁ, v̇` recurrence of Appendix B.3 never runs — at K=0 there is nothing to
propagate, since Eqs. 7–8 already inject into both moments. Per [19] §4, once
optimizer mismatch is corrected the *update-estimation* error dominates, and
that is what K addresses; their selected horizons were K = 2–10. Going to K ≥ 1
requires materialising `(θ̇, ṁ, v̇) ∈ R³ᵖ` per candidate, because the
coordinate-wise `D_t`/`S_t` do not preserve the span of the batch gradients
(their Appendix C.1 — the reason they use random *masking* rather than random
projection). That is a separate build; see train_greats_B5.py for the
Gram-space unrolling that is possible when the geometry is left isotropic.

One approximation is ours, not theirs
-------------------------------------
`A_t` needs `g_t`, the gradient of the batch this step will actually train on —
but that batch is the *output* of the selection we are about to make. [19] is
offline and knows the realised trajectory; OPUS avoids the circularity by
deleting the S term outright. Here `g_t` is estimated by the pre-selection
candidate-batch mean, which is free from the ghost factors
(`einsum('bth,btk->kh')`, one matmul per layer, no per-sample tensor). The
approximation is documented rather than hidden, and `--geometry_moments current`
turns it off for `D` (falling back to OPUS's `v̂_{t−1}`), though the S term needs
`g_t` by construction.

Diagnostics (all written to loss_log.json)
------------------------------------------
`s_term_rel`   ‖S-term‖/‖D-term‖ over all parameters — does the second moment
               matter at all in this run?
`neg_frac`     fraction of `A_t` entries that are negative (the S term can flip
               a coordinate's sign; `A` is an operator, not a metric)
`clip_frac`    fraction of entries where the S term hit `--s_clip`
`cos_raw`      cos(score_faithful, score_raw)     — vs plain GREATS
`cos_d_only`   cos(score_faithful, score_d_only)  — vs OPUS/[15]
`topk_overlap_raw` / `topk_overlap_d_only`, plus `lr` for schedule plots.

Usage
-----
    # faithful K=0, exact-GGN redundancy
    python train_greats_adamw.py --data ETTh1 --greats_data ETTh1 \
        --dataset_path ../local_data --univariate \
        --guiding_size 32 --guiding_random --selection_ratio 0.5 \
        --greats_start_step 100 --geometry faithful \
        --diversity_weight 1.0 --redundancy ggn \
        --log_geometry_cos --checkpoints ./runs/adamw/ETTh1

    # the three-arm geometry ablation (everything else fixed)
    ... --geometry raw        # plain GREATS
    ... --geometry d_only     # OPUS / Influence Distillation
    ... --geometry faithful   # [19] at K=0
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
# Pass 1 — batch-gradient proxy from the ghost factors
# ---------------------------------------------------------------------------

@torch.no_grad()
def _batch_gradients(caches: dict, B_tr: int, B_total: int, n_vars: int,
                     scale: float) -> dict:
    """Mean gradient over the *candidate* rows, per scored parameter.

    This is the `g_t` that A_t needs. It is assembled directly from the cached
    activations without ever forming a per-sample tensor:

        Σ_{b,t} A[b,t,:] ⊗ B[b,t,:]  =  einsum('bth,btk->kh')

    i.e. one [d_in, N·T] @ [N·T, d_out] matmul per layer call, which is far
    cheaper than the per-sample `bhk` einsum the scoring pass needs.

    Modules called more than once (CATS reuses layers) contribute several
    partial gradients; they are summed, so the result is the true parameter
    gradient. That is why this runs as a separate pass before the geometry is
    built — a per-call A_t would be wrong.

    `scale` undoes the batch-mean of the scoring loss so the result is the
    gradient of the mean loss over the candidate rows, on the same scale as the
    gradient Adam will actually receive.
    """
    grads: dict = {}

    def _acc(p, g):
        if p is None:
            return
        k = id(p)
        grads[k] = g if k not in grads else grads[k] + g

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

            A_tr, B_tr_ = A_n[:B_tr], B_n[:B_tr]
            w = scale / float(B_tr)

            if isinstance(mod, nn.Linear):
                gW = torch.einsum('bth,btk->kh', A_tr, B_tr_)     # [d_out, d_in]
            elif isinstance(mod, nn.LayerNorm):
                m  = A_tr.mean(-1, keepdim=True)
                v  = A_tr.var(-1, unbiased=False, keepdim=True)
                xh = (A_tr - m) / (v + mod.eps).sqrt()
                gW = (B_tr_ * xh).sum((0, 1))                     # [H]
            else:
                continue

            _acc(mod.weight, gW * w)
            if mod.bias is not None:
                _acc(mod.bias, B_tr_.sum((0, 1)) * w)

    return grads


# ---------------------------------------------------------------------------
# The AdamW geometry: the diagonal operator A_t
# ---------------------------------------------------------------------------

class _AdamWGeometry:
    """Builds the per-parameter diagonal `A_t` of the K=0 AdamW-influence score.

        A_t = (1−β₁)·D_t/(1−β₁^{s})  −  w·2(1−β₂)·S_t·diag(g_t)/(1−β₂^{s})
        D_t = 1/(√v̂_t + ε)
        S_t = m̂_t / (2√v̂_t (√v̂_t + ε)²)

    modes:
      raw       — A ≡ 1; plain GREATS (kept so every arm shares one code path)
      d_only    — first term only; OPUS §2.2 / [15]'s row scaling
      faithful  — both terms; [19] Eq. 9 at K=0

    moments:
      lookahead — form `m_t, v_t` by applying the pending update
                  `m_t = β₁m_{t−1} + (1−β₁)g_t`, `v_t = β₂v_{t−1} + (1−β₂)g_t²`,
                  which is the state Adam will use for *this* step ([19]'s v̂_t).
      current   — use the stored `(m_{t−1}, v_{t−1})` directly (OPUS's v̂_{t−1}).

    state:
      live      — rebuild every scoring step.
      frozen    — build once at `freeze_step` and reuse (optionally re-built
                  every `refresh` steps). This is [15]'s discipline: the metric
                  must not move while scores are compared across steps. Note a
                  frozen A also freezes the `g_t` it was built from.

    Numerical guard. `S_t` has `√v̂` in the denominator, so a coordinate whose
    second moment is near zero can produce an enormous S term (the product
    `S·g` behaves like 1/|g| when v is dominated by the current gradient). With
    `--greats_start_step 100` the EMA has accumulated and this is rare, but
    `--s_clip c` bounds the S term to `c ×` the D term elementwise; the fraction
    of clipped entries is logged.
    """

    def __init__(self, mode='faithful', s_weight=1.0, moments='lookahead',
                 state='live', freeze_step=0, refresh=0, s_clip=10.0,
                 normalize=True):
        self.mode        = mode
        self.s_weight    = float(s_weight)
        self.moments     = moments
        self.state       = state
        self.freeze_step = int(freeze_step)
        self.refresh     = int(refresh)
        self.s_clip      = float(s_clip)
        self.normalize   = normalize

        self.A       = {}     # id(param) -> diagonal, parameter layout
        self.A_donly = {}     # id(param) -> D-term only (diagnostics / d_only arm)
        self.stats   = {}
        self._built_at = None

    # -- scheduling ----------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self.mode != 'raw'

    def needs_build(self, global_step: int) -> bool:
        if not self.enabled:
            return False
        if self.state == 'live':
            return True
        if global_step < self.freeze_step:
            return False
        if self._built_at is None:
            return True
        return self.refresh > 0 and (global_step - self._built_at) >= self.refresh

    @property
    def ready(self) -> bool:
        return bool(self.A)

    # -- construction --------------------------------------------------------

    @torch.no_grad()
    def build(self, optimizer, batch_grads: dict, global_step: int) -> bool:
        A_map, D_map = {}, {}
        n_tot = n_neg = n_clip = 0
        sq_d = sq_s = 0.0

        for group in optimizer.param_groups:
            b1, b2 = group['betas']
            eps    = group['eps']
            for p in group['params']:
                g = batch_grads.get(id(p))
                if g is None:
                    continue                      # not a scored layer
                g = g.to(p.dtype)

                st = optimizer.state.get(p, {})
                s  = st.get('step', 0)
                s  = float(s.item()) if torch.is_tensor(s) else float(s)
                m_prev = st.get('exp_avg')
                v_prev = st.get('exp_avg_sq')
                if m_prev is None or v_prev is None:
                    m_prev = torch.zeros_like(p)
                    v_prev = torch.zeros_like(p)

                if self.moments == 'lookahead':
                    m_t = b1 * m_prev + (1.0 - b1) * g
                    v_t = b2 * v_prev + (1.0 - b2) * g * g
                    e   = s + 1.0                 # bias correction of the pending step
                else:
                    m_t, v_t = m_prev, v_prev
                    e = max(s, 1.0)
                    if s < 1:
                        continue                  # no Adam state yet

                bc1 = 1.0 - b1 ** e
                bc2 = 1.0 - b2 ** e
                m_hat = m_t / bc1
                v_hat = (v_t / bc2).clamp_min(0)
                sq    = v_hat.sqrt()

                D      = 1.0 / (sq + eps)
                term_d = (1.0 - b1) * D / bc1
                D_map[id(p)] = term_d

                if self.mode == 'faithful' and self.s_weight != 0.0:
                    S      = m_hat / (2.0 * sq.clamp_min(eps) * (sq + eps) ** 2)
                    term_s = self.s_weight * 2.0 * (1.0 - b2) * S * g / bc2
                    if self.s_clip > 0:
                        bound   = self.s_clip * term_d
                        clipped = term_s.abs() > bound
                        n_clip += int(clipped.sum().item())
                        term_s  = term_s.clamp(min=-bound, max=bound)
                    A = term_d - term_s
                    sq_s += float((term_s ** 2).sum().item())
                else:
                    A = term_d

                sq_d  += float((term_d ** 2).sum().item())
                n_tot += A.numel()
                n_neg += int((A < 0).sum().item())
                A_map[id(p)] = A

        if not A_map:
            return False

        if self.normalize:
            # One global positive scalar — cannot change any ranking; it keeps
            # score magnitudes comparable across arms so --diversity_weight
            # keeps its meaning. Uses mean|A| because A may be signed.
            tot = sum(float(a.abs().sum().item()) for a in A_map.values())
            if tot > 0:
                f = n_tot / tot
                A_map = {k: v * f for k, v in A_map.items()}
                D_map = {k: v * f for k, v in D_map.items()}

        self.A, self.A_donly = A_map, D_map
        self._built_at = global_step
        self.stats = {
            's_term_rel': (sq_s / sq_d) ** 0.5 if sq_d > 0 else 0.0,
            'neg_frac':   n_neg / max(1, n_tot),
            'clip_frac':  n_clip / max(1, n_tot),
            'geom_params': n_tot,
        }
        return True


# ---------------------------------------------------------------------------
# Pass 2 — scores under one or more diagonal metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_scores_multi(caches: dict, B_tr: int, B_gu: int, n_vars: int,
                          diag_maps: list, scale: float) -> list:
    """Ghost scores under several diagonals at once.

    `diag_maps` is a list whose entries are either a dict id(param) -> diagonal
    (parameter layout) or None for the raw Euclidean inner product. Returns a
    list of [B_tr, B_gu] score matrices in the same order. The expensive
    per-sample einsum is shared; each extra metric costs one extra matmul.

    Same layer algebra as train_greats._compute_scores: for a Linear layer the
    per-sample weight gradient is `C[b] = Σ_t A[b,t] ⊗ B[b,t]` in [d_in, d_out]
    layout — the transpose of the parameter — so the diagonal is transposed
    before it is applied.
    """
    B_total = B_tr + B_gu
    out = [None] * len(diag_maps)

    def _add(i, M):
        out[i] = M if out[i] is None else (out[i] + M)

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
                C = torch.einsum('bth,btk->bhk', A_n, B_n) * scale
                W_tr = C[:B_tr].reshape(B_tr, -1)
                W_gu = C[B_tr:].reshape(B_gu, -1)
                transpose_w = True
            elif isinstance(mod, nn.LayerNorm):
                m  = A_n.mean(-1, keepdim=True)
                v  = A_n.var(-1, unbiased=False, keepdim=True)
                xh = (A_n - m) / (v + mod.eps).sqrt()
                G  = (B_n * xh).sum(1) * scale
                W_tr, W_gu = G[:B_tr], G[B_tr:]
                transpose_w = False
            else:
                continue

            has_bias = mod.bias is not None
            if has_bias:
                Bs    = B_n.sum(1) * scale
                b_tr, b_gu = Bs[:B_tr], Bs[B_tr:]

            for i, dm in enumerate(diag_maps):
                a_w = dm.get(id(mod.weight)) if dm is not None else None
                if a_w is not None:
                    aw = (a_w.t().reshape(-1) if transpose_w else a_w).to(W_tr.dtype)
                    M = (W_tr * aw) @ W_gu.T
                else:
                    M = W_tr @ W_gu.T

                if has_bias:
                    a_b = dm.get(id(mod.bias)) if dm is not None else None
                    if a_b is not None:
                        M = M + (b_tr * a_b.to(b_tr.dtype)) @ b_gu.T
                    else:
                        M = M + b_tr @ b_gu.T

                _add(i, M)

    return out


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

@torch.no_grad()
def _greedy_topk(row_scores: torch.Tensor, R: torch.Tensor | None, k: int,
                 lr: float, weight: float, norm: str = 'cosine') -> torch.Tensor:
    """Greedy selection against a redundancy matrix R.

    R is either <g_i, g_j> (isotropic, H_val ≈ I) or <u_i, H_val u_j> (GGN).

    norm='ghostsuite' is the literal GhostSuite rule,

        scores = lr·row_scores ;  after picking i:  scores −= weight·lr²·R[i]

    which reproduces the original exactly but leaves `weight` in raw
    gradient-squared units: at lr=1e-4 the penalty carries a 1e-8 prefactor and
    is numerically inert unless `weight` is swept over orders of magnitude.

    norm='cosine' (default) rescales R to a correlation matrix,
    `R̃[i,j] = R[i,j]/√(R[i,i]·R[j,j])` ∈ [−1,1], and penalises in units of the
    batch score spread:

        after picking i:  scores −= weight·σ·R̃[i],   σ = std(row_scores)

    so weight=1 costs a perfectly-redundant candidate one standard deviation —
    the same convention as --overlap_weight in train_greats_C1.py, and
    comparable across datasets, learning rates and training stages.
    """
    device   = row_scores.device
    mask     = torch.ones(len(row_scores), dtype=torch.bool, device=device)
    selected = []

    if norm == 'ghostsuite':
        scores = (lr * row_scores).clone()
        pen_mat = R * (weight * lr ** 2) if R is not None else None
    else:
        scores = row_scores.clone()
        if R is not None:
            d = R.diag().clamp(min=1e-30).sqrt()
            pen_mat = (R / (d[:, None] * d[None, :])) * (weight * float(row_scores.std()))
        else:
            pen_mat = None

    for _ in range(k):
        i = int(scores.masked_fill(~mask, float('-inf')).argmax().item())
        selected.append(i)
        mask[i] = False
        if pen_mat is not None:
            scores = scores - pen_mat[i]

    return torch.tensor(selected, dtype=torch.long, device=device)


def _cos(u: torch.Tensor, v: torch.Tensor) -> float:
    den = u.norm() * v.norm()
    if den == 0:
        return float('nan')
    return float((u @ v / den).item())


def select_by_adamw_ghost(
    model:            nn.Module,
    optimizer,
    train_batch:      tuple,
    guide_batch:      tuple,
    pred_len:         int,
    device:           torch.device,
    selection_ratio:  float,
    geom:             _AdamWGeometry,
    global_step:      int,
    redundancy:       str   = 'none',
    redundancy_norm:  str   = 'cosine',
    diversity_weight: float = 0.0,
    lr:               float = 1e-4,
    log_cos:          bool  = False,
):
    """One forward+backward, then K=0 AdamW-influence scoring and selection.

    Structure:
      1. concat(train, guide) -> single forward/backward, hooks fill the caches
      2. pass 1: batch-gradient proxy g_t per parameter          (cheap matmul)
      3. build A_t from (m, v, g_t)                              (elementwise)
      4. pass 2: score matrix under A_t (and, if logging, under 1 and D-only)
      5. redundancy-aware greedy top-k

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

    # The scoring loss is the mean over all B_total rows, so every cached row is
    # (1/B_total)·∇ℓ_b. Undo it: gradients are then on the scale Adam sees.
    scale = float(B_total)
    info  = {}

    # -- geometry ---------------------------------------------------------
    if geom.needs_build(global_step):
        bg = _batch_gradients(caches, B_tr, B_total, n_vars, scale)
        if geom.build(optimizer, bg, global_step):
            info['geom_built'] = True
    info.update(geom.stats)

    use_geom = geom.enabled and geom.ready
    maps     = [geom.A if use_geom else None]
    idx_raw  = idx_don = None
    if log_cos and use_geom:
        idx_raw = len(maps); maps.append(None)              # plain GREATS
        if geom.mode == 'faithful':
            idx_don = len(maps); maps.append(geom.A_donly)  # OPUS / [15]

    mats = _compute_scores_multi(caches, B_tr, B_gu, n_vars, maps, scale)
    S    = mats[0]

    k = max(1, min(int(round(selection_ratio * B_tr)), B_tr))
    info.update({'k': k, 'geometry': geom.mode if use_geom else 'raw'})

    if S is None:
        sel_idx = torch.arange(B_tr, device=device)
    else:
        row_scores = S.mean(dim=1)

        if idx_raw is not None and mats[idx_raw] is not None:
            r = mats[idx_raw].mean(dim=1)
            info['cos_raw'] = _cos(row_scores, r)
            info['topk_overlap_raw'] = len(
                set(torch.topk(row_scores, k=k).indices.tolist()) &
                set(torch.topk(r, k=k).indices.tolist())) / float(k)
        if idx_don is not None and mats[idx_don] is not None:
            d = mats[idx_don].mean(dim=1)
            info['cos_d_only'] = _cos(row_scores, d)
            info['topk_overlap_d_only'] = len(
                set(torch.topk(row_scores, k=k).indices.tolist()) &
                set(torch.topk(d, k=k).indices.tolist())) / float(k)

        # -- redundancy ---------------------------------------------------
        R = None
        if diversity_weight > 0.0 and redundancy != 'none':
            if redundancy == 'ggn':
                # <u_i, H_val u_j> with H_val = (1/B_gu) Σ_v g_v g_vᵀ
                R = (S @ S.T) / float(B_gu)
            else:
                R = _compute_s_tr_tr(caches, B_tr, B_gu, n_vars)
                if R is not None:
                    R = R * (scale ** 2)
            if R is not None:
                info['redundancy'] = redundancy

        if R is not None:
            sel_idx = _greedy_topk(row_scores, R, k, lr, diversity_weight,
                                   norm=redundancy_norm)
            info['topk_overlap_plain'] = len(
                set(sel_idx.tolist()) &
                set(torch.topk(row_scores, k=k).indices.tolist())) / float(k)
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
        description='CATS — GREATS with faithful K=0 AdamW-influence scoring')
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
    p.add_argument('--guiding_fixed',     action='store_true')
    p.add_argument('--guiding_from_end',  action='store_true')
    p.add_argument('--guiding_random',    action='store_true')
    # --- geometry ---
    p.add_argument('--geometry', type=str, default='faithful',
                   choices=['raw', 'd_only', 'faithful'],
                   help='raw = plain GREATS (SGD geometry); '
                        'd_only = first-moment preconditioner only (OPUS §2.2, [15]); '
                        'faithful = [19] Eq. 9 at K=0, both moment terms (default).')
    p.add_argument('--s_weight', type=float, default=1.0,
                   help='Multiplier on the second-moment (S) term. 0 reduces --geometry '
                        'faithful to d_only. 100 approximates the form printed in [19] '
                        "Eq. 9, which omits the (1−β₁)/(1−β₂) numerators implied by its "
                        'own Eqs. 7–8.')
    p.add_argument('--geometry_moments', type=str, default='lookahead',
                   choices=['lookahead', 'current'],
                   help="lookahead (default) forms m_t, v_t by applying the pending "
                        "update with the batch-gradient proxy — [19]'s v̂_t. "
                        "current uses the stored (m_{t−1}, v_{t−1}) — OPUS's v̂_{t−1}.")
    p.add_argument('--geometry_state', type=str, default='live',
                   choices=['live', 'frozen'],
                   help='live (default) rebuilds A every scoring step; frozen builds once '
                        'at --geometry_freeze_step and reuses it ([15]-style).')
    p.add_argument('--geometry_freeze_step', type=int, default=None,
                   help='Step at which to build the frozen geometry. Default: --greats_start_step.')
    p.add_argument('--geometry_refresh', type=int, default=0,
                   help='Rebuild the frozen geometry every N steps (0 = never). '
                        'Sweeping this measures how stale the scoring metric may get — '
                        'an approximation neither OPUS nor [15] quantifies.')
    p.add_argument('--s_clip', type=float, default=10.0,
                   help='Bound the S term to c× the D term elementwise (0 = no clip). '
                        'Guards coordinates whose second moment is near zero, where '
                        'S·g behaves like 1/|g|. Clipped fraction is logged.')
    p.add_argument('--no_geom_normalize', action='store_true',
                   help='Do not rescale A to unit mean|A|. Rankings are unaffected either '
                        'way; normalization keeps --diversity_weight comparable across arms.')
    # --- redundancy ---
    p.add_argument('--redundancy', type=str, default='none',
                   choices=['none', 'isotropic', 'ggn'],
                   help='Interaction term in the batch utility. none = plain top-k; '
                        'isotropic = <g_i, g_j> (GhostSuite, H_val ≈ I); '
                        'ggn = (1/B_gu)·S Sᵀ, the exact GGN <u_i, H_val u_j> — cheaper '
                        'than isotropic, since it reuses the score matrix. '
                        'Requires --diversity_weight > 0.')
    p.add_argument('--redundancy_norm', type=str, default='cosine',
                   choices=['cosine', 'ghostsuite'],
                   help="Units for --diversity_weight. cosine (default): R is rescaled to "
                        'a correlation matrix and the penalty is in batch-score standard '
                        'deviations, so weight=1 costs a perfectly-redundant candidate 1σ. '
                        "ghostsuite: the literal lr²·R rule — exact reproduction, but at "
                        'lr=1e-4 the penalty is inert unless the weight is swept over '
                        'orders of magnitude.')
    p.add_argument('--diversity_weight', type=float, default=0.0,
                   help='Strength of the redundancy penalty. With --redundancy_norm cosine, '
                        '1.0 means one score std for a fully redundant candidate.')
    p.add_argument('--log_geometry_cos', action='store_true',
                   help='Also score under the raw and D-only metrics each step and log '
                        'cos / top-k overlap against the faithful score. One extra '
                        'matmul per metric per layer.')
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

    freeze_step = (args.geometry_freeze_step if args.geometry_freeze_step is not None
                   else args.greats_start_step)
    geom = _AdamWGeometry(
        mode        = args.geometry,
        s_weight    = args.s_weight,
        moments     = args.geometry_moments,
        state       = args.geometry_state,
        freeze_step = freeze_step,
        refresh     = args.geometry_refresh,
        s_clip      = args.s_clip,
        normalize   = not args.no_geom_normalize,
    )
    print(f'  geometry: {args.geometry}  moments={args.geometry_moments}'
          f'  state={args.geometry_state}'
          + (f' (freeze@{freeze_step}, refresh={args.geometry_refresh or "never"})'
             if args.geometry_state == 'frozen' else '')
          + f'  s_weight={args.s_weight}  s_clip={args.s_clip}', flush=True)
    print(f'  redundancy: {args.redundancy}  diversity_weight={args.diversity_weight}',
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
    cos_log, srel_log = [], []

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
                    guide_batch = guiding_pool.sample()
                    _, train_batch, info = select_by_adamw_ghost(
                        model, optimizer, train_batch, guide_batch,
                        pred_len         = args.pred_len,
                        device           = device,
                        selection_ratio  = args.selection_ratio,
                        geom             = geom,
                        global_step      = global_step,
                        redundancy       = args.redundancy,
                        redundancy_norm  = args.redundancy_norm,
                        diversity_weight = args.diversity_weight,
                        lr               = args.learning_rate,
                        log_cos          = args.log_geometry_cos,
                    )
                    rec.update(info)
                    if 'cos_raw' in info and not np.isnan(info['cos_raw']):
                        cos_log.append(info['cos_raw'])
                    if 's_term_rel' in info:
                        srel_log.append(info['s_term_rel'])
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
                    diag = ''
                    if srel_log:
                        diag += f'  |S|/|D|={np.mean(srel_log):.3f}'
                    if cos_log:
                        diag += f'  cos(adamw,raw)={np.mean(cos_log):.3f}'
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  [GREATS {active_since_log}/{steps_since_log} on]{diag}',
                          flush=True)
                    steps_since_log, active_since_log = 0, 0
                    cos_log, srel_log = [], []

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
