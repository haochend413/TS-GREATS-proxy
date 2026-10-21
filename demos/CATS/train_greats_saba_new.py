#!/usr/bin/env python3
"""SABA with a fixed-size Fisher matrix instead of an n_train x D_proj cache.

Drop-in variant of `train_greats_saba.py`. Everything upstream is identical and
imported unchanged — the ghost factors, the random projection, the optional KFAC
whitening, the validation-side SAGA control variate, the persistent sample
logits, the selection rule, the weighted training loss. Only the training-side
curvature estimator changes.

The observation
---------------
The training-side SAGA table stores, per sample,

    hv_new_i = eff_w_i * g_i * (g_i^T v)          # <- a scalar times g_i

i.e. rank-1 objects: the projected gradient scaled by a scalar that depends on
the current `v`. But the estimator only ever consumes their mean:

    Hv = E_i[ a_i g_i g_i^T ] v = F v

so the per-sample table was never needed. What is needed is the projected
empirical Fisher `F`, a `D_proj x D_proj` matrix with no `v` in it, maintained
by an EMA over minibatches:

    F  <- (1-beta) F + beta * G^T diag(eff_w) G / |B|
    Hv  = F v

Consequences
------------
1. **Fixed cost.** `D_proj^2 * 4` bytes regardless of corpus size (9.4 MB at
   `--saga_proj_rank 8`, where the old table was 182 MB for 59k windows and grew
   linearly from there). `F` is smaller whenever `n_train > 2*D_proj`. It also
   survives single-pass training over a large corpus, where SAGA is not merely
   expensive but meaningless: with no revisits there is nothing for a per-sample
   control variate to correct against.

2. **`v`-staleness disappears.** A cached row held `H_i v` evaluated at the `v`
   current when it was written, so entries were stale in two ways — theta moved
   *and* `v` moved, the latter continuously since `v` is iterated every step.
   `F` is a function of theta alone and answers for any `v`. One staleness axis,
   with `--fisher_beta` as its single knob.

3. **PSD by construction.** `F = sum_i a_i g_i g_i^T` with `a_i >= 0` is positive
   semi-definite, so `F + lambda I` is positive definite and
   `Q(v) = 1/2 v^T (F+lambda I) v + g_val^T v` is genuinely convex. The old
   `h_bar` was a sum of vectors written at different theta and different `v`;
   there is no operator it corresponds to, let alone a PSD one.

4. **You can stop iterating and solve.** The amortized `v` — one gradient step
   per training step, warm-started, never converged — existed *because* `H` was
   never materialised. With `F` explicit, `(F + lambda I) v = -g_val` is a dense
   solve: ~1.2 GFLOP at rank 8, a few milliseconds. `--fisher_solve exact` does
   that; `cg` uses conjugate gradients (matvecs only, for larger ranks);
   `iterate` keeps the original one-step-per-training-step behaviour for A/B.

   With the exact solve the old `v_0 = 0` probe hack is unnecessary: at `F = 0`
   the solve gives `v = -g_val/lambda`, whose ranking is exactly GREATS.

What changes in the numbers, and what to watch
----------------------------------------------
The population differs. `h_bar` averaged over the *whole training set*; the EMA
averages over recently-visited samples with exponential weights (effective
support ~`(2-beta)/beta` batches — 200 batches at the 0.01 default). Under
distribution drift that is arguably the better population; under stationarity
the old one was the "right" one. This is a real difference, not a free lunch.

The bias-variance knob moves from "correction" to "decay", and A1 falls out of
the same formulation: `--fisher_batch_mix c` blends

    Hv = (1-c) * F_ema v + c * F_batch v

`c=0` is low-variance/stale, `c=1` is unbiased/noisy. The coefficient-optimal
version estimates `c*` online; this file exposes the knob and logs both terms so
the sweep can be run first.

`F` accumulates rank <= |B| per update, so it needs ~`D_proj/|B|` steps to reach
full rank (~48 at rank 8). `--fisher_init_size` seeds it with one pass over
training windows, mirroring how `_init_cache` seeds the validation side.

Where it stops being a win: `D_proj^2` grows as `r^4` in the sketch rank, so
rank 32 (`D=20984`) means 1.76 GB and 14 GFLOP per update — comparable to a
model forward, and the exact solve is out of the question. Strong win at rank 8,
modest at 16, a loss at 32.

Usage
-----
    python train_greats_saba_new.py --data ETTh1 --greats_data ETTh1 \
        --dataset_path ../local_data --univariate \
        --saba --saga_proj_rank 8 --saga_pool_size 4096 --saga_init_size 4096 \
        --fisher_solve exact --fisher_init_size 4096 \
        --greats_start_step 100 --checkpoints ./runs/saba_new/ETTh1

    # A/B against the original update rule, same F
    ... --fisher_solve iterate --saba_v_lr 0.05
"""

import sys
import os
import json
import argparse
import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from train_greats import _data_provider
from data_provider import add_range_args, add_loader_args
from train_greats_saba import (
    _make_indexed_loader,
    _GradProjector,
    _project_grads,
    _scoring_backward,
    _SAGACache,
    _build_val_pool,
    _collate,
    _estimate_whitener,
    _init_cache,
    _weighted_training_loss,
    _validation_batch_loss,
    _ProjectedSABAState,  # only for _INITIAL_SIGMOID / weight helpers
)

import importlib.util as _ilu

_spec = _ilu.spec_from_file_location("cats_train", os.path.join(MODEL_DIR, "train.py"))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model = _cats_train.build_model
training_step = _cats_train.training_step
_Tee = _cats_train._Tee
_random_select = _cats_train._random_select


# ---------------------------------------------------------------------------
# Fisher-matrix SABA state
# ---------------------------------------------------------------------------


class _FisherSABAState:
    """SABA outer state backed by an EMA of the projected empirical Fisher.

    Replaces `_ProjectedSABAState`'s `[n_train, D_proj]` table with a single
    `[D_proj, D_proj]` matrix. The persistent per-sample logits are kept — they
    are 4 bytes per window and scale fine.

    Same transactional discipline as the original: ranking, selection, the logit
    update and the returned weights are all evaluated from `(theta_t, F_t, x_t)`
    before any state is mutated, so the model update that follows is consistent
    with the quantities that produced it.
    """

    _INITIAL_SIGMOID = _ProjectedSABAState._INITIAL_SIGMOID

    def __init__(
        self,
        n_train: int,
        device: torch.device,
        cache_device: torch.device,
        beta: float = 0.01,
        v_lr: float = 0.05,
        outer_lr: float = 0.05,
        damping: float = 1e-3,
        logit_clip: float = 8.0,
        feedback_lr: float = 0.0,
        feedback_beta: float = 0.95,
        solve: str = "exact",
        solve_every: int = 1,
        update_every: int = 1,
        cg_iters: int = 20,
        batch_mix: float = 0.0,
        max_gb: float = 8.0,
    ):
        self.n_train = int(n_train)
        self.device = device
        self.cache_device = cache_device
        self.beta = float(beta)
        self.v_lr = float(v_lr)
        self.outer_lr = float(outer_lr)
        self.damping = float(damping)
        self.logit_clip = float(logit_clip)
        self.feedback_lr = float(feedback_lr)
        self.feedback_beta = float(feedback_beta)
        self.solve = solve
        self.solve_every = max(1, int(solve_every))
        self.update_every = max(1, int(update_every))
        self.cg_iters = int(cg_iters)
        self.batch_mix = float(batch_mix)
        self.max_gb = float(max_gb)

        self.F = None
        self.v = None
        self.outer_logits = torch.zeros(
            self.n_train, dtype=torch.float32, device=cache_device
        )
        self.steps = 0
        self.f_updates = 0
        self.val_reduction_ema = 0.0
        self.last_damping = 0.0
        self.last_curvature_scale = 0.0
        self.last_residual = float("nan")
        self.last_lmax = float("nan")

    # -- allocation --------------------------------------------------------

    def _allocate(self, dim: int):
        gb = dim * dim * 4 / (1024**3)
        if gb > self.max_gb:
            raise MemoryError(
                f"Projected Fisher needs {gb:.2f} GiB ({dim} x {dim} x 4 bytes), "
                f"exceeding --fisher_max_gb={self.max_gb}. Lower --saga_proj_rank "
                "(D_proj grows as r^2, so F grows as r^4)."
            )
        print(
            f"  SABA Fisher F: {dim} x {dim}  ({gb:.3f} GiB) on {self.device}",
            flush=True,
        )
        self.F = torch.zeros(dim, dim, dtype=torch.float32, device=self.device)
        self.v = torch.zeros(dim, dtype=torch.float32, device=self.device)

    @property
    def ready(self) -> bool:
        return self.F is not None

    @property
    def v_norm(self) -> float:
        return 0.0 if self.v is None else float(self.v.norm().item())

    @property
    def h_mean(self) -> float:
        """Mean |diagonal| of F — the analogue of the old h_bar magnitude."""
        if self.F is None:
            return 0.0
        return float(self.F.diagonal().abs().mean().item())

    @staticmethod
    def _raw_and_inner_weights(logits: torch.Tensor):
        raw = torch.sigmoid(logits)
        inner = raw / _FisherSABAState._INITIAL_SIGMOID
        inner_jac = raw * (1.0 - raw) / _FisherSABAState._INITIAL_SIGMOID
        return raw, inner, inner_jac

    # -- Fisher maintenance ------------------------------------------------

    @torch.no_grad()
    def accumulate(self, G: torch.Tensor, weights: torch.Tensor, beta: float = None):
        """F <- (1-beta) F + beta * G^T diag(w) G / |B|."""
        if self.F is None:
            self._allocate(G.shape[1])
        b = self.beta if beta is None else float(beta)
        Fb = G.t() @ (G * weights[:, None])
        Fb /= max(1, G.shape[0])
        if b >= 1.0:
            self.F.copy_(Fb)
        else:
            self.F.mul_(1.0 - b).add_(Fb, alpha=b)
        self.f_updates += 1

    @torch.no_grad()
    def seed(self, F0: torch.Tensor):
        """Initialise F from a full pass (bypasses the EMA warm-up)."""
        if self.F is None:
            self._allocate(F0.shape[0])
        self.F.copy_(F0.to(self.F.dtype))
        self.f_updates += 1

    @torch.no_grad()
    def lambda_max(self, iters: int = 15) -> float:
        """Largest eigenvalue of F by power iteration — a few matvecs."""
        if self.F is None:
            return 0.0
        x = torch.randn(self.F.shape[0], device=self.F.device)
        x /= x.norm().clamp_min(1e-12)
        for _ in range(iters):
            x = self.F @ x
            n = x.norm()
            if n <= 1e-30:
                return 0.0
            x /= n
        return float((x @ (self.F @ x)).item())

    # -- the linear system -------------------------------------------------

    @torch.no_grad()
    def _solve_v(self, g_val: torch.Tensor, lam: float, F_use: torch.Tensor):
        """v = -(F + lam I)^{-1} g_val, by Cholesky."""
        A = F_use.clone()
        A.diagonal().add_(lam)
        rhs = (-g_val).unsqueeze(1)
        try:
            L = torch.linalg.cholesky(A)
            v = torch.cholesky_solve(rhs, L).squeeze(1)
        except Exception:  # numerically indefinite
            A.diagonal().add_(lam)  # jitter and fall back
            v = torch.linalg.solve(A, rhs).squeeze(1)
        return v

    @torch.no_grad()
    def _cg_v(
        self, g_val: torch.Tensor, lam: float, F_use: torch.Tensor, v0: torch.Tensor
    ):
        """Conjugate gradients on (F + lam I) v = -g_val, warm-started at v0."""
        b = -g_val
        x = v0.clone()
        r = b - (F_use @ x + lam * x)
        p = r.clone()
        rs = r @ r
        for _ in range(self.cg_iters):
            if rs <= 1e-24:
                break
            Ap = F_use @ p + lam * p
            denom = (p @ Ap).clamp_min(1e-30)
            alpha = rs / denom
            x = x + alpha * p
            r = r - alpha * Ap
            rs_new = r @ r
            p = r + (rs_new / rs.clamp_min(1e-30)) * p
            rs = rs_new
        return x

    # -- one step ----------------------------------------------------------

    @torch.no_grad()
    def step(self, train_idx, train_grads, g_val, k: int, weight_score_scale: float):
        """Rank, select, and commit one step. Mirrors _ProjectedSABAState.step."""
        train_idx_cache = train_idx.to(self.cache_device, dtype=torch.long)
        G = train_grads.to(self.device, dtype=torch.float32)
        g_val = g_val.to(self.device, dtype=torch.float32)
        if self.F is None:
            self._allocate(G.shape[1])
        if G.ndim != 2 or G.shape[1] != self.F.shape[0]:
            raise RuntimeError("Projected gradient dimension changed during training.")

        batch_size = G.shape[0]
        k = max(1, min(int(k), batch_size))
        inclusion_scale = float(batch_size) / float(k)

        old_logits = self.outer_logits[train_idx_cache].to(
            self.device, dtype=torch.float32
        )
        _, old_inner_weights, old_inner_jac = self._raw_and_inner_weights(old_logits)

        # Damping is relative to a current curvature scale, exactly as before, so
        # it stays meaningful across datasets and training stages.
        all_curvature_scale = (old_inner_weights[:, None] * G.square()).mean()
        gval_scale = g_val.square().mean()
        damping_reference = torch.maximum(all_curvature_scale, gval_scale).clamp_min(
            1e-12
        )
        lam = float((self.damping * damping_reference).item())

        # Optional A1-style blend of the EMA Fisher with this batch's Fisher.
        if self.batch_mix > 0.0:
            Fb = G.t() @ (G * old_inner_weights[:, None]) / batch_size
            F_use = (1.0 - self.batch_mix) * self.F + self.batch_mix * Fb
        else:
            F_use = self.F

        # --- v -----------------------------------------------------------
        if self.solve == "iterate":
            # Original rule, but with an explicit F instead of a SAGA estimate.
            d_v = F_use @ self.v + g_val + lam * self.v
            v_now = self.v - self.v_lr * d_v
        elif self.solve == "cg":
            v_now = self._cg_v(g_val, lam, F_use, self.v)
        else:  # exact
            if self.steps % self.solve_every == 0 or self.v is None:
                v_now = self._solve_v(g_val, lam, F_use)
            else:
                v_now = self.v

        # Residual of the system this v claims to solve — 0 for an exact solve,
        # and the honest measure of how far the iterate is otherwise.
        resid = F_use @ v_now + lam * v_now + g_val
        self.last_residual = float(
            (resid.norm() / g_val.norm().clamp_min(1e-30)).item()
        )

        # --- rank, select ------------------------------------------------
        # At F = 0 the exact solve gives v = -g_val/lam, whose ranking is exactly
        # GREATS — so the old v_0 = 0 probe is unnecessary.
        ranking_beneficial = -old_inner_jac * (G @ v_now)
        scores = ranking_beneficial + float(weight_score_scale) * torch.log(
            old_inner_weights.clamp_min(1e-8)
        )
        sel_idx = torch.topk(scores, k=k, largest=True).indices

        mask = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        mask[sel_idx] = 1.0
        effective_inner_weights = mask * inclusion_scale * old_inner_weights
        effective_inner_jac = mask * inclusion_scale * old_inner_jac

        # --- logits (uses v_now, only selected coordinates move) ----------
        outer_beneficial = effective_inner_jac * (-(G @ v_now))
        new_logits = (old_logits + self.outer_lr * outer_beneficial).clamp(
            -self.logit_clip, self.logit_clip
        )
        self.outer_logits[train_idx_cache] = new_logits.to(self.cache_device)

        # --- commit F and v ----------------------------------------------
        if self.steps % self.update_every == 0:
            self.accumulate(G, effective_inner_weights)
        self.v = v_now
        self.steps += 1
        self.last_damping = lam
        self.last_curvature_scale = float(all_curvature_scale.item())

        diagnostics = {
            "saba_v_norm": self.v_norm,
            "saba_h_mean": self.h_mean,
            "saba_damping": self.last_damping,
            "saba_curvature_scale": self.last_curvature_scale,
            "saba_old_weight_mean": float(old_inner_weights.mean().item()),
            "saba_selected_weight_mean": float(
                old_inner_weights[sel_idx].mean().item()
            ),
            "saba_outer_update_abs_mean": float(outer_beneficial.abs().mean().item()),
            "fisher_residual": self.last_residual,
            "fisher_trace": float(self.F.diagonal().mean().item()),
            "fisher_updates": self.f_updates,
        }
        return sel_idx, scores, old_inner_weights[sel_idx], diagnostics

    # -- unchanged API -----------------------------------------------------

    @torch.no_grad()
    def weights(self, train_idx: torch.Tensor, device: torch.device) -> torch.Tensor:
        idx = train_idx.to(self.cache_device, dtype=torch.long)
        logits = self.outer_logits[idx].to(device, dtype=torch.float32)
        _, inner, _ = self._raw_and_inner_weights(logits)
        return inner

    @torch.no_grad()
    def apply_feedback(self, selected_idx: torch.Tensor, reduction: float) -> None:
        reduction = float(reduction)
        if self.steps <= 1:
            advantage = reduction
            self.val_reduction_ema = reduction
        else:
            advantage = reduction - self.val_reduction_ema
            self.val_reduction_ema = (
                self.feedback_beta * self.val_reduction_ema
                + (1.0 - self.feedback_beta) * reduction
            )
        if self.feedback_lr == 0.0:
            return
        idx = selected_idx.to(self.cache_device, dtype=torch.long)
        self.outer_logits[idx].add_(self.feedback_lr * advantage).clamp_(
            -self.logit_clip, self.logit_clip
        )


# ---------------------------------------------------------------------------
# Fisher initialization pass
# ---------------------------------------------------------------------------


def _init_fisher(model, train_ds, indices, projector, args, device, whitener=None):
    """One pass over `indices` accumulating F = (1/M) sum_i g_i g_i^T.

    Not wrapped in no_grad: `_scoring_backward` needs autograd. `_project_grads`
    is itself no_grad and returns detached factors, so the accumulation below
    builds no graph.

    All logits are zero at initialisation so every a_i = 1; the EMA takes over
    from here. Mirrors `_init_cache` on the validation side, and exists because
    F gains rank <= |B| per update and would otherwise be rank-deficient for the
    first ~D_proj/|B| steps.
    """
    was_train = model.training
    model.eval()

    M = len(indices)
    cs = max(1, args.saga_chunk_size)
    F = None
    seen = 0
    for s in range(0, M, cs):
        chunk = indices[s : s + cs]
        bx, by, _, _ = torch.utils.data.default_collate(
            [train_ds[int(i)] for i in chunk]
        )
        bx = bx.float().to(device)
        by = by.float().to(device)
        model.zero_grad(set_to_none=True)
        caches, _ = _scoring_backward(model, bx, by, args.pred_len)
        G = _project_grads(caches, bx.shape[0], bx.shape[2], projector, whitener)
        del caches
        if G is None:
            continue
        Fc = G.t() @ G
        F = Fc if F is None else (F + Fc)
        seen += G.shape[0]
        if (s // cs) % 20 == 0:
            print(f"    fisher init {min(s + cs, M):,}/{M:,}", flush=True)

    model.zero_grad(set_to_none=True)
    if was_train:
        model.train()
    if F is None or seen == 0:
        return None
    return F / seen


# ---------------------------------------------------------------------------
# Selection (identical to train_greats_saba.select_by_saba_ghost)
# ---------------------------------------------------------------------------


def select_by_saba_ghost(
    model,
    train_batch,
    train_idx,
    val_batch,
    val_idx,
    cache,
    projector,
    saba_state,
    args,
    device,
    whitener=None,
):
    was_train = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    bx_tr, by_tr, bxm_tr, bym_tr = train_batch
    bx_va, by_va, _, _ = val_batch
    B_tr, B_va = bx_tr.shape[0], bx_va.shape[0]
    n_vars = bx_tr.shape[2]

    bx_tr_d = bx_tr.float().to(device)
    by_tr_d = by_tr.float().to(device)
    bx_va_d = bx_va.float().to(device)
    by_va_d = by_va.float().to(device)
    bx_all = torch.cat([bx_tr_d, bx_va_d], dim=0)
    by_all = torch.cat([by_tr_d, by_va_d], dim=0)

    caches, out_all = _scoring_backward(model, bx_all, by_all, args.pred_len)
    G = _project_grads(caches, B_tr + B_va, n_vars, projector, whitener)
    del caches
    tgt_va = by_va_d[:, -args.pred_len :, :]
    val_loss_before = ((out_all[B_tr:] - tgt_va) ** 2).mean().item()

    k = max(1, min(int(round(args.selection_ratio * B_tr)), B_tr))
    if G is None:
        scores = torch.zeros(B_tr, device=device)
        sel_idx = torch.arange(k, device=device)
        sample_weights = torch.ones(k, device=device)
        saba_diag = {}
    else:
        G_tr, G_va = G[:B_tr], G[B_tr:]
        if args.no_saga:
            g_hat = G_va.mean(dim=0)
        else:
            g_hat = cache.estimate(val_idx, G_va).to(G_tr.device)
            cache.update(val_idx, G_va)

        saba_diag = {}
        if args.saba:
            sel_idx, scores, sample_weights, saba_diag = saba_state.step(
                train_idx,
                G_tr,
                g_hat,
                k=k,
                weight_score_scale=args.saba_weight_score_scale,
            )
        else:
            scores = G_tr @ g_hat
            sel_idx = torch.topk(scores, k=k, largest=True).indices
            sample_weights = torch.ones(k, device=G_tr.device)

    if was_train:
        model.train()

    idx_cpu = sel_idx.cpu()

    def _sel(t):
        return t[idx_cpu] if isinstance(t, torch.Tensor) else t

    selected = (_sel(bx_tr), _sel(by_tr), _sel(bxm_tr), _sel(bym_tr))
    selected_train_idx = train_idx[idx_cpu]
    diagnostics = {
        "val_loss_before": float(val_loss_before),
        "score_mean": float(scores.mean().item()),
        "score_max": float(scores.max().item()),
        "saba_v_norm": saba_state.v_norm if args.saba else 0.0,
        "saba_h_mean": saba_state.h_mean if args.saba else 0.0,
    }
    if G is not None and args.saba:
        diagnostics.update(saba_diag)
    return sel_idx, selected, selected_train_idx, sample_weights.detach(), diagnostics


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def build_args():
    p = argparse.ArgumentParser(
        description="CATS — SABA with a fixed-size projected Fisher matrix"
    )
    # Data
    p.add_argument("--data", type=str, nargs="+", default=["ETTh1"])
    p.add_argument("--greats_data", type=str, nargs="+", default=["ETTh1"])
    p.add_argument("--features", type=str, default="M")
    p.add_argument("--target", type=str, default="OT")
    p.add_argument("--seq_len", type=int, default=96)
    p.add_argument("--label_len", type=int, default=48)
    p.add_argument("--pred_len", type=int, default=96)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument(
        "--cache_dir", type=str, default=os.path.expanduser("~/.cache/tsfm_data")
    )
    p.add_argument("--dataset_path", type=str, default=None)
    p.add_argument("--univariate", action="store_true")
    p.add_argument("--channels", type=int, nargs="+", default=None)
    p.add_argument("--downsample", type=float, default=None)
    p.add_argument("--downsample_seed", type=int, default=42)
    p.add_argument("--random", action="store_true")
    p.add_argument("--select_ratio", type=float, default=None)

    # SAGA (validation side — unchanged)
    p.add_argument("--saga_pool_size", type=int, default=2048)
    p.add_argument("--saga_init_size", type=int, default=2048)
    p.add_argument("--saga_batch_size", type=int, default=32)
    p.add_argument("--saga_chunk_size", type=int, default=64)
    p.add_argument(
        "--saga_proj_rank",
        type=int,
        default=16,
        help="Sketch rank r. D_proj grows as r^2, so the Fisher "
        "matrix grows as r^4 — this is the knob that decides "
        "whether this variant is cheaper than the old cache.",
    )
    p.add_argument("--saga_seed", type=int, default=1234)
    p.add_argument(
        "--saga_cache_device", type=str, default="cpu", choices=["cpu", "gpu"]
    )
    p.add_argument("--saga_resync_every", type=int, default=500)
    p.add_argument("--no_saga", action="store_true")

    # Whitening
    p.add_argument("--whiten", action="store_true")
    p.add_argument("--whiten_damping", type=float, default=1e-3)
    p.add_argument("--whiten_est_size", type=int, default=512)

    # SABA
    p.add_argument("--saba", action="store_true")
    p.add_argument("--saba_damping", type=float, default=1e-3)
    p.add_argument(
        "--saba_v_lr",
        type=float,
        default=0.05,
        help="Only used with --fisher_solve iterate.",
    )
    p.add_argument("--saba_outer_lr", type=float, default=0.05)
    p.add_argument("--saba_logit_clip", type=float, default=8.0)
    p.add_argument("--saba_weight_score_scale", type=float, default=0.1)
    p.add_argument("--saba_feedback_lr", type=float, default=0.0)
    p.add_argument("--track_val_reduction", action="store_true")
    # accepted and ignored, so existing command lines keep working
    p.add_argument(
        "--saba_cache_dtype",
        choices=["float16", "float32"],
        default="float16",
        help="(unused — there is no per-sample table)",
    )
    p.add_argument(
        "--saba_max_cache_gb",
        type=float,
        default=8.0,
        help="(unused — see --fisher_max_gb)",
    )
    p.add_argument(
        "--saba_resync_every",
        type=int,
        default=500,
        help="(unused — F has no incremental sum to drift)",
    )

    # --- Fisher ---
    p.add_argument(
        "--fisher_beta",
        type=float,
        default=0.01,
        help="EMA decay for F. Effective support ~ (2-beta)/beta "
        "batches (200 at the default). Larger = fresher and "
        "noisier.",
    )
    p.add_argument(
        "--fisher_solve",
        type=str,
        default="exact",
        choices=["exact", "cg", "iterate"],
        help="exact: Cholesky solve of (F+lam I)v=-g_val each step "
        "(~1.2 GFLOP at rank 8). cg: conjugate gradients, "
        "matvecs only, for larger ranks. iterate: the original "
        "one-gradient-step-per-training-step rule, for A/B.",
    )
    p.add_argument(
        "--fisher_solve_every",
        type=int,
        default=1,
        help="With --fisher_solve exact, re-solve every N steps and "
        "reuse v in between (amortises the Cholesky).",
    )
    p.add_argument("--fisher_cg_iters", type=int, default=20)
    p.add_argument(
        "--fisher_update_every",
        type=int,
        default=1,
        help="Accumulate into F every N steps (F moves slowly; "
        "raise this with a larger --fisher_beta to save compute).",
    )
    p.add_argument(
        "--fisher_init_size",
        type=int,
        default=2048,
        help="Training windows in the one-off pass that seeds F "
        "(0 = skip; F then needs ~D_proj/batch steps to reach "
        "full rank).",
    )
    p.add_argument(
        "--fisher_batch_mix",
        type=float,
        default=0.0,
        help="c in Hv = (1-c) F_ema v + c F_batch v. 0 = pure EMA "
        "(low variance, stale), 1 = this batch only (unbiased, "
        "noisy). The A1 bias-variance knob.",
    )
    p.add_argument("--fisher_max_gb", type=float, default=8.0)
    p.add_argument(
        "--fisher_log_every",
        type=int,
        default=0,
        help="Log lambda_max(F) by power iteration every N steps "
        "(0 = never). Cheap, and the stability check the "
        "iterate path never had.",
    )

    # GREATS
    p.add_argument("--selection_ratio", type=float, default=0.5)
    p.add_argument("--greats_start_step", type=int, default=0)

    # Training
    p.add_argument("--train_epochs", type=int, default=10)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument(
        "--checkpoints", type=str, default=os.path.join(MODEL_DIR, "checkpoints")
    )
    p.add_argument("--ckpt", type=str, default="best_e1")

    # Model
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--d_ff", type=int, default=256)
    p.add_argument("--n_heads", type=int, default=16)
    p.add_argument("--d_layers", type=int, default=3)
    p.add_argument("--patch_len", type=int, default=24)
    p.add_argument("--stride", type=int, default=24)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--QAM_start", type=float, default=0.1)
    p.add_argument("--QAM_end", type=float, default=0.2)
    p.add_argument("--query_independence", action="store_true")
    p.add_argument("--store_attn", action="store_true")
    p.add_argument("--padding_patch", type=str, default="end")
    p.add_argument("--gpu", type=int, default=0)

    add_range_args(p)
    add_loader_args(p)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train(args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    print("Loading training data ...", flush=True)
    train_ds, base_train_loader = _data_provider(args, "train")
    train_loader = _make_indexed_loader(base_train_loader, train_ds, args)
    print(
        f"  train samples : {len(train_ds):,}  ({len(train_loader)} batches)",
        flush=True,
    )

    print("Building model ...", flush=True)
    model = build_model(args, train_ds.enc_in).to(device)
    print(f"  enc_in={train_ds.enc_in}  device={device}", flush=True)

    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = OneCycleLR(
        optimizer,
        max_lr=args.learning_rate,
        steps_per_epoch=len(train_loader),
        epochs=args.train_epochs,
    )

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, "config.json")
    with open(cfg_path, "w") as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f"Config saved → {cfg_path}", flush=True)

    tee = _Tee(os.path.join(args.checkpoints, "log.txt"))
    log_every = max(1, len(train_loader) // 100)

    # --- validation-side SAGA (unchanged) ---------------------------------
    print("Preparing SAGA validation pool ...", flush=True)
    val_ds, pool = _build_val_pool(args)
    N = len(pool)
    print(
        f"  val split={len(val_ds):,}  pool N={N:,}  |B_t|={args.saga_batch_size}",
        flush=True,
    )

    projector = _GradProjector(args.saga_proj_rank, args.saga_seed, device)
    cache_device = device if args.saga_cache_device == "gpu" else torch.device("cpu")

    saba_state = _FisherSABAState(
        n_train=len(train_ds),
        device=device,
        cache_device=cache_device,
        beta=args.fisher_beta,
        v_lr=args.saba_v_lr,
        outer_lr=args.saba_outer_lr,
        damping=args.saba_damping,
        logit_clip=args.saba_logit_clip,
        feedback_lr=args.saba_feedback_lr,
        solve=args.fisher_solve,
        solve_every=args.fisher_solve_every,
        update_every=args.fisher_update_every,
        cg_iters=args.fisher_cg_iters,
        batch_mix=args.fisher_batch_mix,
        max_gb=args.fisher_max_gb,
    )

    whitener = (
        _estimate_whitener(model, val_ds, pool, args, device) if args.whiten else None
    )

    if args.no_saga:
        cache = None
        print(
            "  --no_saga: control variate disabled, using plain batch mean", flush=True
        )
    else:
        if args.saga_init_size < N:
            raise ValueError(
                "Exact validation SAGA requires --saga_init_size >= the selected "
                f"pool size ({N}); got {args.saga_init_size}."
            )
        cache = _init_cache(
            model, val_ds, pool, projector, args, device, cache_device, whitener
        )

    # --- seed F -----------------------------------------------------------
    if args.saba and args.fisher_init_size > 0:
        m = min(args.fisher_init_size, len(train_ds))
        rng = np.random.default_rng(args.saga_seed + 7)
        init_idx = np.sort(rng.choice(len(train_ds), m, replace=False))
        print(f"Seeding Fisher from {m:,} training windows ...", flush=True)
        F0 = _init_fisher(model, train_ds, init_idx, projector, args, device, whitener)
        if F0 is not None:
            saba_state.seed(F0)
            print(f"  F seeded: trace/D={float(F0.diagonal().mean()):.4e}", flush=True)

    val_rng = torch.Generator().manual_seed(args.saga_seed + 2)

    global_step = 0
    loss_records = []

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, indexed_batch in enumerate(train_loader, 1):
                *batch_parts, train_idx = indexed_batch
                train_batch = tuple(batch_parts)
                greats_active = global_step >= args.greats_start_step
                selection_diag = None
                feedback_batch = None
                feedback_loss_before = None
                selected_train_idx = None
                selected_weights = None

                if greats_active:
                    k = min(args.saga_batch_size, N)
                    draw = torch.randperm(N, generator=val_rng)
                    val_idx = draw[:k]
                    val_batch = _collate(val_ds, pool[val_idx])

                    (
                        _,
                        train_batch,
                        selected_train_idx,
                        selected_weights,
                        selection_diag,
                    ) = select_by_saba_ghost(
                        model,
                        train_batch,
                        train_idx,
                        val_batch,
                        val_idx,
                        cache,
                        projector,
                        saba_state,
                        args,
                        device,
                        whitener,
                    )
                    if args.track_val_reduction:
                        if N >= 2 * k:
                            fb_idx = draw[k : 2 * k]
                        else:
                            fb_idx = torch.randperm(N, generator=val_rng)[:k]
                        feedback_batch = _collate(val_ds, pool[fb_idx])
                        feedback_loss_before = _validation_batch_loss(
                            model, feedback_batch, args, device
                        )
                else:
                    ratio = getattr(args, "select_ratio", None)
                    if ratio is not None and ratio < 1.0:
                        train_batch = _random_select(train_batch, ratio)

                optimizer.zero_grad()
                if greats_active and args.saba and selected_weights is not None:
                    loss = _weighted_training_loss(
                        model, train_batch, selected_weights, device, args
                    )
                else:
                    loss = training_step(model, train_batch, device, args)
                loss.backward()
                optimizer.step()
                scheduler.step()

                val_loss_reduction = None
                if (
                    greats_active
                    and args.track_val_reduction
                    and feedback_batch is not None
                    and selection_diag is not None
                ):
                    val_loss_after = _validation_batch_loss(
                        model, feedback_batch, args, device
                    )
                    val_loss_reduction = feedback_loss_before - val_loss_after
                    if args.saba and selected_train_idx is not None:
                        saba_state.apply_feedback(
                            selected_train_idx, val_loss_reduction
                        )

                if (
                    args.saba
                    and args.fisher_log_every
                    and global_step % args.fisher_log_every == 0
                    and saba_state.ready
                ):
                    saba_state.last_lmax = saba_state.lambda_max()

                loss_val = loss.item()
                epoch_losses.append(loss_val)
                global_step += 1

                rec = {
                    "global_step": global_step,
                    "epoch": epoch,
                    "step": step,
                    "loss": loss_val,
                    "lr": float(scheduler.get_last_lr()[0]),
                    "greats_active": greats_active,
                    "val_loss_reduction": val_loss_reduction,
                    "fisher_lmax": saba_state.last_lmax,
                }
                if selection_diag is not None:
                    rec.update(selection_diag)
                loss_records.append(rec)

                if step % log_every == 0 or step == len(train_loader):
                    status = "on" if greats_active else "warmup"
                    extra = ""
                    if selection_diag is not None and args.saba:
                        extra = (
                            f"  |v|={selection_diag.get('saba_v_norm', 0):.3e}"
                            f"  res={selection_diag.get('fisher_residual', float('nan')):.2e}"
                        )
                    if val_loss_reduction is not None:
                        extra += f"  val_delta={val_loss_reduction:+.6f}"
                    mode = "SAGA" if not args.no_saga else "plain"
                    if args.whiten:
                        mode += "+whiten"
                    if args.saba:
                        mode += f"+FisherSABA({args.fisher_solve})"
                    print(
                        f"  Epoch {epoch}  step {step}/{len(train_loader)}"
                        f"  loss={np.mean(epoch_losses):.4f}"
                        f"  [{mode} {status}]{extra}",
                        flush=True,
                    )

            ckpt_path = os.path.join(args.checkpoints, f"best_e{epoch}.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(
                f"Epoch {epoch}/{args.train_epochs}"
                f"  train={np.mean(epoch_losses):.4f}  -> {ckpt_path}",
                flush=True,
            )

        print("Done.", flush=True)
    finally:
        tee.close()

    if args.saba and saba_state.ready:
        print(
            f"Fisher: {saba_state.F.shape[0]}x{saba_state.F.shape[0]}"
            f"  updates={saba_state.f_updates}"
            f"  final trace/D={float(saba_state.F.diagonal().mean()):.4e}"
            f"  lambda_max={saba_state.lambda_max():.4e}",
            flush=True,
        )

    loss_path = os.path.join(args.checkpoints, "loss_log.json")
    with open(loss_path, "w") as f:
        json.dump({"config": vars(args), "steps": loss_records}, f, default=str)
    print(f"Loss log saved → {loss_path}", flush=True)

    return model


if __name__ == "__main__":
    train(build_args())
