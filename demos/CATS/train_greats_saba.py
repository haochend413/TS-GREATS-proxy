#!/usr/bin/env python3
"""GREATS with exact validation SAGA and a consistent reduced-space SABA hybrid.

The validation guide uses an exact finite-sum SAGA table over a fixed validation
pool.  The SABA state solves the projected linear system ``Hv = -g_val`` with a
training-side SAGA table, persistent sample logits, weighted empirical-Fisher
terms, and same-state updates.  The current model update uses the *old* sample
weights, while the newly computed logits are committed for future iterations.

This remains a practical reduced-space hybrid rather than theorem-level global
SABA: projected ghost gradients are used for the hypergradient system, while the
model parameters are updated by Adam on the selected weighted minibatch.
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

from data_provider import multi_data_provider, univariate_data_provider, add_range_args, add_loader_args
from train_greats import (
    _data_provider,
    _register_scoring_hooks,
    _to_bth,
)

import importlib.util as _ilu

_spec = _ilu.spec_from_file_location("cats_train", os.path.join(MODEL_DIR, "train.py"))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model = _cats_train.build_model
training_step = _cats_train.training_step
_Tee = _cats_train._Tee
_random_select = _cats_train._random_select


class _IndexedDataset(torch.utils.data.Dataset):
    """Expose stable training-set indices without changing the underlying samples."""

    def __init__(self, dataset):
        self.dataset = dataset
        for name in ("enc_in", "data_x", "data_y", "scaler"):
            if hasattr(dataset, name):
                setattr(self, name, getattr(dataset, name))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        if not isinstance(sample, (tuple, list)) or len(sample) != 4:
            raise RuntimeError(
                "Expected the base time-series dataset to return four tensors."
            )
        return (*sample, int(index))


def _make_indexed_loader(base_loader, dataset, args):
    """Rebuild the train loader so every batch includes stable sample IDs."""
    return torch.utils.data.DataLoader(
        _IndexedDataset(dataset),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=getattr(base_loader, "drop_last", False),
        pin_memory=getattr(base_loader, "pin_memory", False),
        persistent_workers=(args.num_workers > 0),
    )


# ---------------------------------------------------------------------------
# Random projection
# ---------------------------------------------------------------------------


class _GradProjector:
    """Fixed random sketches that preserve gradient inner products in expectation.

    One projection matrix is created lazily per (layer, call, axis) and then
    reused for the entire run, so representations written to the cache at
    different steps live in the same space.

    Entries are drawn from N(0, 1/r), which gives E[P P^T] = I and therefore
    E[<P^T x, P^T y>] = <x, y> for the vector case, and
    E[<P_a^T C P_b, P_a^T D P_b>] = <C, D> for the Linear outer-product case.
    """

    def __init__(self, rank: int, seed: int, device: torch.device):
        self.rank = rank
        self.device = device
        self._mats: dict = {}
        self._gen = torch.Generator(device="cpu").manual_seed(seed)

    def _matrix(self, key, dim_in: int) -> torch.Tensor:
        """[dim_in, r] projection for `key`, created on first use."""
        mat = self._mats.get(key)
        if mat is None:
            r = min(self.rank, dim_in)
            mat = torch.randn(dim_in, r, generator=self._gen, dtype=torch.float32) / (
                r**0.5
            )
            mat = mat.to(self.device)
            self._mats[key] = mat
        return mat

    def project_outer(self, key, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """Sketch the per-sample Linear weight gradient C = A^T B (summed over T).

        A: [B, T, H_in]   B: [B, T, H_out]   ->   [B, r_a * r_b]
        """
        P_a = self._matrix((key, "a"), A.shape[-1])
        P_b = self._matrix((key, "b"), B.shape[-1])
        A_p = A @ P_a  # [B, T, r_a]
        B_p = B @ P_b  # [B, T, r_b]
        C = torch.einsum("btr,bts->brs", A_p, B_p)  # [B, r_a, r_b]
        return C.reshape(C.shape[0], -1)

    def project_vec(self, key, v: torch.Tensor) -> torch.Tensor:
        """Sketch a per-sample vector gradient (bias / LayerNorm). [B, H] -> [B, r]."""
        return v @ self._matrix((key, "v"), v.shape[-1])


@torch.no_grad()
def _iter_layer_parts(caches: dict, B_total: int, n_vars: int):
    """Yield every scored gradient contribution, in a deterministic order.

    Yields (key, kind, payload) where kind is either

        'outer' -> payload (A, B), the factors of a Linear weight gradient A^T B
        'vec'   -> payload v,      a per-sample vector gradient (bias / LayerNorm)

    Both the projection and the whitening statistics walk this same generator, so
    keys and ordering cannot drift apart between the two -- which they must not,
    since a whitening factor is only meaningful applied to the part it was
    estimated from.
    """
    for mid, cache in caches.items():
        mod = cache.module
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
            A_n = A_n.float()
            B_n = B_n.float()

            if isinstance(mod, nn.Linear):
                yield (mid, ci, "w"), "outer", (A_n, B_n)
                if mod.bias is not None:
                    yield (mid, ci, "b"), "vec", B_n.sum(1)

            elif isinstance(mod, nn.LayerNorm):
                m = A_n.mean(-1, keepdim=True)
                v = A_n.var(-1, unbiased=False, keepdim=True)
                xh = (A_n - m) / (v + mod.eps).sqrt()
                yield (mid, ci, "w"), "vec", (B_n * xh).sum(1)
                if mod.bias is not None:
                    yield (mid, ci, "b"), "vec", B_n.sum(1)


@torch.no_grad()
def _project_grads(
    caches: dict,
    B_total: int,
    n_vars: int,
    projector: _GradProjector,
    whitener: "_KFACWhitener | None" = None,
) -> torch.Tensor | None:
    """Sketched per-sample gradient representation for every sample in the batch.

    Concatenates each scored layer's projected contribution into one flat vector
    per sample.  Layer/call iteration order is deterministic, so the resulting
    dimension and layout are stable across calls.

    When `whitener` is supplied, each part is scaled by D^{-1/2} *before* the
    projection.  Since <g_i, D^{-1} g_val> = <D^{-1/2} g_i, D^{-1/2} g_val>, the
    resulting projected inner products already carry the preconditioning, and the
    SAGA cache / control variate keep working unchanged -- just in the whitened
    metric.  This keeps the curvature estimate at full parameter resolution
    instead of collapsing it to per-layer scale the way projected-space
    preconditioning does.

    Returns [B_total, D_proj], or None if no compatible layers were captured.
    """
    parts: list = []

    for key, kind, payload in _iter_layer_parts(caches, B_total, n_vars):
        if kind == "outer":
            A_n, B_n = payload
            if whitener is not None:
                A_n, B_n = whitener.whiten_outer(key, A_n, B_n)
            parts.append(projector.project_outer(key, A_n, B_n))
        else:
            v = payload
            if whitener is not None:
                v = whitener.whiten_vec(key, v)
            parts.append(projector.project_vec(key, v))

    if not parts:
        return None
    return torch.cat(parts, dim=1)  # [B_total, D_proj]


# ---------------------------------------------------------------------------
# KFAC-style whitening in the original (unprojected) gradient space
# ---------------------------------------------------------------------------


class _KFACWhitener:
    """Diagonal curvature at full parameter resolution, applied before projection.

    Motivation.  Estimating a curvature diagonal never requires storing per-sample
    gradients -- E[g^2] is a streaming statistic, so it accumulates into a buffer
    the size of the parameter space and each sample's contribution is discarded
    immediately.  What forces the *projection* is only the SAGA cache, which must
    hold N of these vectors.  Preconditioning in projected space is therefore
    solving the wrong problem, and does so badly: a dense sketch makes the
    projected second moment flat within each layer block, leaving nothing finer
    than per-layer scale (see _ProjectedSABAState).

    Whitening before projection avoids that entirely, via

        <g_i, D^-1 g_val> = <D^-1/2 g_i, D^-1/2 g_val>

    so the projected inner products carry the preconditioning and D never has to
    be projected at all.

    Structure.  For a Linear weight gradient C = A^T B we use the KFAC-style
    factorization D[h,k] ~= d_a[h] * d_b[k], with

        d_a[h] = E_i[ sum_t A[i,t,h]^2 ]     d_b[k] = E_i[ sum_t B[i,t,k]^2 ]

    This is what makes the whole thing free: since C = A^T B, scaling column h of
    A by d_a[h]^-1/2 and column k of B by d_b[k]^-1/2 produces exactly
    D^-1/2 (*) C, so the existing Kronecker sketch runs on the scaled activations
    at zero extra cost -- C is never materialized.  The factorization assumes A
    and B statistics are separable, which is the standard KFAC approximation.

    Vector gradients (biases, LayerNorm) need no factorization: their diagonal
    E[v^2] is a single vector of the same length, so those parts are whitened
    exactly.

    Freezing.  Factors are estimated once and then frozen.  This is not optional:
    the SAGA cache holds h_i written at earlier steps, and if D drifted, then
    h_i would be whitened by D_t while g_i is whitened by D_t', so g_i - h_i
    would mix metrics -- structurally the same silent corruption as the
    loss-scaling issue.  Curvature scale moves slowly, so a frozen D costs little.
    """

    def __init__(self, damping: float = 1e-3):
        self.damping = float(damping)
        self._sum: dict = {}  # key -> tensor | (tensor, tensor) of squared sums
        self._n = 0  # samples accumulated
        self.frozen = False
        self._scale: dict = {}  # key -> inverse-sqrt factors, set by freeze()

    # -- estimation -------------------------------------------------------

    @torch.no_grad()
    def accumulate(self, caches: dict, B_total: int, n_vars: int) -> None:
        """Fold one batch's second moments into the running factors."""
        if self.frozen:
            raise RuntimeError("Whitener already frozen; cannot accumulate further.")
        for key, kind, payload in _iter_layer_parts(caches, B_total, n_vars):
            if kind == "outer":
                A_n, B_n = payload
                # sum over T, then over batch -> [H] and [K]
                a_sq = A_n.square().sum(dim=1).sum(dim=0)
                b_sq = B_n.square().sum(dim=1).sum(dim=0)
                prev = self._sum.get(key)
                if prev is None:
                    self._sum[key] = (a_sq, b_sq)
                else:
                    self._sum[key] = (prev[0] + a_sq, prev[1] + b_sq)
            else:
                v_sq = payload.square().sum(dim=0)  # [H]
                prev = self._sum.get(key)
                self._sum[key] = v_sq if prev is None else prev + v_sq
        self._n += B_total

    @torch.no_grad()
    def freeze(self) -> None:
        """Convert running sums to damped inverse-sqrt scales, then lock."""
        if self._n == 0:
            raise RuntimeError("Whitener has no accumulated statistics to freeze.")

        def _inv_sqrt(d: torch.Tensor) -> torch.Tensor:
            d = d / self._n
            # Relative damping: scale-free, so the flag means the same thing
            # whatever magnitude the gradients happen to have.
            eps = self.damping * d.mean().clamp(min=1e-30)
            return (d + eps).rsqrt()

        for key, val in self._sum.items():
            if isinstance(val, tuple):
                self._scale[key] = (_inv_sqrt(val[0]), _inv_sqrt(val[1]))
            else:
                self._scale[key] = _inv_sqrt(val)
        self._sum.clear()
        self.frozen = True

    # -- application ------------------------------------------------------

    def _get(self, key):
        s = self._scale.get(key)
        if s is None:
            raise RuntimeError(
                f"No whitening factor for {key}. The set of scored layer parts "
                f"changed between estimation and use, so cached representations "
                f"would live in inconsistent metrics."
            )
        return s

    @torch.no_grad()
    def whiten_outer(self, key, A: torch.Tensor, B: torch.Tensor):
        """Scale the factors so that A^T B becomes D^-1/2 (*) (A^T B)."""
        s_a, s_b = self._get(key)
        return A * s_a, B * s_b

    @torch.no_grad()
    def whiten_vec(self, key, v: torch.Tensor) -> torch.Tensor:
        return v * self._get(key)

    @property
    def n_factors(self) -> int:
        return len(self._scale)


# ---------------------------------------------------------------------------
# Per-sample loss whose gradient is batch-size independent
# ---------------------------------------------------------------------------


def _scoring_backward(model, bx, by, pred_len):
    """Forward + backward with a batch-size-independent loss.

    Uses sum-over-samples of each sample's own mean loss, so the gradient
    attributed to sample i is exactly d(mean MSE of sample i)/d(theta) with no
    1/B_total factor.  This is what makes representations comparable between
    the large init pass and the small per-step passes.

    Returns (caches, out) with hooks already removed and grads cleared.
    """
    handles, caches = _register_scoring_hooks(model)
    out = model(bx)[:, -pred_len:, :]
    tgt = by[:, -pred_len:, :]
    loss = ((out - tgt) ** 2).mean(dim=(1, 2)).sum()
    loss.backward()
    for h in handles:
        h.remove()
    model.zero_grad(set_to_none=True)
    return caches, out.detach()


# ---------------------------------------------------------------------------
# SAGA cache
# ---------------------------------------------------------------------------


class _SAGACache:
    """Persistent per-validation-sample gradient cache with a running mean.

    Entries start uninitialized; `count` tracks how many have ever been written,
    and `h_bar` is the mean over exactly those.  This lets --saga_init_size be
    smaller than the pool: the cache warms up as more of the pool gets sampled,
    and the estimator degrades gracefully to the plain batch mean when nothing
    relevant is cached yet.
    """

    def __init__(self, n: int, dim: int, device: torch.device, resync_every: int = 500):
        self.h = torch.zeros(n, dim, dtype=torch.float32, device=device)
        self.h_sum = torch.zeros(dim, dtype=torch.float32, device=device)
        self.init = torch.zeros(n, dtype=torch.bool, device=device)
        self.count = 0
        self.device = device
        # h_sum is maintained incrementally, so fp32 rounding accumulates over a
        # long run; periodically recompute it exactly from the cache.
        self._resync_every = resync_every
        self._updates = 0

    @torch.no_grad()
    def resync(self) -> None:
        """Recompute h_sum exactly from the cached entries, clearing drift."""
        self.h_sum = (
            self.h[self.init].sum(dim=0) if self.count else torch.zeros_like(self.h_sum)
        )

    @property
    def h_bar(self) -> torch.Tensor:
        if self.count == 0:
            return torch.zeros_like(self.h_sum)
        return self.h_sum / self.count

    @torch.no_grad()
    def estimate(self, idx: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """SAGA control-variate estimate of the full-validation gradient.

            g_hat = h_bar + mean_{i in B_t, cached} [ g_i - h_i ]

        The correction averages only over entries that actually have a cached
        value; uncached samples carry no information about drift.  With an empty
        cache this returns the plain batch mean, i.e. ordinary GREATS.
        """
        idx = idx.to(self.device)
        g = g.to(self.device)
        known = self.init[idx]
        if self.count == 0 or not bool(known.any()):
            return g.mean(dim=0)
        delta = g[known] - self.h[idx[known]]
        return self.h_bar + delta.mean(dim=0)

    @torch.no_grad()
    def update(self, idx: torch.Tensor, g: torch.Tensor) -> None:
        """Write g_i into the cache and fold the change into the running sum.

        Handles first-time writes (which grow `count`) and refreshes of existing
        entries (which do not) in one pass, keeping h_sum exactly equal to the
        sum over initialized entries.
        """
        if g.shape[1] != self.h.shape[1]:
            raise RuntimeError(
                f"Representation dim changed: cache holds {self.h.shape[1]}, got "
                f"{g.shape[1]}. The projected layout must be identical across "
                f"passes for cached entries to be comparable."
            )
        idx = idx.to(self.device)
        g = g.to(self.device)
        known = self.init[idx]

        # Refreshed entries: h_sum changes by (new - old); count unchanged.
        if bool(known.any()):
            k = idx[known]
            self.h_sum += (g[known] - self.h[k]).sum(dim=0)

        # First-time entries: h_sum gains the new value; count grows.
        fresh = ~known
        if bool(fresh.any()):
            f = idx[fresh]
            self.h_sum += g[fresh].sum(dim=0)
            self.init[f] = True
            self.count += int(fresh.sum().item())

        self.h[idx] = g

        self._updates += 1
        if self._resync_every and self._updates % self._resync_every == 0:
            self.resync()


# ---------------------------------------------------------------------------
# Practical SABA state in projected gradient space
# ---------------------------------------------------------------------------


class _ProjectedSABAState:
    """Projected finite-sum SABA state for data weighting and selection.

    Let ``x_i`` be a persistent logit and define the positive inner coefficient

        a_i(x_i) = sigmoid(x_i) / sigmoid(0) = 2 * sigmoid(x_i).

    This fixed rescaling starts every sample at weight one without introducing a
    batch-dependent normalization.  Consequently,

        da_i/dx_i = 2 * sigmoid(x_i) * (1 - sigmoid(x_i)).

    For a selected fraction ``k / B`` we use the stop-gradient inclusion factor
    ``B / k``.  Averaging the masked terms over the original batch is then
    exactly equivalent to averaging ``a_i * loss_i`` over the selected samples.
    The empirical-Fisher term cached for sample i is therefore

        q_i = mask_i * (B/k) * a_i * g_i * (g_i^T v).

    The logit direction is evaluated at the same old state:

        D_x,i = mask_i * (B/k) * a_i'(x_i) * g_i^T v.

    Gradient descent on x rewards ``-D_x,i``.  The model update for the current
    iteration uses ``a_i(x_i^t)``; the newly computed logits ``x_i^{t+1}`` are
    stored only for future iterations.

    The top-k mask is a non-differentiable data-selection decision and is treated
    as fixed inside one update.  This is a practical hybrid, not the paper's full
    global-variance-reduced update of the model parameter z.
    """

    _INITIAL_SIGMOID = 0.5

    def __init__(
        self,
        n_train: int,
        device: torch.device,
        cache_device: torch.device,
        v_lr: float = 0.05,
        outer_lr: float = 0.05,
        damping: float = 1e-3,
        cache_dtype: torch.dtype = torch.float16,
        logit_clip: float = 8.0,
        feedback_lr: float = 0.0,
        feedback_beta: float = 0.95,
        max_cache_gb: float = 8.0,
        resync_every: int = 500,
    ):
        self.n_train = int(n_train)
        self.device = device
        self.cache_device = cache_device
        self.v_lr = float(v_lr)
        self.outer_lr = float(outer_lr)
        self.damping = float(damping)
        self.cache_dtype = cache_dtype
        self.logit_clip = float(logit_clip)
        self.feedback_lr = float(feedback_lr)
        self.feedback_beta = float(feedback_beta)
        self.max_cache_gb = float(max_cache_gb)
        self.resync_every = int(resync_every)

        self.v = None
        self.hv_cache = None
        self.hv_sum = None
        self.outer_logits = torch.zeros(
            self.n_train, dtype=torch.float32, device=cache_device
        )
        self.steps = 0
        self.val_reduction_ema = 0.0
        self.last_damping = 0.0
        self.last_curvature_scale = 0.0

    def _allocate(self, dim: int):
        bytes_per = torch.tensor([], dtype=self.cache_dtype).element_size()
        needed_gb = self.n_train * dim * bytes_per / (1024**3)
        if needed_gb > self.max_cache_gb:
            raise MemoryError(
                f"Training H_i v SAGA table needs {needed_gb:.2f} GiB "
                f"({self.n_train} x {dim} x {bytes_per} bytes), exceeding "
                f"--saba_max_cache_gb={self.max_cache_gb}. Lower "
                "--saga_proj_rank, use float16, or raise the limit."
            )
        print(
            f"  SABA H_i v cache: {needed_gb:.2f} GiB on {self.cache_device}",
            flush=True,
        )
        self.v = torch.zeros(dim, dtype=torch.float32, device=self.device)
        # At v_0 = 0, q_i = H_i v_0 = 0 for every sample, even after weighting.
        self.hv_cache = torch.zeros(
            self.n_train,
            dim,
            dtype=self.cache_dtype,
            device=self.cache_device,
        )
        self.hv_sum = torch.zeros(dim, dtype=torch.float32, device=self.cache_device)

    @property
    def v_norm(self) -> float:
        return 0.0 if self.v is None else float(self.v.norm().item())

    @property
    def h_mean(self) -> float:
        if self.hv_sum is None:
            return 0.0
        return float((self.hv_sum / self.n_train).abs().mean().item())

    @staticmethod
    def _raw_and_inner_weights(logits: torch.Tensor):
        raw = torch.sigmoid(logits)
        inner = raw / _ProjectedSABAState._INITIAL_SIGMOID
        inner_jac = raw * (1.0 - raw) / _ProjectedSABAState._INITIAL_SIGMOID
        return raw, inner, inner_jac

    @torch.no_grad()
    def resync(self) -> None:
        """Make hv_sum exactly match the quantized cache contents."""
        if self.hv_cache is None:
            return
        self.hv_sum = self.hv_cache.to(dtype=torch.float32).sum(dim=0)

    @torch.no_grad()
    def step(
        self,
        train_idx: torch.Tensor,
        train_grads: torch.Tensor,
        g_val: torch.Tensor,
        k: int,
        weight_score_scale: float,
    ):
        """Rank, select, and commit one same-state reduced-space SABA update.

        Returns
        -------
        sel_idx:
            Positions selected from the current training batch.
        scores:
            Ranking scores evaluated using x_t and a v_t-based direction.  On
            the first step only, a one-step v probe gives a nonzero GREATS-like
            ranking, but the actual outer update still uses v_t = 0.
        selected_old_weights:
            ``a_i(x_i^t)`` for the selected samples.  These are the weights that
            must be used by the current model update.
        diagnostics:
            Scalar state diagnostics for logging.
        """
        train_idx_cache = train_idx.to(self.cache_device, dtype=torch.long)
        G = train_grads.to(self.device, dtype=torch.float32)
        g_val = g_val.to(self.device, dtype=torch.float32)
        if self.v is None:
            self._allocate(G.shape[1])
        if G.ndim != 2 or G.shape[1] != self.v.numel():
            raise RuntimeError("Projected gradient dimension changed during training.")
        if G.shape[0] != train_idx_cache.numel():
            raise RuntimeError(
                "Training IDs and projected gradients have different sizes."
            )

        batch_size = G.shape[0]
        k = max(1, min(int(k), batch_size))
        inclusion_scale = float(batch_size) / float(k)

        # Read x_t and v_t.  No state is mutated until every direction has been
        # evaluated from these old values.
        old_v = self.v
        old_logits = self.outer_logits[train_idx_cache].to(
            self.device, dtype=torch.float32
        )
        _, old_inner_weights, old_inner_jac = self._raw_and_inner_weights(old_logits)

        # A curvature scale that is nonzero even at v=0.  Unlike |Hv|, E[g^2]
        # contains information about H before the first linear-system step.
        all_curvature_scale = (old_inner_weights[:, None] * G.square()).mean()
        gval_scale = g_val.square().mean()
        probe_scale = torch.maximum(all_curvature_scale, gval_scale).clamp_min(1e-12)
        probe_damping = self.damping * probe_scale

        # Same-state outer direction.  At v_0=0 this is correctly zero.  We use
        # one provisional v step only for the first ranking so top-k is not an
        # arbitrary tie; it reduces to a chain-rule-scaled GREATS ranking.
        rank_v = old_v
        if self.steps == 0 and bool(torch.count_nonzero(old_v) == 0):
            rank_v = old_v - self.v_lr * (g_val + probe_damping * old_v)
        ranking_beneficial = -old_inner_jac * (G @ rank_v)

        scores = ranking_beneficial + float(weight_score_scale) * torch.log(
            old_inner_weights.clamp_min(1e-8)
        )
        sel_idx = torch.topk(scores, k=k, largest=True).indices

        mask = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        mask[sel_idx] = 1.0

        # The B/k factor makes mean_B(mask * B/k * a_i * loss_i) identical to
        # mean_selected(a_i * loss_i), which is exactly the model loss below.
        effective_inner_weights = mask * inclusion_scale * old_inner_weights
        effective_inner_jac = mask * inclusion_scale * old_inner_jac

        # Evaluate H_i(x_t) v_t with the same old state and the same effective
        # inner objective that the current model update will use.
        gv = G @ old_v
        hv_new = effective_inner_weights[:, None] * G * gv[:, None]
        hv_old = self.hv_cache[train_idx_cache].to(self.device, dtype=torch.float32)
        hv_mean = (self.hv_sum / self.n_train).to(self.device)
        hv_hat = hv_mean + (hv_new - hv_old).mean(dim=0)

        curvature_scale = (effective_inner_weights[:, None] * G.square()).mean()
        damping_reference = torch.maximum(curvature_scale, gval_scale).clamp_min(1e-12)
        damping_value = self.damping * damping_reference
        d_v = hv_hat + g_val + damping_value * old_v
        v_next = old_v - self.v_lr * d_v

        # D_x,i = mask * (B/k) * a_i'(x_i) * g_i^T v_t.  Descending in x
        # therefore adds the following beneficial direction.  Importantly this
        # uses old_v, not v_next, and only selected coordinates are changed.
        outer_beneficial = effective_inner_jac * (-(G @ old_v))
        new_logits = (old_logits + self.outer_lr * outer_beneficial).clamp(
            -self.logit_clip, self.logit_clip
        )

        # Refresh the SAGA memory only after hv_hat has been formed.  hv_sum is
        # updated with the *quantized stored value*, so it remains consistent
        # with a float16 cache rather than slowly drifting from it.
        hv_store = hv_new.to(self.cache_device, dtype=self.cache_dtype)
        hv_store_fp32 = hv_store.to(self.device, dtype=torch.float32)
        cache_delta = hv_store_fp32 - hv_old
        self.hv_sum += cache_delta.sum(dim=0).to(self.cache_device)
        self.hv_cache[train_idx_cache] = hv_store

        self.outer_logits[train_idx_cache] = new_logits.to(self.cache_device)
        self.v = v_next
        self.steps += 1
        self.last_damping = float(damping_value.item())
        self.last_curvature_scale = float(curvature_scale.item())

        if self.resync_every and self.steps % self.resync_every == 0:
            self.resync()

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
        }
        return sel_idx, scores, old_inner_weights[sel_idx], diagnostics

    @torch.no_grad()
    def weights(self, train_idx: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Return the actual positive inner coefficient a_i(x_i)."""
        idx = train_idx.to(self.cache_device, dtype=torch.long)
        logits = self.outer_logits[idx].to(device, dtype=torch.float32)
        _, inner, _ = self._raw_and_inner_weights(logits)
        return inner

    @torch.no_grad()
    def apply_feedback(self, selected_idx: torch.Tensor, reduction: float) -> None:
        """Use an independent validation batch to calibrate future logits."""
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


@torch.no_grad()
def _validation_batch_loss(model, val_batch, args, device) -> float:
    """Mean per-sample MSE on one fixed validation batch."""
    bx, by, _, _ = val_batch
    was_train = model.training
    model.eval()
    out = model(bx.float().to(device))[:, -args.pred_len :, :]
    tgt = by.float().to(device)[:, -args.pred_len :, :]
    loss = ((out - tgt) ** 2).mean().item()
    if was_train:
        model.train()
    return float(loss)


# ---------------------------------------------------------------------------
# Validation pool
# ---------------------------------------------------------------------------


def _build_val_pool(args):
    """Load the guiding (validation) split and pick the pool the cache covers."""
    guide_args = argparse.Namespace(**vars(args))
    guide_args.data = args.greats_data

    if getattr(args, "univariate", False):
        ds, _ = univariate_data_provider(guide_args, "val")
    else:
        ds, _ = multi_data_provider(guide_args, "val")

    n = len(ds)
    if args.saga_pool_size is not None and args.saga_pool_size < n:
        g = torch.Generator().manual_seed(args.saga_seed)
        pool = torch.randperm(n, generator=g)[: args.saga_pool_size].sort().values
    else:
        pool = torch.arange(n)
    return ds, pool


def _collate(ds, indices):
    return torch.utils.data.default_collate([ds[int(i)] for i in indices])


def _estimate_whitener(model, ds, pool, args, device):
    """Estimate and freeze the KFAC whitening factors on validation gradients.

    Runs before the cache init pass, because whitening must be applied *before*
    projection and therefore has to be fixed before a single cache entry is
    written.  Uses validation samples -- the same distribution the guiding
    gradient comes from -- and freezes immediately, so every representation ever
    written to the cache lives in one consistent metric.
    """
    whitener = _KFACWhitener(args.whiten_damping)
    n_est = min(args.whiten_est_size, len(pool))
    g = torch.Generator().manual_seed(args.saga_seed + 3)
    sel = torch.randperm(len(pool), generator=g)[:n_est].sort().values

    was_train = model.training
    model.eval()
    print(
        f"  whitening: estimating KFAC factors on {n_est} validation samples ...",
        flush=True,
    )

    for start in range(0, n_est, args.saga_chunk_size):
        chunk = sel[start : start + args.saga_chunk_size]
        bx, by, _, _ = _collate(ds, pool[chunk])
        bx = bx.float().to(device)
        by = by.float().to(device)

        model.zero_grad(set_to_none=True)
        caches, _ = _scoring_backward(model, bx, by, args.pred_len)
        whitener.accumulate(caches, bx.shape[0], bx.shape[2])
        del caches

    whitener.freeze()
    if was_train:
        model.train()
    print(
        f"  whitening: {whitener.n_factors} factor groups frozen "
        f"(damping={args.whiten_damping:g} relative)",
        flush=True,
    )
    return whitener


def _init_cache(model, ds, pool, projector, args, device, cache_device, whitener=None):
    """Seed the cache with one large validation pass, chunked to bound memory.

    This is the "1 large validation guiding at the first step" -- it gives h_bar
    a genuine full-validation direction before the small per-step batches start
    tracking its drift.

    D_proj is taken from the first chunk rather than a separate probe pass: it
    must match what the per-step passes produce, and _to_bth resolves each layer
    based on batch size, so measuring it on an unrepresentative batch could
    silently disagree with the real scoring passes.

    Returns the allocated and seeded _SAGACache.
    """
    n_init = min(args.saga_init_size, len(pool))
    if n_init <= 0:
        raise ValueError("--saga_init_size must be >= 1 to seed the cache")

    g = torch.Generator().manual_seed(args.saga_seed + 1)
    sel = torch.randperm(len(pool), generator=g)[:n_init].sort().values

    was_train = model.training
    model.eval()  # dropout off, as in every scoring pass
    print(
        f"  SAGA init: computing {n_init} validation gradients "
        f"in chunks of {args.saga_chunk_size} ...",
        flush=True,
    )

    cache = None
    for start in range(0, n_init, args.saga_chunk_size):
        chunk = sel[start : start + args.saga_chunk_size]
        bx, by, _, _ = _collate(ds, pool[chunk])
        bx = bx.float().to(device)
        by = by.float().to(device)

        model.zero_grad(set_to_none=True)
        caches, _ = _scoring_backward(model, bx, by, args.pred_len)
        G = _project_grads(caches, bx.shape[0], bx.shape[2], projector, whitener)
        del caches  # free cached activations before the next chunk
        if G is None:
            raise RuntimeError(
                "No scoreable layers captured during SAGA init -- the model has "
                "no Linear/LayerNorm layers whose activations reshape to [B,T,H]."
            )

        if cache is None:
            D_proj = G.shape[1]
            mem_mb = len(pool) * D_proj * 4 / 1e6
            print(
                f"  projected dim D={D_proj:,} (rank={args.saga_proj_rank})"
                f"  cache={mem_mb:.1f} MB on {cache_device}",
                flush=True,
            )
            cache = _SAGACache(
                len(pool), D_proj, cache_device, resync_every=args.saga_resync_every
            )

        cache.update(chunk, G)

    if was_train:
        model.train()
    print(
        f"  SAGA init done: {cache.count}/{len(pool)} pool entries cached",
        flush=True,
    )
    return cache


# ---------------------------------------------------------------------------
# Selection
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
    """Select samples using a SAGA validation guide and SABA outer state."""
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
    else:
        G_tr, G_va = G[:B_tr], G[B_tr:]
        if args.no_saga:
            g_hat = G_va.mean(dim=0)
        else:
            g_hat = cache.estimate(val_idx, G_va).to(G_tr.device)
            cache.update(val_idx, G_va)

        saba_diag = {}
        if args.saba:
            # The SABA state performs ranking, selection, and all state updates
            # transactionally from (theta_t, v_t, x_t).  It returns x_t-derived
            # weights for the current model update; x_{t+1} is only stored for
            # future iterations.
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


def _weighted_training_loss(model, batch, sample_weights, device, args):
    """Current inner objective: mean_selected[a_i(x_i^t) * MSE_i].

    ``sample_weights`` are the fixed-rescaling coefficients
    ``a_i = 2 * sigmoid(x_i)`` from the *old* logits.  No batch-dependent weight
    normalization is applied: such a normalization would change both the
    Hessian and the logit chain rule and would make cached H_i v terms stale in a
    different objective whenever the selected set changed.
    """
    bx, by, _, _ = batch
    bx = bx.float().to(device)
    by = by.float().to(device)
    out = model(bx)[:, -args.pred_len :, :]
    tgt = by[:, -args.pred_len :, :]
    per_sample = ((out - tgt) ** 2).mean(dim=(1, 2))
    w = sample_weights.to(device, dtype=per_sample.dtype)
    if w.ndim != 1 or w.numel() != per_sample.numel():
        raise RuntimeError(
            f"Expected one sample weight per selected sample; got {tuple(w.shape)} "
            f"for {per_sample.numel()} losses."
        )
    return (w * per_sample).mean()


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def build_args():
    p = argparse.ArgumentParser(
        description="CATS — GREATS with finite-sum projected SABA data weighting"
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
    p.add_argument(
        "--select_ratio",
        type=float,
        default=None,
        help="Random batch sub-selection ratio during warmup (0,1]",
    )

    # SAGA
    p.add_argument(
        "--saga_pool_size",
        type=int,
        default=2048,
        help="Validation samples the cache covers (N). Randomly "
        "subsampled from the val split when smaller than it. "
        "Cache memory is N * D_proj * 4 bytes.",
    )
    p.add_argument(
        "--saga_init_size",
        type=int,
        default=2048,
        help="Samples in the validation initialization pass. Exact SAGA over "
        "the selected pool requires this to cover the entire pool; the script "
        "raises otherwise.",
    )
    p.add_argument(
        "--saga_batch_size",
        type=int,
        default=32,
        help="Validation batch |B_t| drawn each GREATS step",
    )
    p.add_argument(
        "--saga_chunk_size",
        type=int,
        default=64,
        help="Chunk size for the init pass (bounds peak memory)",
    )
    p.add_argument(
        "--saga_proj_rank",
        type=int,
        default=16,
        help="Sketch rank r. A Linear layer contributes r*r dims, so "
        "D_proj and cache memory grow quadratically in r while "
        "sketching variance falls.",
    )
    p.add_argument(
        "--saga_seed",
        type=int,
        default=1234,
        help="Seed for the pool subsample, init subset and projections",
    )
    p.add_argument(
        "--saga_cache_device",
        type=str,
        default="cpu",
        choices=["cpu", "gpu"],
        help="Where to hold the [N, D_proj] cache (default: cpu)",
    )
    p.add_argument(
        "--saga_resync_every",
        type=int,
        default=500,
        help="Recompute h_bar exactly from the cache every N updates, "
        "clearing fp32 drift from the incremental mean (0 = never)",
    )
    p.add_argument(
        "--no_saga",
        action="store_true",
        help="Disable the control variate and use the plain batch mean "
        "as the guiding direction — an A/B baseline that keeps "
        "everything else (projection, loss scaling) identical.",
    )

    # KFAC whitening in the original gradient space (preferred preconditioner)
    p.add_argument(
        "--whiten",
        action="store_true",
        help="Optionally whiten gradients before projection using frozen "
        "KFAC-style factors. With --saba this changes the reduced-space metric; "
        "it is not a replacement for the SABA linear-system update.",
    )
    p.add_argument(
        "--whiten_damping",
        type=float,
        default=1e-3,
        help="Damping on the whitening diagonal, as a FRACTION of its mean "
        "(scale-free). Larger pulls back toward unwhitened GREATS.",
    )
    p.add_argument(
        "--whiten_est_size",
        type=int,
        default=512,
        help="Validation samples used to estimate the whitening factors. Second "
        "moments converge fast, so this can be well below --saga_init_size.",
    )

    # SABA-style curvature correction (projected space — see class docstring)
    p.add_argument(
        "--saba",
        action="store_true",
        help="Use the consistent reduced-space SABA hybrid: solve Hv=-g_val "
        "with a weighted training-side SAGA estimator and update persistent "
        "sample logits with the sigmoid chain rule.",
    )
    p.add_argument(
        "--saba_damping",
        type=float,
        default=1e-3,
        help="Relative damping multiplied by a current E[g^2] curvature scale, "
        "so damping remains meaningful even when v=0.",
    )
    p.add_argument(
        "--saba_v_lr",
        type=float,
        default=0.05,
        help="Step size rho for v <- v-rho(Hv+g_val).",
    )
    p.add_argument(
        "--saba_outer_lr",
        type=float,
        default=0.05,
        help="Persistent outer sample-logit update rate.",
    )
    p.add_argument(
        "--saba_cache_dtype",
        choices=["float16", "float32"],
        default="float16",
        help="Storage dtype for the training H_i v SAGA table.",
    )
    p.add_argument(
        "--saba_logit_clip",
        type=float,
        default=8.0,
        help="Clamp persistent sample logits for numerical stability.",
    )
    p.add_argument(
        "--saba_weight_score_scale",
        type=float,
        default=0.1,
        help="How strongly persistent x_i influences top-k ranking.",
    )
    p.add_argument(
        "--saba_feedback_lr",
        type=float,
        default=0.0,
        help="Optional independent-validation feedback update on selected logits.",
    )
    p.add_argument(
        "--saba_max_cache_gb",
        type=float,
        default=8.0,
        help="Abort before allocating a larger training H_i v SAGA table.",
    )
    p.add_argument(
        "--saba_resync_every",
        type=int,
        default=500,
        help="Recompute the H_i v running sum from the quantized cache every N "
        "SABA updates (0 = never).",
    )
    p.add_argument(
        "--track_val_reduction",
        action="store_true",
        help="Use a separate validation feedback batch before/after the update; "
        "optionally feed its centered reduction into selected outer logits.",
    )

    # GREATS
    p.add_argument("--selection_ratio", type=float, default=0.5)
    p.add_argument(
        "--greats_start_step",
        type=int,
        default=0,
        help="Warmup steps before GREATS activates (0 = from start)",
    )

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

    # --- SAGA setup -------------------------------------------------------
    print("Preparing SAGA validation pool ...", flush=True)
    val_ds, pool = _build_val_pool(args)
    N = len(pool)
    print(
        f"  val split={len(val_ds):,}  pool N={N:,}" f"  |B_t|={args.saga_batch_size}",
        flush=True,
    )

    projector = _GradProjector(args.saga_proj_rank, args.saga_seed, device)
    cache_device = device if args.saga_cache_device == "gpu" else torch.device("cpu")

    saba_dtype = torch.float16 if args.saba_cache_dtype == "float16" else torch.float32
    saba_state = _ProjectedSABAState(
        n_train=len(train_ds),
        device=device,
        cache_device=cache_device,
        v_lr=args.saba_v_lr,
        outer_lr=args.saba_outer_lr,
        damping=args.saba_damping,
        cache_dtype=saba_dtype,
        logit_clip=args.saba_logit_clip,
        feedback_lr=args.saba_feedback_lr,
        max_cache_gb=args.saba_max_cache_gb,
        resync_every=args.saba_resync_every,
    )

    # Whitening must be fixed before any cache entry is written, since cached
    # entries are only comparable within a single metric.
    whitener = (
        _estimate_whitener(model, val_ds, pool, args, device) if args.whiten else None
    )

    # The cache is only built when it will actually be used — --no_saga never
    # reads or writes it, so allocating [N, D_proj] there would be pure waste.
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
                selected_train_idx = None
                selected_weights = None

                if greats_active:
                    # Draw B_t from the pool (positions into `pool`, which is
                    # also how the cache is indexed).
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
                            # Independent draw is still used when the pool is too
                            # small to guarantee disjoint batches.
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

                val_loss_after = None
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

                loss_val = loss.item()
                epoch_losses.append(loss_val)
                global_step += 1
                loss_records.append(
                    {
                        "global_step": global_step,
                        "epoch": epoch,
                        "step": step,
                        "loss": loss_val,
                        "greats_active": greats_active,
                        "cache_count": cache.count if cache is not None else 0,
                        "guide_val_loss_before": (
                            None
                            if selection_diag is None
                            else selection_diag["val_loss_before"]
                        ),
                        "feedback_val_loss_before": (
                            feedback_loss_before if feedback_batch is not None else None
                        ),
                        "val_loss_after": val_loss_after,
                        "val_loss_reduction": val_loss_reduction,
                        "score_mean": (
                            None
                            if selection_diag is None
                            else selection_diag["score_mean"]
                        ),
                        "score_max": (
                            None
                            if selection_diag is None
                            else selection_diag["score_max"]
                        ),
                        "saba_v_norm": (
                            None
                            if selection_diag is None
                            else selection_diag["saba_v_norm"]
                        ),
                        "saba_h_mean": (
                            None
                            if selection_diag is None
                            else selection_diag["saba_h_mean"]
                        ),
                        "saba_damping": (
                            None
                            if selection_diag is None
                            else selection_diag.get("saba_damping")
                        ),
                        "saba_curvature_scale": (
                            None
                            if selection_diag is None
                            else selection_diag.get("saba_curvature_scale")
                        ),
                        "saba_selected_weight_mean": (
                            None
                            if selection_diag is None
                            else selection_diag.get("saba_selected_weight_mean")
                        ),
                        "saba_outer_update_abs_mean": (
                            None
                            if selection_diag is None
                            else selection_diag.get("saba_outer_update_abs_mean")
                        ),
                        "saba_val_reduction_ema": (
                            saba_state.val_reduction_ema if args.saba else None
                        ),
                    }
                )

                if step % log_every == 0 or step == len(train_loader):
                    status = "on" if greats_active else "warmup"
                    feedback = ""
                    if val_loss_reduction is not None:
                        feedback = f"  val_delta={val_loss_reduction:+.6f}"
                    mode = "SAGA" if not args.no_saga else "plain"
                    if args.whiten:
                        mode += "+whiten"
                    if args.saba:
                        mode += "+SABA-hybrid"
                    print(
                        f"  Epoch {epoch}  step {step}/{len(train_loader)}"
                        f"  loss={np.mean(epoch_losses):.4f}"
                        f"{feedback}"
                        f"  [{mode} GREATS {status}  "
                        f"{'no_saga' if cache is None else f'cache {cache.count}/{N}'}]",
                        flush=True,
                    )

            ckpt_path = os.path.join(args.checkpoints, f"best_e{epoch}.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(
                f"Epoch {epoch}/{args.train_epochs}"
                f"  train={np.mean(epoch_losses):.4f}"
                f"  -> {ckpt_path}",
                flush=True,
            )

        print("Done.", flush=True)
    finally:
        tee.close()

    loss_path = os.path.join(args.checkpoints, "loss_log.json")
    with open(loss_path, "w") as f:
        json.dump({"config": vars(args), "steps": loss_records}, f)
    print(f"Loss log saved → {loss_path}", flush=True)

    return model


if __name__ == "__main__":
    train(build_args())
