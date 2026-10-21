#!/usr/bin/env python3
"""GREATS with a SAGA-style variance-reduced validation-gradient estimator.

Plain GREATS scores each training sample against the mean gradient of whatever
small validation batch it happened to draw this step.  With |B_t| = 32 that
guiding direction is a high-variance estimate of the true full-validation
gradient, and it is redrawn from scratch every step.

This script keeps a persistent cache h_i of the most recently computed gradient
representation of every validation sample in a pool of size N, together with
its running mean h_bar = (1/N) sum_i h_i.  At each step it samples a small
validation batch B_t, computes the *current* representations g_i(theta_t), and
forms the SAGA control-variate estimate

    g_hat_val,t = h_bar + (1/|B_t|) sum_{i in B_t} [ g_i(theta_t) - h_i ]

which is used as the guiding gradient.  The cache is then refreshed:

    h_i     <- g_i(theta_t)                              for i in B_t
    h_bar   <- h_bar + (1/N) sum_{i in B_t} [ g_i - h_i^old ]

The stale cache carries information about the whole validation set; the fresh
batch is used only to estimate how that direction has *drifted* since those
entries were written.  When the drift is smoother than the sample-to-sample
gradient variation -- which is the usual case -- this is a much lower-variance
estimate of the full-validation gradient than the 32-sample mean, at the same
per-step cost.

Three implementation notes that matter
--------------------------------------
1.  Loss scaling.  train_greats.py backprops ``F.mse_loss(out_all, tgt_all)``,
    a mean over every element of the concatenated batch, so each per-sample
    gradient carries a 1/B_total factor.  That is harmless when scores are only
    ranked within one batch, but it would corrupt a persistent cache, since the
    large init pass and the small per-step passes use different B_total.  Here
    the backward is on ``((out-tgt)**2).mean(dim=(1,2)).sum()``, making each
    sample's gradient exactly d(its own mean loss)/d(theta), independent of
    batch composition.

2.  Projection.  The exact per-sample gradient representation is ~10^6 dims;
    caching N of them is not feasible.  Each layer's contribution is sketched
    with a fixed random projection.  For a Linear layer whose per-sample weight
    gradient is C = A^T B, we store C_tilde = P_a^T C P_b with P entries drawn
    from N(0, 1/r).  Since E[P P^T] = I, this satisfies
    E[<C_tilde_i, C_tilde_j>] = <C_i, C_j> -- inner products, which are all
    GREATS uses, are preserved in expectation.  Set --saga_proj_rank higher to
    cut the sketching variance, at quadratic memory cost per Linear layer.

3.  No normalization.  Representations are stored raw, never L2-normalized:
    h_bar + mean(g - h) is only meaningful in a linear gradient space.

Usage
-----
  python train_greats_saga.py \
      --data ETTh1 --greats_data ETTh1 \
      --saga_pool_size 2048 --saga_init_size 512 --saga_batch_size 32 \
      --selection_ratio 0.5 --greats_start_step 100

  # Disable the control variate (pure 32-sample mean) for an A/B comparison:
  python train_greats_saga.py --data ETTh1 --no_saga --saga_batch_size 32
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
def _project_grads(
    caches: dict, B_total: int, n_vars: int, projector: _GradProjector
) -> torch.Tensor | None:
    """Sketched per-sample gradient representation for every sample in the batch.

    Concatenates each scored layer's projected contribution into one flat vector
    per sample.  Layer/call iteration order is deterministic, so the resulting
    dimension and layout are stable across calls.

    Returns [B_total, D_proj], or None if no compatible layers were captured.
    """
    parts: list = []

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
            key = (mid, ci)

            if isinstance(mod, nn.Linear):
                parts.append(projector.project_outer(key, A_n, B_n))
                if mod.bias is not None:
                    parts.append(projector.project_vec(key, B_n.sum(1)))

            elif isinstance(mod, nn.LayerNorm):
                m = A_n.mean(-1, keepdim=True)
                v = A_n.var(-1, unbiased=False, keepdim=True)
                xh = (A_n - m) / (v + mod.eps).sqrt()
                parts.append(projector.project_vec(key, (B_n * xh).sum(1)))
                if mod.bias is not None:
                    parts.append(projector.project_vec(key, B_n.sum(1)))

    if not parts:
        return None
    return torch.cat(parts, dim=1)  # [B_total, D_proj]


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


def _init_cache(model, ds, pool, cache, projector, args, device):
    """Seed the cache with one large validation pass, chunked to bound memory.

    This is the "1 large validation guiding at the first step" -- it gives h_bar
    a genuine full-validation direction before the small per-step batches start
    tracking its drift.
    """
    n_init = min(args.saga_init_size, len(pool))
    g = torch.Generator().manual_seed(args.saga_seed + 1)
    sel = torch.randperm(len(pool), generator=g)[:n_init].sort().values

    was_train = model.training
    model.eval()
    print(
        f"  SAGA init: computing {n_init} validation gradients "
        f"in chunks of {args.saga_chunk_size} ...",
        flush=True,
    )

    for start in range(0, n_init, args.saga_chunk_size):
        chunk = sel[start : start + args.saga_chunk_size]
        bx, by, _, _ = _collate(ds, pool[chunk])
        bx = bx.float().to(device)
        by = by.float().to(device)

        model.zero_grad(set_to_none=True)
        caches, _ = _scoring_backward(model, bx, by, args.pred_len)
        G = _project_grads(caches, bx.shape[0], bx.shape[2], projector)
        if G is None:
            raise RuntimeError(
                "No scoreable layers captured during SAGA init -- the model has "
                "no Linear/LayerNorm layers whose activations reshape to [B,T,H]."
            )
        cache.update(chunk, G)

    if was_train:
        model.train()
    print(
        f"  SAGA init done: {cache.count}/{len(pool)} pool entries cached, "
        f"dim={cache.h.shape[1]}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def select_by_saga_ghost(
    model, train_batch, val_batch, val_idx, cache, projector, args, device
):
    """Score the training batch against the SAGA-estimated validation gradient.

    Train and validation samples share a single forward+backward (as in plain
    GREATS), then are split apart in the projected representation space.

    Returns (sel_idx, selected_batch).
    """
    was_train = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    bx_tr, by_tr, bxm_tr, bym_tr = train_batch
    bx_va, by_va, _, _ = val_batch

    B_tr = bx_tr.shape[0]
    B_va = bx_va.shape[0]
    n_vars = bx_tr.shape[2]

    bx_tr = bx_tr.float().to(device)
    by_tr = by_tr.float().to(device)
    bx_va = bx_va.float().to(device)
    by_va = by_va.float().to(device)

    bx_all = torch.cat([bx_tr, bx_va], dim=0)
    by_all = torch.cat([by_tr, by_va], dim=0)

    caches, _ = _scoring_backward(model, bx_all, by_all, args.pred_len)
    G = _project_grads(caches, B_tr + B_va, n_vars, projector)

    k = max(1, min(int(round(args.selection_ratio * B_tr)), B_tr))
    if G is None:
        sel_idx = torch.arange(k, device=device)
    else:
        G_tr = G[:B_tr]  # [B_tr, D]
        G_va = G[B_tr:]  # [B_va, D]

        if args.no_saga:
            g_hat = G_va.mean(dim=0)  # plain GREATS guiding direction
        else:
            g_hat = cache.estimate(val_idx, G_va).to(G_tr.device)
            cache.update(val_idx, G_va)  # refresh AFTER estimating

        scores = G_tr @ g_hat  # [B_tr]
        sel_idx = torch.topk(scores, k=k, largest=True).indices

    if was_train:
        model.train()

    def _sel(t):
        return t[sel_idx.cpu()] if isinstance(t, torch.Tensor) else t

    selected = (_sel(bx_tr.cpu()), _sel(by_tr.cpu()), _sel(bxm_tr), _sel(bym_tr))
    return sel_idx, selected


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def build_args():
    p = argparse.ArgumentParser(
        description="CATS — GREATS with a SAGA-cached validation gradient"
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
        default=512,
        help="Samples in the one large validation pass at step 0 that "
        "seeds the cache. Set >= --saga_pool_size to fully "
        "initialize h_bar before training starts.",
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
    train_ds, train_loader = _data_provider(args, "train")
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

    # One probe pass fixes D_proj (and lazily builds every projection matrix).
    probe_bx, probe_by, _, _ = _collate(val_ds, pool[: min(2, N)])
    model.zero_grad(set_to_none=True)
    probe_caches, _ = _scoring_backward(
        model, probe_bx.float().to(device), probe_by.float().to(device), args.pred_len
    )
    probe_G = _project_grads(
        probe_caches, probe_bx.shape[0], probe_bx.shape[2], projector
    )
    if probe_G is None:
        raise RuntimeError("No scoreable layers found — cannot run SAGA.")
    D_proj = probe_G.shape[1]
    del probe_caches, probe_G

    mem_mb = N * D_proj * 4 / 1e6
    print(
        f"  projected dim D={D_proj:,} (rank={args.saga_proj_rank})"
        f"  cache={mem_mb:.1f} MB on {cache_device}",
        flush=True,
    )

    cache = _SAGACache(N, D_proj, cache_device, resync_every=args.saga_resync_every)
    if not args.no_saga:
        _init_cache(model, val_ds, pool, cache, projector, args, device)
    else:
        print(
            "  --no_saga: control variate disabled, using plain batch mean", flush=True
        )

    val_rng = torch.Generator().manual_seed(args.saga_seed + 2)

    global_step = 0
    loss_records = []

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, train_batch in enumerate(train_loader, 1):
                greats_active = global_step >= args.greats_start_step

                if greats_active:
                    # Draw B_t from the pool (positions into `pool`, which is
                    # also how the cache is indexed).
                    k = min(args.saga_batch_size, N)
                    val_idx = torch.randperm(N, generator=val_rng)[:k]
                    val_batch = _collate(val_ds, pool[val_idx])

                    _, train_batch = select_by_saga_ghost(
                        model,
                        train_batch,
                        val_batch,
                        val_idx,
                        cache,
                        projector,
                        args,
                        device,
                    )
                else:
                    ratio = getattr(args, "select_ratio", None)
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
                loss_records.append(
                    {
                        "global_step": global_step,
                        "epoch": epoch,
                        "step": step,
                        "loss": loss_val,
                        "greats_active": greats_active,
                        "cache_count": cache.count,
                    }
                )

                if step % log_every == 0 or step == len(train_loader):
                    status = "on" if greats_active else "warmup"
                    print(
                        f"  Epoch {epoch}  step {step}/{len(train_loader)}"
                        f"  loss={np.mean(epoch_losses):.4f}"
                        f"  [GREATS {status}  cache {cache.count}/{N}]",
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
