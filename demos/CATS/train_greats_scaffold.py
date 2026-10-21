#!/usr/bin/env python3
"""GREATS with JL gradient clustering and cluster-level SCAFFOLD controls.

After the ordinary warmup finishes, this script performs one full pass over the
validation set at the *current* model parameters:

  1. compute a batch-size-independent per-sample validation gradient feature;
  2. sketch every gradient with one fixed random projection;
  3. L2-normalize the sketches and run spherical K-means;
  4. initialize one raw-gradient control c_k for each validation cluster and the
     sample-weighted global control

         c = sum_k p_k c_k,        p_k = |C_k| / N.

At every later GREATS step, validation examples are drawn uniformly from the
same pool.  For a sampled validation example j assigned to cluster a_j, the
cluster-SCAFFOLD guide is

    g_hat_val = c + (1/B) sum_j [g_j(theta_t) - c_{a_j}].

The stale cluster control removes the usual direction of that validation mode;
the global control restores the overall validation-gradient direction.  Under
uniform validation-example sampling this estimator targets the sample-weighted
full-validation gradient, while its variance is the residual variation *inside*
clusters rather than variation across the entire validation set.

After the guide is formed, every cluster observed in the current validation
batch refreshes its control by EMA.  The global control is then recomputed from
the fixed cluster-size weights.  Cluster assignments remain fixed after the
warmup-time K-means pass; only their controls track the changing model.

Important implementation details
--------------------------------
* Clustering uses normalized projected gradients (direction).  Controls and
  GREATS scoring use raw projected gradients (linear gradient space).
* The full validation pass happens lazily at the first step for which
  global_step >= --greats_start_step, so clustering reflects the warmed-up model.
* This is a SCAFFOLD-inspired cluster control-variate estimator.  It does not
  create local model copies or perform federated local optimization.
* Set --no_cluster_scaffold for the plain small-validation-batch GREATS baseline.

Example
-------
  python train_greats_cluster_scaffold.py \
      --data ETTh1 --greats_data ETTh1 --univariate \
      --greats_start_step 100 \
      --cluster_k 16 --jl_rank 32 \
      --val_batch_size 32 --val_grad_chunk_size 64 \
      --selection_ratio 0.5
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

from data_provider import multi_data_provider, univariate_data_provider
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
    reused for the entire run, so warmup-time cluster controls and later
    validation gradients live in the same projected space.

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
# Spherical K-means and cluster-level SCAFFOLD controls
# ---------------------------------------------------------------------------


@torch.no_grad()
def _spherical_kmeans(
    X: torch.Tensor,
    k: int,
    max_iter: int,
    seed: int,
    assign_chunk_size: int = 4096,
):
    """Cluster unit-normalized rows of X using cosine/spherical K-means.

    X must be a CPU float tensor [N, D].  K-means++ initialization and chunked
    assignment keep the procedure deterministic and avoid materializing the
    full [N, K, D] distance tensor.

    Returns:
        labels:    [N] long
        centers:   [K, D] unit-normalized
        stats:     dict with iterations, mean coherence and per-cluster coherence
    """
    if X.ndim != 2:
        raise ValueError(f"K-means expects [N, D], got {tuple(X.shape)}")
    n, d = X.shape
    if not 1 <= k <= n:
        raise ValueError(f"--cluster_k must be in [1, {n}], got {k}")
    if max_iter < 1:
        raise ValueError("--kmeans_iters must be >= 1")

    X = F.normalize(X.float().cpu(), dim=1, eps=1e-12)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Cosine K-means++: probability is proportional to distance from the
    # closest already chosen center.
    centers = torch.empty(k, d, dtype=X.dtype)
    first = int(torch.randint(n, (1,), generator=gen).item())
    centers[0] = X[first]
    nearest_dist = (1.0 - X @ centers[0]).clamp_min_(0.0)

    for j in range(1, k):
        total = float(nearest_dist.sum().item())
        if not np.isfinite(total) or total <= 1e-12:
            idx = int(torch.randint(n, (1,), generator=gen).item())
        else:
            idx = int(
                torch.multinomial(
                    nearest_dist / nearest_dist.sum(),
                    1,
                    generator=gen,
                ).item()
            )
        centers[j] = X[idx]
        nearest_dist = torch.minimum(
            nearest_dist, (1.0 - X @ centers[j]).clamp_min_(0.0)
        )

    labels = torch.full((n,), -1, dtype=torch.long)
    best_sim = torch.empty(n, dtype=X.dtype)
    n_iters = 0

    for it in range(max_iter):
        new_labels = torch.empty_like(labels)
        new_best = torch.empty_like(best_sim)

        for start in range(0, n, assign_chunk_size):
            stop = min(start + assign_chunk_size, n)
            sims = X[start:stop] @ centers.T
            vals, inds = sims.max(dim=1)
            new_labels[start:stop] = inds
            new_best[start:stop] = vals

        sums = torch.zeros(k, d, dtype=X.dtype)
        sums.index_add_(0, new_labels, X)
        counts = torch.bincount(new_labels, minlength=k)

        # Re-seed an empty cluster with a poorly represented point from a
        # donor cluster containing at least two points.  This avoids creating a
        # new empty cluster while repairing the current one.
        empty = torch.nonzero(counts == 0, as_tuple=False).flatten()
        if empty.numel():
            candidates = torch.argsort(new_best)  # lowest cosine first
            used = set()
            for cid in empty.tolist():
                donor_idx = None
                for cand in candidates.tolist():
                    if cand in used:
                        continue
                    donor = int(new_labels[cand])
                    if int(counts[donor]) > 1:
                        donor_idx = int(cand)
                        break
                if donor_idx is None:
                    raise RuntimeError(
                        "Unable to repair an empty K-means cluster; reduce "
                        "--cluster_k."
                    )
                donor = int(new_labels[donor_idx])
                counts[donor] -= 1
                counts[cid] += 1
                new_labels[donor_idx] = cid
                used.add(donor_idx)

            # Rebuild sums after all repaired assignments.
            sums.zero_()
            sums.index_add_(0, new_labels, X)
            counts = torch.bincount(new_labels, minlength=k)

        new_centers = F.normalize(sums, dim=1, eps=1e-12)
        n_iters = it + 1
        converged = torch.equal(labels, new_labels)
        labels = new_labels
        centers = new_centers
        best_sim = new_best
        if converged:
            break

    # Recompute final similarities after the last center update.
    final_best = torch.empty(n, dtype=X.dtype)
    for start in range(0, n, assign_chunk_size):
        stop = min(start + assign_chunk_size, n)
        sims = X[start:stop] @ centers.T
        final_best[start:stop] = sims.gather(1, labels[start:stop, None]).squeeze(1)

    counts = torch.bincount(labels, minlength=k)
    coh_sum = torch.zeros(k, dtype=X.dtype)
    coh_sum.index_add_(0, labels, final_best)
    per_cluster = coh_sum / counts.clamp_min(1)

    stats = {
        "iterations": n_iters,
        "mean_coherence": float(final_best.mean().item()),
        "min_coherence": float(per_cluster.min().item()),
        "per_cluster_coherence": per_cluster.tolist(),
        "counts": counts.tolist(),
    }
    return labels, centers, stats


class _ClusterScaffoldState:
    """Persistent raw-gradient controls for fixed validation-gradient clusters."""

    def __init__(
        self,
        labels: torch.Tensor,
        controls: torch.Tensor,
        weights: torch.Tensor,
        beta: float,
        device: torch.device,
    ):
        if controls.ndim != 2:
            raise ValueError("controls must have shape [K, D]")
        if not 0.0 < beta <= 1.0:
            raise ValueError("--scaffold_beta must be in (0, 1]")

        self.labels = labels.long().cpu()  # pool position -> cluster id
        self.controls = controls.float().to(device)
        self.weights = weights.float().to(device)
        self.beta = float(beta)
        self.device = device
        self.k = controls.shape[0]
        self.dim = controls.shape[1]
        self._global = torch.empty(self.dim, dtype=torch.float32, device=device)
        self._updates = 0
        self._recompute_global()

    @torch.no_grad()
    def _recompute_global(self) -> None:
        self._global.copy_((self.weights[:, None] * self.controls).sum(dim=0))

    @property
    def global_control(self) -> torch.Tensor:
        return self._global

    @torch.no_grad()
    def estimate(
        self, pool_idx: torch.Tensor, fresh_grads: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return c + mean(g_j - c_cluster(j)) using stale controls."""
        if fresh_grads.ndim != 2 or fresh_grads.shape[1] != self.dim:
            raise RuntimeError(
                f"Cluster controls use D={self.dim}, but fresh gradients have "
                f"shape {tuple(fresh_grads.shape)}"
            )
        cluster_ids_cpu = self.labels[pool_idx.long().cpu()]
        cluster_ids = cluster_ids_cpu.to(self.device)
        g = fresh_grads.to(self.device)
        guide = self._global + (g - self.controls[cluster_ids]).mean(dim=0)
        return guide, cluster_ids_cpu

    @torch.no_grad()
    def update(self, cluster_ids_cpu: torch.Tensor, fresh_grads: torch.Tensor) -> dict:
        """EMA-refresh controls for clusters represented in the current batch."""
        ids = cluster_ids_cpu.long().to(self.device)
        g = fresh_grads.to(self.device)

        old_global = self._global.clone()
        touched = torch.unique(ids)
        for cid in touched.tolist():
            mean_g = g[ids == cid].mean(dim=0)
            self.controls[cid].mul_(1.0 - self.beta).add_(mean_g, alpha=self.beta)

        self._recompute_global()
        self._updates += 1
        return {
            "clusters_touched": int(touched.numel()),
            "global_control_change": float(
                torch.linalg.vector_norm(self._global - old_global).item()
            ),
        }


# ---------------------------------------------------------------------------
# Validation pool and warmup-time cluster initialization
# ---------------------------------------------------------------------------


def _build_val_pool(args):
    """Load the validation split and choose the pool covered by clustering."""
    guide_args = argparse.Namespace(**vars(args))
    guide_args.data = args.greats_data

    if getattr(args, "univariate", False):
        ds, _ = univariate_data_provider(guide_args, "val")
    else:
        ds, _ = multi_data_provider(guide_args, "val")

    n = len(ds)
    if args.val_pool_size is not None and args.val_pool_size < n:
        g = torch.Generator().manual_seed(args.val_seed)
        pool = torch.randperm(n, generator=g)[: args.val_pool_size].sort().values
    else:
        pool = torch.arange(n)
    return ds, pool


def _collate(ds, indices):
    return torch.utils.data.default_collate([ds[int(i)] for i in indices])


@torch.no_grad()
def _cluster_controls_from_labels(
    raw_grads: torch.Tensor, labels: torch.Tensor, k: int
):
    """Compute raw cluster means and sample-proportional cluster weights."""
    n, d = raw_grads.shape
    controls = torch.zeros(k, d, dtype=torch.float32)
    controls.index_add_(0, labels, raw_grads)
    counts = torch.bincount(labels, minlength=k)
    controls /= counts.clamp_min(1).float()[:, None]
    weights = counts.float() / float(n)
    return controls, weights, counts


def _init_cluster_scaffold(
    model,
    ds,
    pool,
    projector,
    args,
    device,
    control_device,
):
    """Compute every pool gradient, cluster directions, and initialize controls.

    This function is called exactly once, at the first post-warmup GREATS step.
    Raw projected gradients are retained only long enough to initialize cluster
    means; afterward only labels [N] and controls [K, D] remain.
    """
    n = len(pool)
    if n == 0:
        raise ValueError("Validation pool is empty")
    if args.cluster_k > n:
        raise ValueError(
            f"--cluster_k={args.cluster_k} exceeds validation pool size {n}"
        )

    was_train = model.training
    model.eval()
    print(
        f"  Cluster init after warmup: computing all {n:,} validation "
        f"gradients in chunks of {args.val_grad_chunk_size} ...",
        flush=True,
    )

    all_grads = None
    for start in range(0, n, args.val_grad_chunk_size):
        stop = min(start + args.val_grad_chunk_size, n)
        positions = torch.arange(start, stop)
        bx, by, _, _ = _collate(ds, pool[positions])
        bx = bx.float().to(device)
        by = by.float().to(device)

        model.zero_grad(set_to_none=True)
        caches, _ = _scoring_backward(model, bx, by, args.pred_len)
        G = _project_grads(caches, bx.shape[0], bx.shape[2], projector)
        del caches

        if G is None:
            raise RuntimeError(
                "No scoreable Linear/LayerNorm gradient features were captured."
            )
        G = G.detach().float().cpu()

        if all_grads is None:
            d = G.shape[1]
            mem_mb = n * d * 4 / 1e6
            print(
                f"  JL projected dim D={d:,} (rank={args.jl_rank}); "
                f"temporary full-gradient matrix={mem_mb:.1f} MB on CPU",
                flush=True,
            )
            all_grads = torch.empty(n, d, dtype=torch.float32)
        elif G.shape[1] != all_grads.shape[1]:
            raise RuntimeError(
                f"Projected gradient dimension changed from {all_grads.shape[1]} "
                f"to {G.shape[1]} during the full validation pass."
            )

        all_grads[start:stop].copy_(G)

        if (
            stop == n
            or (start // args.val_grad_chunk_size + 1)
            % max(1, (n // args.val_grad_chunk_size) // 20)
            == 0
        ):
            print(f"    validation gradients: {stop:,}/{n:,}", flush=True)

    # K-means sees only direction.  Controls remain raw so the control-variate
    # arithmetic and GREATS dot products stay linear and magnitude-aware.
    directions = F.normalize(all_grads, dim=1, eps=1e-12)
    print(
        f"  Running spherical K-means: K={args.cluster_k}, "
        f"max_iter={args.kmeans_iters} ...",
        flush=True,
    )
    labels, _, km_stats = _spherical_kmeans(
        directions,
        args.cluster_k,
        args.kmeans_iters,
        args.kmeans_seed,
        args.kmeans_chunk_size,
    )
    del directions

    controls, weights, counts = _cluster_controls_from_labels(
        all_grads, labels, args.cluster_k
    )
    exact_global = all_grads.mean(dim=0)
    reconstructed = (weights[:, None] * controls).sum(dim=0)
    reconstruction_error = float(
        torch.linalg.vector_norm(exact_global - reconstructed).item()
    )
    del all_grads

    state = _ClusterScaffoldState(
        labels=labels,
        controls=controls,
        weights=weights,
        beta=args.scaffold_beta,
        device=control_device,
    )

    if was_train:
        model.train()

    size_text = " ".join(str(int(x)) for x in counts.tolist())
    print(
        f"  K-means done in {km_stats['iterations']} iterations; "
        f"mean cosine coherence={km_stats['mean_coherence']:.4f}, "
        f"min cluster coherence={km_stats['min_coherence']:.4f}",
        flush=True,
    )
    print(f"  cluster sizes=[{size_text}]", flush=True)
    print(
        f"  global-control reconstruction error={reconstruction_error:.3e}; "
        f"controls on {control_device}",
        flush=True,
    )

    init_info = {
        "cluster_sizes": counts.tolist(),
        "cluster_weights": weights.tolist(),
        "kmeans_iterations": km_stats["iterations"],
        "mean_coherence": km_stats["mean_coherence"],
        "min_coherence": km_stats["min_coherence"],
        "per_cluster_coherence": km_stats["per_cluster_coherence"],
        "global_reconstruction_error": reconstruction_error,
    }
    return state, init_info


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def select_by_cluster_scaffold_ghost(
    model,
    train_batch,
    val_batch,
    val_idx,
    scaffold,
    projector,
    args,
    device,
):
    """Score training samples against a cluster-SCAFFOLD validation guide."""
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
    del caches

    n_select = max(1, min(int(round(args.selection_ratio * B_tr)), B_tr))
    diagnostics = {
        "clusters_touched": 0,
        "sampled_per_cluster": None,
        "global_control_change": 0.0,
    }

    if G is None:
        sel_idx = torch.arange(n_select, device=device)
    else:
        G_tr = G[:B_tr]
        G_va = G[B_tr:]

        if scaffold is None:
            g_hat = G_va.mean(dim=0)
        else:
            # Estimate first from stale controls, then refresh controls.  This
            # ordering is essential: using the just-written control would
            # cancel part of the current correction.
            g_hat, cluster_ids = scaffold.estimate(val_idx, G_va)
            diagnostics.update(scaffold.update(cluster_ids, G_va))
            diagnostics["sampled_per_cluster"] = torch.bincount(
                cluster_ids, minlength=scaffold.k
            ).tolist()
            g_hat = g_hat.to(G_tr.device)

        scores = G_tr @ g_hat
        sel_idx = torch.topk(scores, k=n_select, largest=True).indices

    if was_train:
        model.train()

    sel_cpu = sel_idx.cpu()

    def _sel(t):
        return t[sel_cpu] if isinstance(t, torch.Tensor) else t

    selected = (
        _sel(bx_tr.cpu()),
        _sel(by_tr.cpu()),
        _sel(bxm_tr),
        _sel(bym_tr),
    )
    return sel_idx, selected, diagnostics


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def build_args():
    p = argparse.ArgumentParser(
        description=(
            "CATS — GREATS with warmup-time validation-gradient clustering "
            "and cluster-level SCAFFOLD controls"
        )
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

    # Validation gradient pool / JL
    p.add_argument(
        "--val_pool_size",
        type=int,
        default=None,
        help=(
            "Number of validation samples clustered. Default None means every "
            "validation sample, as required by the full initialization pass."
        ),
    )
    p.add_argument(
        "--val_batch_size",
        type=int,
        default=32,
        help="Validation samples drawn per GREATS step after clustering.",
    )
    p.add_argument(
        "--val_grad_chunk_size",
        type=int,
        default=64,
        help="Chunk size for the post-warmup all-validation gradient pass.",
    )
    p.add_argument(
        "--jl_rank",
        type=int,
        default=16,
        help=(
            "Fixed random sketch rank per scored layer axis. Linear-layer "
            "weight features contribute roughly rank^2 dimensions."
        ),
    )
    p.add_argument(
        "--val_seed",
        type=int,
        default=1234,
        help="Seed for optional validation-pool subsampling and step sampling.",
    )

    # K-means
    p.add_argument(
        "--cluster_k",
        type=int,
        default=16,
        help="K: number of validation-gradient direction clusters.",
    )
    p.add_argument(
        "--kmeans_iters",
        type=int,
        default=50,
        help="Maximum spherical K-means iterations.",
    )
    p.add_argument(
        "--kmeans_seed",
        type=int,
        default=4321,
        help="K-means++ initialization seed.",
    )
    p.add_argument(
        "--kmeans_chunk_size",
        type=int,
        default=4096,
        help="Rows per chunk during K-means assignment.",
    )

    # Cluster SCAFFOLD
    p.add_argument(
        "--scaffold_beta",
        type=float,
        default=0.1,
        help=(
            "EMA refresh rate for a sampled cluster control. 1 replaces the "
            "control with the current cluster minibatch mean."
        ),
    )
    p.add_argument(
        "--scaffold_control_device",
        type=str,
        default="cpu",
        choices=["cpu", "gpu"],
        help="Device holding the K raw cluster controls.",
    )
    p.add_argument(
        "--no_cluster_scaffold",
        action="store_true",
        help=(
            "Use the plain validation-batch mean and skip the full clustering "
            "pass. This is the matched GREATS baseline."
        ),
    )

    # GREATS
    p.add_argument("--selection_ratio", type=float, default=0.5)
    p.add_argument(
        "--greats_start_step",
        type=int,
        default=0,
        help=(
            "Warmup optimizer steps. The all-validation gradient pass and "
            "K-means run lazily immediately after this warmup."
        ),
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

    return p.parse_args()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train(args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    print("Loading training data ...", flush=True)
    train_ds, train_loader = _data_provider(args, "train")
    print(
        f"  train samples : {len(train_ds):,}  " f"({len(train_loader)} batches)",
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

    print("Preparing validation pool metadata ...", flush=True)
    val_ds, pool = _build_val_pool(args)
    n_val = len(pool)
    print(
        f"  val split={len(val_ds):,}  clustered pool N={n_val:,}  "
        f"|B_t|={args.val_batch_size}",
        flush=True,
    )

    projector = _GradProjector(args.jl_rank, args.val_seed, device)
    control_device = (
        device if args.scaffold_control_device == "gpu" else torch.device("cpu")
    )
    scaffold = None
    scaffold_init_info = None
    val_rng = torch.Generator().manual_seed(args.val_seed + 2)

    if args.no_cluster_scaffold:
        print(
            "  --no_cluster_scaffold: using plain validation-batch mean; "
            "no full validation pass or K-means",
            flush=True,
        )
    else:
        print(
            f"  cluster-SCAFFOLD will initialize after "
            f"{args.greats_start_step} warmup step(s): "
            f"K={args.cluster_k}, beta={args.scaffold_beta:g}",
            flush=True,
        )

    global_step = 0
    loss_records = []

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, train_batch in enumerate(train_loader, 1):
                greats_active = global_step >= args.greats_start_step
                diagnostics = None

                if greats_active:
                    # Initialize on the warmed-up model, immediately before the
                    # first GREATS selection step.
                    if scaffold is None and not args.no_cluster_scaffold:
                        scaffold, scaffold_init_info = _init_cluster_scaffold(
                            model,
                            val_ds,
                            pool,
                            projector,
                            args,
                            device,
                            control_device,
                        )

                    b = min(args.val_batch_size, n_val)
                    val_idx = torch.randperm(n_val, generator=val_rng)[:b]
                    val_batch = _collate(val_ds, pool[val_idx])

                    _, train_batch, diagnostics = select_by_cluster_scaffold_ghost(
                        model,
                        train_batch,
                        val_batch,
                        val_idx,
                        scaffold,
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
                        "cluster_scaffold_initialized": scaffold is not None,
                        "clusters_touched": (
                            None
                            if diagnostics is None
                            else diagnostics["clusters_touched"]
                        ),
                        "sampled_per_cluster": (
                            None
                            if diagnostics is None
                            else diagnostics["sampled_per_cluster"]
                        ),
                        "global_control_change": (
                            None
                            if diagnostics is None
                            else diagnostics["global_control_change"]
                        ),
                    }
                )

                if step % log_every == 0 or step == len(train_loader):
                    status = "on" if greats_active else "warmup"
                    if args.no_cluster_scaffold:
                        mode = "plain-val-mean"
                    elif scaffold is None:
                        mode = "cluster pending"
                    else:
                        touched = (
                            diagnostics["clusters_touched"]
                            if diagnostics is not None
                            else 0
                        )
                        mode = f"cluster-SCAFFOLD K={scaffold.k} " f"touched={touched}"
                    print(
                        f"  Epoch {epoch}  step {step}/{len(train_loader)}"
                        f"  loss={np.mean(epoch_losses):.4f}"
                        f"  [GREATS {status}  {mode}]",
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
        json.dump(
            {
                "config": vars(args),
                "cluster_initialization": scaffold_init_info,
                "steps": loss_records,
            },
            f,
        )
    print(f"Loss log saved → {loss_path}", flush=True)

    return model


if __name__ == "__main__":
    train(build_args())
