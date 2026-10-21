#!/usr/bin/env python3
"""C1 — Temporal-overlap redundancy penalty.

RESEARCH_IDEAS.md §C1 (rank 2, "novel, time-series-native", highest
value-per-line idea in the file).

The problem
-----------
GREATS scores every candidate window in isolation and then takes ``topk``.
Six papers in the review argue that is wrong: a set of individually excellent
samples can be collectively redundant.  All of them have to *estimate*
redundancy — DPP kernels, Gram matrices, coverage graphs, clustering — because
in their domains it is not observable.

In sliding-window forecasting redundancy is **known exactly and for free**:
consecutive windows literally share their input steps.  With seq_len=96 and
stride 1, windows starting at t and t+1 share 95 of 96 input steps; a top-k
that picks a contiguous run of windows is training on one window k times.

What this script does
---------------------
Replaces ``torch.topk`` with a greedy pass that discounts a candidate by how
much it overlaps, *in time*, with everything already selected:

    score_i ← score_i − γ · σ · Σ_{j∈S} overlap(i, j) / (seq_len + pred_len)

    overlap(i, j) = max(0, L − |s_i − s_j|)   if i and j come from the same
                                              series (and, by default, the same
                                              channel); 0 otherwise
    L             = seq_len + pred_len        (the full span a window touches)

Integer arithmetic, no gradients, O(k·B).  ``σ`` is a scale factor (see
``--overlap_norm``) that puts γ in units of the score spread, so a single γ is
meaningful across datasets and training stages — raw ghost inner products have
no fixed scale, while the overlap fraction is always in [0, 1].

Getting the window start indices
--------------------------------
The train loader is wrapped in ``_IndexedDataset`` so every batch carries its
dataset indices, and ``_WindowLocator`` walks the wrapper stack
(Subset ∘ ConcatDataset ∘ UnivariateTSFMDataset ∘ TSFMDataset) to resolve each
index into ``(series_key, window_start)``.  For ``TSFMDataset`` the dataset
index *is* the window start, so this is exact.  Datasets whose geometry is not
resolvable (e.g. WideFormatTSFMDataset, whose windows are concatenated across
series) are given a unique key each, i.e. no overlap is ever claimed — the
penalty degrades to plain top-k rather than to a wrong answer.

Ablation axes (§C1's "clean ablation")
--------------------------------------
    --overlap_weight 0  --diversity_weight 0    plain GREATS
    --overlap_weight γ  --diversity_weight 0    temporal diversity only
    --overlap_weight 0  --diversity_weight 1    gradient diversity only (GhostSuite)
    --overlap_weight γ  --diversity_weight 1    both

which separates "our gradients capture redundancy" from "the data was trivially
redundant all along".

Diagnostics
-----------
Every scoring step logs the mean pairwise overlap fraction inside the selected
set, the same quantity for a random subset of the batch (the baseline the
penalty has to beat), the number of distinct series touched, and — when
``--log_grad_diag`` is set — [04] PartitionSel's conflicting-gradient-pair
count and mean pairwise gradient cosine within the selection.  All of it lands
in ``loss_log.json``.

Usage
-----
    python train_greats_C1.py --data ETTh1 --greats_data ETTh1 \
        --greats_start_step 100 --selection_ratio 0.5 \
        --overlap_weight 1.0 --log_grad_diag

    # sweep the penalty strength (γ is in units of the batch score std)
    for g in 0 0.25 0.5 1 2 4; do
        python train_greats_C1.py ... --overlap_weight $g \
            --checkpoints ckpt/C1_gamma$g
    done
"""

import sys
import os
import bisect
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import Dataset, DataLoader, Subset, ConcatDataset

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from data_provider.dataset import TSFMDataset, UnivariateTSFMDataset
from train_greats import (
    _data_provider,
    _register_scoring_hooks,
    _compute_scores,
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
# Index plumbing: which window is each batch row?
# ---------------------------------------------------------------------------

class _IndexedDataset(Dataset):
    """Pass-through wrapper that appends the dataset index to each sample."""

    def __init__(self, base: Dataset):
        self.base   = base
        self.enc_in = getattr(base, 'enc_in', 1)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx: int):
        return (*self.base[idx], idx)


class _WindowLocator:
    """Resolve a top-level dataset index into (series_key, window_start).

    Walks the wrapper stack produced by _data_provider:

        Subset(--channels) ∘ Subset(--downsample) ∘ Subset(--random)
        ∘ ConcatDataset(multi-dataset) ∘ UnivariateTSFMDataset ∘ TSFMDataset

    `series_key` identifies the time axis a window lives on: the leaf dataset,
    plus the channel when --univariate expanded channels into samples (unless
    --overlap_across_channels is set, in which case two windows covering the
    same timespan of different channels are also treated as redundant).

    Windows in leaves whose geometry cannot be resolved get a unique key, so
    they never overlap with anything and the penalty silently disables itself
    for them.
    """

    def __init__(self, dataset: Dataset, across_channels: bool = False):
        self.ds              = dataset
        self.across_channels = across_channels
        self._cache          = {}
        self._key_ids        = {}

    def _resolve(self, idx: int):
        ds       = self.ds
        chan     = None

        while True:
            if isinstance(ds, _IndexedDataset):
                ds = ds.base
            elif isinstance(ds, Subset):
                idx = ds.indices[idx]
                ds  = ds.dataset
            elif isinstance(ds, UnivariateTSFMDataset):
                chan = idx % ds.C
                idx  = idx // ds.C
                ds   = ds.base
            elif isinstance(ds, ConcatDataset):
                i = bisect.bisect_right(ds.cumulative_sizes, idx)
                if i > 0:
                    idx -= ds.cumulative_sizes[i - 1]
                ds = ds.datasets[i]
            else:
                break

        if isinstance(ds, TSFMDataset):
            # For TSFMDataset the index IS the window start (see __getitem__).
            key = (id(ds), -1 if (chan is None or self.across_channels) else chan)
            return key, int(idx)

        # Unknown geometry — make the key unique so overlap() is always 0.
        return ('unresolved', id(ds), int(idx)), 0

    def locate(self, idx: int):
        idx = int(idx)
        hit = self._cache.get(idx)
        if hit is None:
            key, start = self._resolve(idx)
            code = self._key_ids.setdefault(key, len(self._key_ids))
            hit  = (code, start)
            self._cache[idx] = hit
        return hit

    def batch(self, indices) -> tuple:
        """Return (series_code [B], window_start [B]) as int64 tensors."""
        codes, starts = [], []
        for i in indices:
            c, s = self.locate(int(i))
            codes.append(c)
            starts.append(s)
        return (torch.tensor(codes,  dtype=torch.long),
                torch.tensor(starts, dtype=torch.long))


@torch.no_grad()
def _overlap_matrix(codes: torch.Tensor, starts: torch.Tensor, span: int) -> torch.Tensor:
    """[B, B] fraction of the window span shared by every pair of windows.

    overlap(i, j) = max(0, span - |s_i - s_j|) / span   for same-series pairs,
                    0                                   otherwise.
    Diagonal is 1 by construction and is never consumed (a sample cannot be
    selected twice).
    """
    dist = (starts[:, None] - starts[None, :]).abs()
    same = (codes[:, None] == codes[None, :])
    ov   = (span - dist).clamp(min=0).to(torch.float32) / float(span)
    return ov * same.to(ov.dtype)


@torch.no_grad()
def _mean_pairwise(mat: torch.Tensor, idx: torch.Tensor) -> float:
    """Mean of the off-diagonal entries of mat restricted to rows/cols idx."""
    k = idx.numel()
    if k < 2:
        return 0.0
    sub = mat[idx][:, idx]
    off = (sub.sum() - sub.diag().sum()) / (k * (k - 1))
    return float(off.item())


# ---------------------------------------------------------------------------
# Selection rule
# ---------------------------------------------------------------------------

@torch.no_grad()
def _greedy_overlap_topk(
    row_scores:       torch.Tensor,
    overlap:          torch.Tensor,
    k:                int,
    gamma:            float,
    scale:            float,
    S_tr_tr:          torch.Tensor | None = None,
    diversity_weight: float = 0.0,
    lr:               float = 1e-4,
) -> torch.Tensor:
    """Greedy selection with a temporal-overlap penalty (and, optionally, the
    GhostSuite gradient-similarity penalty on top).

        scores = row_scores
        pick i = argmax scores
        scores -= gamma * scale * overlap[i]                (temporal, exact)
        scores -= diversity_weight * lr * S_tr_tr[i]        (gradient, estimated)

    The gradient term is written as `w·lr·S` rather than GhostSuite's
    `w·lr²·S` because the base scores here are unscaled by lr; dividing both
    sides of GhostSuite's rule by lr gives exactly this, so
    diversity_weight=1.0 still reproduces GhostSuite when gamma=0.
    """
    device   = row_scores.device
    scores   = row_scores.clone()
    mask     = torch.ones(len(scores), dtype=torch.bool, device=device)
    pen_ov   = gamma * scale
    pen_gr   = diversity_weight * lr
    selected = []

    for _ in range(k):
        i = int(scores.masked_fill(~mask, float('-inf')).argmax().item())
        selected.append(i)
        mask[i] = False
        if pen_ov > 0.0:
            scores = scores - pen_ov * overlap[i]
        if pen_gr > 0.0 and S_tr_tr is not None:
            scores = scores - pen_gr * S_tr_tr[i]

    return torch.tensor(selected, dtype=torch.long, device=device)


def select_by_ghost_overlap(
    model:            nn.Module,
    train_batch:      tuple,
    guide_batch:      tuple,
    overlap:          torch.Tensor,
    pred_len:         int,
    device:           torch.device,
    selection_ratio:  float,
    overlap_weight:   float = 1.0,
    overlap_norm:     str   = 'std',
    diversity_weight: float = 0.0,
    lr:               float = 1e-4,
    log_grad_diag:    bool  = False,
    rng:              torch.Generator | None = None,
):
    """GREATS scoring + temporal-overlap-aware greedy selection.

    Args:
        overlap: [B_tr, B_tr] pairwise overlap fractions from _overlap_matrix.

    Returns (sel_idx, selected_batch, info) where info holds the redundancy
    diagnostics for this step.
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

    S = _compute_scores(caches, B_tr, B_gu, n_vars)
    k = max(1, min(int(round(selection_ratio * B_tr)), B_tr))
    overlap = overlap.to(device)
    info = {'k': k}

    if S is None:
        sel_idx = torch.arange(B_tr, device=device)
    else:
        row_scores = S.mean(dim=1)

        # Put gamma in interpretable units: 'std' => one unit of gamma moves a
        # fully-overlapping candidate by one batch score standard deviation.
        if overlap_norm == 'std':
            scale = float(row_scores.std().item())
        elif overlap_norm == 'range':
            scale = float((row_scores.max() - row_scores.min()).item())
        elif overlap_norm == 'absmean':
            scale = float(row_scores.abs().mean().item())
        else:                       # 'none' — gamma is in raw score units
            scale = 1.0
        info['score_scale'] = scale

        S_tr_tr = None
        if diversity_weight > 0.0 or log_grad_diag:
            S_tr_tr = _compute_s_tr_tr(caches, B_tr, B_gu, n_vars)

        if overlap_weight > 0.0 or diversity_weight > 0.0:
            sel_idx = _greedy_overlap_topk(
                row_scores, overlap, k,
                gamma            = overlap_weight,
                scale            = scale,
                S_tr_tr          = S_tr_tr,
                diversity_weight = diversity_weight,
                lr               = lr,
            )
        else:
            sel_idx = torch.topk(row_scores, k=k, largest=True).indices

        # --- diagnostics -------------------------------------------------
        topk_idx = torch.topk(row_scores, k=k, largest=True).indices
        rand_idx = torch.randperm(B_tr, generator=rng)[:k].to(device)
        info['overlap_selected'] = _mean_pairwise(overlap, sel_idx)
        info['overlap_topk']     = _mean_pairwise(overlap, topk_idx)
        info['overlap_random']   = _mean_pairwise(overlap, rand_idx)
        info['topk_agreement']   = len(set(sel_idx.tolist()) & set(topk_idx.tolist())) / float(k)

        if log_grad_diag and S_tr_tr is not None:
            # [04] PartitionSel's panel: conflicting pairs + mean cosine
            d    = S_tr_tr.diag().clamp(min=1e-12).sqrt()
            cosm = S_tr_tr / (d[:, None] * d[None, :])
            sub  = cosm[sel_idx][:, sel_idx]
            kk   = sel_idx.numel()
            if kk >= 2:
                off = sub - torch.diag(sub.diag())
                info['grad_cos_selected']  = float(off.sum().item() / (kk * (kk - 1)))
                info['grad_conflict_frac'] = float((off < 0).sum().item() / (kk * (kk - 1)))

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
        description='CATS — GREATS with a temporal-overlap redundancy penalty (idea C1)')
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
    p.add_argument('--diversity_weight',  type=float, default=0.0,
                   help='GhostSuite gradient-similarity penalty (estimated redundancy). '
                        'Combines with --overlap_weight; set both to 0 for plain topk.')
    p.add_argument('--guiding_fixed',     action='store_true')
    p.add_argument('--guiding_from_end',  action='store_true')
    p.add_argument('--guiding_random',    action='store_true')
    # --- C1: temporal-overlap penalty ---
    p.add_argument('--overlap_weight', type=float, default=1.0,
                   help='γ — strength of the temporal-overlap penalty. After each pick, '
                        'remaining candidates lose γ·σ·overlap_fraction, where σ is set by '
                        '--overlap_norm. 0 disables (plain topk / GhostSuite only).')
    p.add_argument('--overlap_norm', type=str, default='std',
                   choices=['std', 'range', 'absmean', 'none'],
                   help='Units for γ: std (default) = batch score standard deviation, so '
                        'γ=1 costs a fully-overlapping candidate one σ; range = max-min; '
                        'absmean = mean |score|; none = raw score units (dataset-specific).')
    p.add_argument('--overlap_span', type=int, default=None,
                   help='Span L a window is considered to occupy, in timesteps. '
                        'Default: seq_len + pred_len (the full input+target footprint). '
                        'Use --overlap_span <seq_len> to penalise input overlap only.')
    p.add_argument('--overlap_across_channels', action='store_true',
                   help='With --univariate, treat two windows covering the same timespan '
                        'of different channels as overlapping. Default: only same-channel '
                        'windows are redundant.')
    p.add_argument('--log_grad_diag', action='store_true',
                   help='Also log mean pairwise gradient cosine and the conflicting-pair '
                        'fraction inside the selected set ([04] PartitionSel diagnostic). '
                        'Costs one extra B×B ghost pass per scoring step.')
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
    train_ds, _ = _data_provider(args, 'train')

    # Re-wrap so every batch carries its dataset indices (needed for overlap).
    indexed_ds   = _IndexedDataset(train_ds)
    train_loader = DataLoader(
        indexed_ds,
        batch_size  = args.batch_size,
        shuffle     = True,
        num_workers = args.num_workers,
        drop_last   = True,
    )
    print(f'  train samples : {len(train_ds):,}  ({len(train_loader)} batches)', flush=True)

    locator = _WindowLocator(train_ds, across_channels=args.overlap_across_channels)
    span    = args.overlap_span if args.overlap_span else (args.seq_len + args.pred_len)
    print(f'  overlap: weight={args.overlap_weight}  span={span}'
          f'  norm={args.overlap_norm}'
          f'  across_channels={args.overlap_across_channels}', flush=True)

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
    print(f'Config saved → {cfg_path}', flush=True)
    tee = _Tee(os.path.join(args.checkpoints, 'log.txt'))

    global_step  = 0
    log_every    = max(1, len(train_loader) // 100)
    loss_records = []
    steps_since_log, active_since_log = 0, 0
    ov_sel_log, ov_rnd_log = [], []

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, batch in enumerate(train_loader, 1):
                *train_batch, sample_idx = batch
                train_batch = tuple(train_batch)

                greats_active = (
                    global_step >= args.greats_start_step
                    and (global_step - args.greats_start_step) % (args.greats_pause + 1) == 0
                )

                rec = {'global_step': global_step + 1, 'epoch': epoch, 'step': step,
                       'lr': float(scheduler.get_last_lr()[0]),
                       'greats_active': greats_active}

                if greats_active:
                    codes, starts = locator.batch(sample_idx.tolist())
                    overlap = _overlap_matrix(codes, starts, span)

                    guide_batch = guiding_pool.sample()
                    _, train_batch, info = select_by_ghost_overlap(
                        model, train_batch, guide_batch, overlap,
                        pred_len         = args.pred_len,
                        device           = device,
                        selection_ratio  = args.selection_ratio,
                        overlap_weight   = args.overlap_weight,
                        overlap_norm     = args.overlap_norm,
                        diversity_weight = args.diversity_weight,
                        lr               = args.learning_rate,   # scales the diversity
                        log_grad_diag    = args.log_grad_diag,
                    )
                    rec.update(info)
                    if 'overlap_selected' in info:
                        ov_sel_log.append(info['overlap_selected'])
                        ov_rnd_log.append(info['overlap_random'])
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
                    ov_str = (f'  overlap sel={np.mean(ov_sel_log):.3f}'
                              f' rnd={np.mean(ov_rnd_log):.3f}' if ov_sel_log else '')
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  [GREATS {active_since_log}/{steps_since_log} on]{ov_str}',
                          flush=True)
                    steps_since_log, active_since_log = 0, 0
                    ov_sel_log, ov_rnd_log = [], []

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
