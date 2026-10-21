#!/usr/bin/env python3
"""train_greats_lossselect_savematrix.py, but with full-gradient GREATS during warmup
instead of random selection.

Two phases, split at --greats_start_step:

  Warmup   (global_step < greats_start_step):
    No random selection. Instead, GREATS runs every step using the *entire*
    guiding_size pool as the guide batch directly — one forward+backward pass
    over all of it (via select_and_return_s), no loss-based prefiltering.
    This is the "full gradient" warmup: every warmup step pays the cost of a
    full guiding_size-sized guide batch, but training-sample selection is
    GREATS-informed from step 0 rather than random.

  Post-warmup (global_step >= greats_start_step):
    Same two-stage process as train_greats_lossselect_savematrix.py:
      1. Sample a `guiding_size` candidate pool from the guiding dataset.
      2. Forward-pass the pool (no grad), compute per-sample loss.
      3. Keep the top `final_guiding_size` candidates by loss — this filtered
         batch is the real guiding batch used for GREATS scoring.
    Subject to --greats_pause (skip steps between GREATS applications); on
    paused-off steps, --select_ratio random selection is used as a fallback
    exactly as in the other lossselect scripts.

Every --save_s_every steps, in addition to the raw [B_tr, B_gu] S matrix (same
as train_greats_savematrix.py), the mean loss on that step's guiding batch is
also logged — both printed and stored in the record. During warmup B_gu ==
guiding_size (the whole pool); post-warmup B_gu == final_guiding_size.

JSON schema (saved to <checkpoints>/s_matrix.json):
{
  "config": { ...all args... },
  "records": [
    {
      "global_step":      100,
      "epoch":            1,
      "phase":            "warmup" | "lossselect",
      "B_tr":             32,
      "B_gu":             8,           // guiding_size during warmup, final_guiding_size after
      "S":                [[...], ...],   // [B_tr, B_gu]
      "row_scores":       [...],          // [B_tr] final scores used for topk
      "selected":         [i0, i1, ...],  // selected row indices
      "guide_losses":     [...],          // [B_gu] per-sample loss of the guiding batch
      "guide_grad_norms": [...],          // [B_gu] raw gradient norm of each guiding sample
      "guide_loss_mean":  0.1234          // mean(guide_losses) — the logged quantity
    },
    ...
  ]
}

Additionally, every --guide_index_every steps during the lossselect phase
(default: every step), the underlying dataset indices of the loss-selected
final guiding batch are logged to <checkpoints>/guide_indices.json — this is
what you'd use to measure how much overlap there is between the guiding
samples picked on consecutive steps (see visualize_guide_overlap.py). Nothing
is logged during warmup: the entire guiding_size pool is used every warmup
step (there's no subset selection to compare), so logging it would just be
guiding_size duplicated indices per step for no analytical value — and for
large guiding_size this is what actually blows up memory, so it's skipped.
{
  "config": { ...all args... },
  "final_guiding_size": 8,
  "steps": [
    {"global_step": 1000, "epoch": 1, "phase": "lossselect", "guide_indices": [i0, i1, ...]},
    ...
  ]
}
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
    _compute_scores,
)
from train_greats_lossselect import _per_sample_loss

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model    = _cats_train.build_model
training_step  = _cats_train.training_step
_Tee           = _cats_train._Tee
_random_select = _cats_train._random_select


# ---------------------------------------------------------------------------
# Guide gradient norm helper + selection (local copy of
# train_greats_savematrix.select_and_return_s, kept file-local rather than
# imported so this script's guiding_size-in-the-thousands full-gradient warmup
# doesn't depend on / affect the shared module).
# ---------------------------------------------------------------------------

@torch.no_grad()
def _guide_raw_grad_norms(caches, B_tr, B_gu, n_vars):
    """Compute the L2 norm of each guide sample's raw (un-normalised) gradient vector.

    Accumulates a running sum-of-squares per layer instead of concatenating
    every layer's [B_gu, H*K] piece into one [B_gu, D_total] tensor before
    taking the norm — mathematically identical (||concat(v1,v2,...)||^2 =
    sum(||vi||^2)), but peak memory is O(largest single layer) instead of
    O(all layers combined). With guiding_size in the thousands (this script's
    full-gradient warmup), the concatenated version can allocate tens of GiB
    for a single diagnostic and OOM, even though GREATS scoring itself never
    needs that much memory.
    Returns a CPU FloatTensor of shape [B_gu], or zeros if no layers captured.
    """
    B_total = B_tr + B_gu
    sq_sum: torch.Tensor | None = None

    def _accumulate(part: torch.Tensor):
        nonlocal sq_sum
        s = part.pow(2).sum(dim=1)   # [B_gu]
        sq_sum = s if sq_sum is None else sq_sum + s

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
                _accumulate(torch.einsum('bth,btk->bhk', A_gu_, B_gu_).reshape(B_gu, -1))
                if mod.bias is not None:
                    _accumulate(B_gu_.sum(1))
            elif isinstance(mod, nn.LayerNorm):
                def _xhat(X, _eps=mod.eps):
                    m = X.mean(-1, keepdim=True)
                    v = X.var(-1, unbiased=False, keepdim=True)
                    return (X - m) / (v + _eps).sqrt()
                _accumulate((B_gu_ * _xhat(A_gu_)).sum(1))
                if mod.bias is not None:
                    _accumulate(B_gu_.sum(1))

    if sq_sum is None:
        return torch.zeros(B_gu)
    return sq_sum.sqrt().cpu()   # [B_gu]


def select_and_return_s(
    model, train_batch, guide_batch, pred_len, device, selection_ratio
):
    """Like train_greats.select_by_ghost but also returns the raw S matrix +
    guide-side diagnostics. Identical to train_greats_savematrix's version,
    except guide_grad_norms is computed via the memory-efficient
    _guide_raw_grad_norms above instead of that module's concatenating one."""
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

    # Per-guide-sample MSE loss
    with torch.no_grad():
        out_gu  = out_all[B_tr:].detach()
        tgt_gu  = tgt_all[B_tr:].detach()
        guide_losses = ((out_gu - tgt_gu) ** 2).mean(dim=(1, 2))   # [B_gu]

    guide_grad_norms = _guide_raw_grad_norms(caches, B_tr, B_gu, n_vars)

    S = _compute_scores(caches, B_tr, B_gu, n_vars)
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
    p = argparse.ArgumentParser(description='CATS — GREATS + loss-based guiding subselection + S-matrix logging')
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
    p.add_argument('--greats_start_step', type=int,   default=0,
                   help='Number of initial steps that use full-gradient GREATS (the entire '
                        'guiding_size pool as the guide batch, no loss prefilter) instead of '
                        'random selection. After this many steps, switches to loss-filtered '
                        'GREATS (top final_guiding_size by loss). 0 = skip straight to '
                        'loss-filtered GREATS from the start.')
    p.add_argument('--greats_pause',      type=int,   default=0,
                   help='Steps to skip between GREATS applications, after greats_start_step '
                        '(does not apply during the full-gradient warmup phase). '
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
    print(f'  guiding_size={args.guiding_size}  final_guiding_size={final_guiding_size}', flush=True)

    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = OneCycleLR(optimizer, max_lr=args.learning_rate,
                           steps_per_epoch=len(train_loader),
                           epochs=args.train_epochs)

    guiding_pool = _GuidingPool(args)

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    tee         = _Tee(os.path.join(args.checkpoints, 'log.txt'))
    log_every   = max(1, len(train_loader) // 100)
    global_step = 0
    records     = []
    guide_index_records = []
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
                warmup = global_step < args.greats_start_step

                guide_losses     = None
                guide_grad_norms = None
                guide_dataset_indices = None
                phase = None

                if warmup:
                    # Full-gradient warmup: whole guiding_size pool as the guide batch,
                    # no loss-based prefilter — GREATS every step, no pause gating.
                    phase = 'warmup'
                    greats_active = True
                    guide_pool_batch = guiding_pool.sample()
                    # Note: guide_pool_batch here is the entire guiding_size pool — no
                    # subset is "selected" during warmup, so unlike the lossselect phase
                    # below, guiding_pool.last_indices is not read/logged here (that's
                    # what was needlessly blowing up memory when this was tracked
                    # externally: guiding_size duplicated indices on every warmup step
                    # for no analytical value).
                    guide_batch = guide_pool_batch

                    (sel_idx, train_batch, S_matrix,
                     row_scores, guide_losses, guide_grad_norms) = select_and_return_s(
                        model, train_batch, guide_batch,
                        pred_len        = args.pred_len,
                        device          = device,
                        selection_ratio = args.selection_ratio,
                    )
                else:
                    greats_active = (
                        (global_step - args.greats_start_step) % (args.greats_pause + 1) == 0
                    )
                    if greats_active:
                        phase = 'lossselect'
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
                    guide_loss_mean = float(guide_losses.mean())
                    records.append({
                        'global_step':      global_step,
                        'epoch':            epoch,
                        'phase':            phase,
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

                # Log selected final-guiding sample indices (for overlap analysis)
                if (greats_active and guide_dataset_indices is not None
                        and global_step % args.guide_index_every == 0):
                    guide_index_records.append({
                        'global_step':    global_step,
                        'epoch':          epoch,
                        'phase':          phase,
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

    return model


if __name__ == '__main__':
    train(build_args())
