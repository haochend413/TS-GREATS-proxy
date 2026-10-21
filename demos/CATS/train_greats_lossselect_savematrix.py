#!/usr/bin/env python3
"""train_greats_lossselect.py + S-matrix logging (train_greats_savematrix.py style).

Guiding batch selection is the same two-stage process as train_greats_lossselect.py:
  1. Sample a `guiding_size` candidate pool from the guiding dataset.
  2. Forward-pass the pool (no grad), compute per-sample loss.
  3. Keep the top `final_guiding_size` candidates by loss — this filtered batch
     is the real guiding batch used for GREATS scoring.

Every --save_s_every steps, in addition to the raw [B_tr, B_gu] S matrix (same
as train_greats_savematrix.py), the mean loss on that step's *filtered* final
guiding batch is also logged — both printed and stored in the record — since
that's the quantity the loss-based filtering is trying to push up (harder
guiding samples).

JSON schema (saved to <checkpoints>/s_matrix.json):
{
  "config": { ...all args... },
  "records": [
    {
      "global_step":      100,
      "epoch":            1,
      "B_tr":             32,
      "B_gu":             8,           // == final_guiding_size
      "S":                [[...], ...],   // [B_tr, B_gu]
      "row_scores":       [...],          // [B_tr] final scores used for topk
      "selected":         [i0, i1, ...],  // selected row indices
      "guide_losses":     [...],          // [B_gu] per-sample loss of the filtered guiding batch
      "guide_grad_norms": [...],          // [B_gu] raw gradient norm of each guiding sample
      "guide_loss_mean":  0.1234          // mean(guide_losses) — the logged quantity
    },
    ...
  ]
}

Additionally, every --guide_index_every GREATS-active steps (default: every
step), the underlying dataset indices of the *selected* final guiding samples
are logged to <checkpoints>/guide_indices.json — this is what you'd use to
measure how much overlap there is between the guiding samples picked on
consecutive steps (see visualize_guide_overlap.py):
{
  "config": { ...all args... },
  "final_guiding_size": 8,
  "steps": [
    {"global_step": 1, "epoch": 1, "guide_indices": [i0, i1, ...]},
    ...
  ]
}

Every --save_s_every steps (same cadence as s_matrix.json), the per-sample
loss of *every* sample in the whole guiding/validation dataset is also
computed (one extra forward pass over the full split) and saved to
<checkpoints>/val_loss_snapshots.json, along with which of those samples were
selected as the final guiding batch that step — this is what you'd use to see
where the loss-selected samples sit within the overall validation loss
distribution (see visualize_val_loss.py):
{
  "config": { ...all args... },
  "dataset_len": 12345,
  "snapshots": [
    {
      "global_step":       100,
      "epoch":             1,
      "val_losses":        [l0, l1, ..., l_{N-1}],   // [dataset_len], per dataset index
      "selected_indices":  [i0, i1, ...]              // dataset indices selected this step
    },
    ...
  ]
}

Same cadence again, but for raw per-sample gradient norm instead of loss —
saved to <checkpoints>/val_gradnorm_snapshots.json (same schema, "val_losses"
replaced by "val_gradnorms"). This is much more expensive than the loss
snapshot: it requires a forward+backward pass with per-layer activation/
gradient caching for every chunk of the dataset (see --val_gradnorm_batch_size,
--no_val_gradnorms), not just a plain forward pass. visualize_val_loss.py works
on either file via --value_key.

Also at that same cadence, a full model checkpoint is saved to
<checkpoints>/step_ckpts/step_<global_step>.pth (see --no_step_ckpts). Unlike
the per-epoch best_e<N>.pth checkpoints, these are aligned exactly with the
S-matrix / val-loss / val-gradnorm snapshots, so visualize_val_loss.py's
--mode examples can load the model's *actual* weights at that step and plot
its real prediction alongside the ground truth, instead of approximating from
whichever epoch boundary happens to be nearby.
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
)
from train_greats_lossselect import _per_sample_loss
from train_greats_savematrix import select_and_return_s

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model    = _cats_train.build_model
training_step  = _cats_train.training_step
_Tee           = _cats_train._Tee
_random_select = _cats_train._random_select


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


@torch.no_grad()
def _full_dataset_losses(model: nn.Module, dataset, pred_len: int, device, batch_size: int = 256) -> torch.Tensor:
    """Per-sample MSE loss for every sample in `dataset` (e.g. the whole guiding/
    validation split), in dataset-index order.

    Uses its own shuffle=False DataLoader so the returned tensor's position i
    corresponds directly to dataset index i — needed to line up with
    guide_indices highlighting. Independent of guiding_size / final_guiding_size:
    this always covers the full dataset, not just the sampled pool.
    """
    was_train = model.training
    model.eval()

    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    losses = []
    for bx, by, _, _ in loader:
        bx = bx.float().to(device)
        by = by.float().to(device)
        out = model(bx)[:, -pred_len:, :]
        tgt = by[:, -pred_len:, :]
        l = ((out - tgt) ** 2).mean(dim=tuple(range(1, out.dim())))
        losses.append(l.cpu())

    if was_train:
        model.train()
    return torch.cat(losses)


def _batch_grad_norms(model: nn.Module, bx: torch.Tensor, by: torch.Tensor,
                       pred_len: int, device) -> torch.Tensor:
    """Per-sample raw gradient norm for one batch, considered on its own (no
    train-side comparison — just this batch's own per-sample gradients).

    Same layer-wise construction as train_greats._compute_scores, but
    accumulates a running sum-of-squares per layer instead of concatenating
    every layer's [B, H*K] piece into one [B, D_total] tensor before taking
    the norm (see train_greats_lossselect_fullgradwarm_savematrix.py for why
    that matters at scale — same fix applied here from the start).
    """
    was_train = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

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

    sq_sum: torch.Tensor | None = None

    def _accumulate(part: torch.Tensor):
        nonlocal sq_sum
        s = part.pow(2).sum(dim=1)
        sq_sum = s if sq_sum is None else sq_sum + s

    with torch.no_grad():
        for cache in caches.values():
            mod     = cache.module
            b_by_ci = {ci: Bg for ci, Bg in cache.B_pairs}

            for ci, A in enumerate(cache.A_list):
                if A is None:
                    continue
                Bg = b_by_ci.get(ci)
                if Bg is None:
                    continue
                A_n, ok_a = _to_bth(A, B, n_vars)
                B_n, ok_b = _to_bth(Bg, B, n_vars)
                if not (ok_a and ok_b):
                    continue

                A_f = A_n.float()
                B_f = B_n.float()

                if isinstance(mod, nn.Linear):
                    _accumulate(torch.einsum('bth,btk->bhk', A_f, B_f).reshape(B, -1))
                    if mod.bias is not None:
                        _accumulate(B_f.sum(1))
                elif isinstance(mod, nn.LayerNorm):
                    def _xhat(X, _eps=mod.eps):
                        m = X.mean(-1, keepdim=True)
                        v = X.var(-1, unbiased=False, keepdim=True)
                        return (X - m) / (v + _eps).sqrt()
                    _accumulate((B_f * _xhat(A_f)).sum(1))
                    if mod.bias is not None:
                        _accumulate(B_f.sum(1))

    if was_train:
        model.train()
    if sq_sum is None:
        return torch.zeros(B)
    return sq_sum.sqrt().cpu()


def _full_dataset_grad_norms(model: nn.Module, dataset, pred_len: int, device,
                              batch_size: int = 64) -> torch.Tensor:
    """Per-sample raw gradient norm for every sample in `dataset`, in dataset-
    index order. Much heavier than _full_dataset_losses: needs a forward+
    backward pass with hook-based activation caching per chunk, hence the
    smaller default batch_size.
    """
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    norms = []
    for bx, by, _, _ in loader:
        norms.append(_batch_grad_norms(model, bx, by, pred_len, device))
    return torch.cat(norms)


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
    p.add_argument('--greats_start_step', type=int,   default=0)
    p.add_argument('--greats_pause',      type=int,   default=0,
                   help='Steps to skip between GREATS applications, after greats_start_step. '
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
    p.add_argument('--val_loss_batch_size', type=int, default=256,
                   help='Batch size used for the full guiding/validation-dataset forward pass '
                        'saved every --save_s_every steps to val_loss_snapshots.json (default: 256). '
                        'Independent of guiding_size/final_guiding_size — this always covers the '
                        'whole dataset.')
    p.add_argument('--val_gradnorm_batch_size', type=int, default=64,
                   help='Batch size used for the full guiding/validation-dataset forward+backward '
                        'pass saved every --save_s_every steps to val_gradnorm_snapshots.json '
                        '(default: 64). Smaller than --val_loss_batch_size since this needs '
                        'per-layer activation/gradient caching, not just a plain forward pass.')
    p.add_argument('--no_val_gradnorms', action='store_true',
                   help='Skip the full-dataset gradient-norm snapshot (val_gradnorm_snapshots.json). '
                        'It is considerably more expensive than the loss snapshot (forward+backward '
                        'with hooks over the whole guiding dataset, every --save_s_every steps).')
    p.add_argument('--no_step_ckpts', action='store_true',
                   help='Skip saving a model checkpoint at every --save_s_every step '
                        '(<checkpoints>/step_ckpts/step_<N>.pth). These let visualize_val_loss.py\'s '
                        '--mode examples show the model\'s *actual* prediction at that exact step, '
                        'rather than approximating from the nearest epoch-end checkpoint.')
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

    step_ckpt_dir = os.path.join(args.checkpoints, 'step_ckpts')
    if not args.no_step_ckpts:
        os.makedirs(step_ckpt_dir, exist_ok=True)

    guide_dataset = guiding_pool.loader.dataset
    print(f'  guiding/validation dataset size: {len(guide_dataset):,}', flush=True)

    tee         = _Tee(os.path.join(args.checkpoints, 'log.txt'))
    log_every   = max(1, len(train_loader) // 100)
    global_step = 0
    records     = []
    guide_index_records = []
    val_loss_records     = []
    val_gradnorm_records = []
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
                greats_active = (
                    global_step >= args.greats_start_step
                    and (global_step - args.greats_start_step) % (args.greats_pause + 1) == 0
                )

                guide_losses     = None
                guide_grad_norms = None
                guide_dataset_indices = None
                if greats_active:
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
                    if not args.no_step_ckpts:
                        torch.save(model.state_dict(),
                                   os.path.join(step_ckpt_dir, f'step_{global_step}.pth'))

                    guide_loss_mean = float(guide_losses.mean())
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
                        'guide_loss_mean':  guide_loss_mean,
                    })
                    print(f'  [S-matrix] step {global_step}  '
                          f'guide_loss_mean={guide_loss_mean:.4f}', flush=True)

                    # Full validation-set loss snapshot, with the selected final
                    # guiding samples highlighted (see visualize_val_loss.py)
                    full_val_losses = _full_dataset_losses(
                        model, guide_dataset, args.pred_len, device,
                        batch_size=args.val_loss_batch_size,
                    )
                    val_loss_records.append({
                        'global_step':      global_step,
                        'epoch':            epoch,
                        'val_losses':       full_val_losses.tolist(),
                        'selected_indices': guide_dataset_indices or [],
                    })

                    # Full validation-set gradient-norm snapshot (expensive: forward+
                    # backward with hooks over the whole dataset)
                    if not args.no_val_gradnorms:
                        full_val_gradnorms = _full_dataset_grad_norms(
                            model, guide_dataset, args.pred_len, device,
                            batch_size=args.val_gradnorm_batch_size,
                        )
                        val_gradnorm_records.append({
                            'global_step':      global_step,
                            'epoch':            epoch,
                            'val_gradnorms':    full_val_gradnorms.tolist(),
                            'selected_indices': guide_dataset_indices or [],
                        })

                # Log selected final-guiding sample indices (for overlap analysis)
                if (greats_active and guide_dataset_indices is not None
                        and global_step % args.guide_index_every == 0):
                    guide_index_records.append({
                        'global_step':    global_step,
                        'epoch':          epoch,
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

    # Write full validation-loss snapshot log
    vl_path = os.path.join(args.checkpoints, 'val_loss_snapshots.json')
    with open(vl_path, 'w') as f:
        json.dump({
            'config':      vars(args),
            'dataset_len': len(guide_dataset),
            'snapshots':   val_loss_records,
        }, f)
    print(f'Val-loss snapshot log saved → {vl_path}  ({len(val_loss_records)} snapshots)', flush=True)

    # Write full validation-gradnorm snapshot log
    if not args.no_val_gradnorms:
        vg_path = os.path.join(args.checkpoints, 'val_gradnorm_snapshots.json')
        with open(vg_path, 'w') as f:
            json.dump({
                'config':      vars(args),
                'dataset_len': len(guide_dataset),
                'snapshots':   val_gradnorm_records,
            }, f)
        print(f'Val-gradnorm snapshot log saved → {vg_path}  ({len(val_gradnorm_records)} snapshots)', flush=True)

    return model


if __name__ == '__main__':
    train(build_args())
