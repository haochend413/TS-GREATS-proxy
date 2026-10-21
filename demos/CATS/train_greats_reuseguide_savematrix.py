#!/usr/bin/env python3
"""train_greats_savematrix.py, but each guiding batch is reused across
multiple consecutive training steps, tracing how its per-sample loss evolves
as the model gets updated.

Normally (train_greats_savematrix.py), a fresh guiding batch is drawn every
GREATS-active step, scored once, and thrown away. Here, once a guiding batch
is drawn, it's held fixed for --guide_reuse_steps consecutive GREATS-active
steps: at each of those steps, GREATS scoring/training-sample-selection still
runs fresh (using the *current* model against the *same* held guiding batch),
but after the model is updated, the same guiding batch's loss is recomputed
under the new weights and recorded. After --guide_reuse_steps steps, a new
guiding batch is drawn and the cycle repeats.

This directly answers "how does each guiding sample's loss fluctuate while it
keeps being used as the alignment signal, step after step" — rather than only
ever seeing a guiding batch once before it's discarded.

--guide_reuse_steps 1 reproduces train_greats_savematrix.py's original
behavior exactly (fresh batch every active step).

Every time a guiding batch's reuse window completes, its trace is written to
its own file: <checkpoints>/guide_traces/trace_batch<NNNN>_step<NNNNNN>.json
{
  "batch_id":          3,
  "guide_indices":     [i0, i1, ...],         // dataset indices of this window's guiding batch
  "start_global_step": 21,
  "end_global_step":   25,
  "guide_reuse_steps": 5,
  "complete":          true,                  // false only for a partial trailing window at end of training
  "baseline_loss":     [l0, l1, ...],         // [B_gu] loss when this batch was first drawn, before any update in this window
  "steps": [
    {"global_step": 21, "step_in_window": 1, "guide_losses": [...]},  // [B_gu] loss AFTER that step's model update
    {"global_step": 22, "step_in_window": 2, "guide_losses": [...]},
    ...
  ]
}

The usual s_matrix.json (S matrix, row_scores, selected indices, guide_losses/
guide_grad_norms at the pre-update moment, every --save_s_every steps) is
still produced exactly as in train_greats_savematrix.py.

Also (see --no_step_ckpts to disable): a model checkpoint is saved to
<checkpoints>/step_ckpts/step_<global_step>.pth right when each window
finishes (its "end" state), plus one checkpoint at step_000000.pth before any
training happens. This is deliberately sparse — only two points per window,
not every step — since it exists solely so visualize_guide_reuse.py's
--mode sample can load the model's *actual* weights at the start and end of
one specific window and show its real prediction, not an approximation. A
window's "start" state is exactly the previous window's "end" checkpoint (or
step_000000.pth for the first window) — note this is only exact when
--greats_pause is 0; with pausing, plain (non-GREATS) training steps between
windows also update the model, so the "start" checkpoint would be slightly
stale relative to the window's actual first active step.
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
    _register_scoring_hooks,
    _to_bth,
    _compute_scores,
    _GuidingPool,
)
from train_greats_lossselect import _per_sample_loss

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model   = _cats_train.build_model
training_step = _cats_train.training_step
_Tee          = _cats_train._Tee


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


# ---------------------------------------------------------------------------
# Guide gradient norm helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def _guide_raw_grad_norms(caches, B_tr, B_gu, n_vars):
    """Compute the L2 norm of each guide sample's raw (un-normalised) gradient vector.
    Returns a CPU FloatTensor of shape [B_gu], or zeros if no layers captured.
    """
    B_total = B_tr + B_gu
    gu_parts: list = []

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
                gu_parts.append(
                    torch.einsum('bth,btk->bhk', A_gu_, B_gu_).reshape(B_gu, -1))
                if mod.bias is not None:
                    gu_parts.append(B_gu_.sum(1))
            elif isinstance(mod, nn.LayerNorm):
                def _xhat(X, _eps=mod.eps):
                    m = X.mean(-1, keepdim=True)
                    v = X.var(-1, unbiased=False, keepdim=True)
                    return (X - m) / (v + _eps).sqrt()
                gu_parts.append((B_gu_ * _xhat(A_gu_)).sum(1))
                if mod.bias is not None:
                    gu_parts.append(B_gu_.sum(1))

    if not gu_parts:
        return torch.zeros(B_gu)
    G_gu = torch.cat(gu_parts, dim=1)   # [B_gu, D] — raw, un-normalised
    return G_gu.norm(dim=1).cpu()        # [B_gu]


# ---------------------------------------------------------------------------
# Selection — same as train_greats_savematrix but returns S + guide stats too
# ---------------------------------------------------------------------------

def select_and_return_s(
    model, train_batch, guide_batch, pred_len, device, selection_ratio
):
    """Like select_by_ghost but also returns the raw S matrix."""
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

    # Per-guide-sample MSE loss (pre-update, i.e. before this step's optimizer.step())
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
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(description='CATS — GREATS with S-matrix logging + guiding-batch reuse tracing')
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
    p.add_argument('--guiding_size',      type=int,   default=8)
    p.add_argument('--selection_ratio',   type=float, default=0.5)
    p.add_argument('--greats_start_step', type=int,   default=0)
    p.add_argument('--greats_pause',      type=int,   default=0,
                   help='Steps to skip between GREATS applications, after greats_start_step. '
                        '0 = every step, 1 = every other step, 2 = every third step, etc.')
    p.add_argument('--guide_reuse_steps', type=int,   default=1,
                   help='Number of consecutive GREATS-active steps to reuse the same guiding '
                        'batch before drawing a new one (default: 1 = fresh batch every active '
                        'step, identical to train_greats_savematrix.py). Only active steps count '
                        'toward this — paused-off steps (see --greats_pause) do not.')
    p.add_argument('--guiding_fixed',     action='store_true')
    p.add_argument('--guiding_from_end',  action='store_true')
    p.add_argument('--guiding_random',    action='store_true',
                   help='Draw a fresh random guiding_size batch each time a new batch is drawn, '
                        'instead of cycling through it sequentially. Ignored if --guiding_fixed is set.')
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
                   help='Save S matrix every this many global steps (default: 100)')
    p.add_argument('--no_step_ckpts', action='store_true',
                   help='Skip saving the reuse-window-aligned checkpoints '
                        '(<checkpoints>/step_ckpts/step_<N>.pth) used by visualize_guide_reuse.py\'s '
                        '--mode sample to show the model\'s actual prediction at the start/end of a '
                        'window. Only two points are ever saved per window (its end state, plus one '
                        'initial checkpoint before training starts) — not every step.')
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
    print(f'  guiding_size={args.guiding_size}  guide_reuse_steps={args.guide_reuse_steps}', flush=True)

    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = OneCycleLR(optimizer, max_lr=args.learning_rate,
                           steps_per_epoch=len(train_loader),
                           epochs=args.train_epochs)

    guiding_pool = _GuidingPool(args)

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    trace_dir = os.path.join(args.checkpoints, 'guide_traces')
    os.makedirs(trace_dir, exist_ok=True)

    step_ckpt_dir = os.path.join(args.checkpoints, 'step_ckpts')
    if not args.no_step_ckpts:
        os.makedirs(step_ckpt_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(step_ckpt_dir, 'step_000000.pth'))

    tee         = _Tee(os.path.join(args.checkpoints, 'log.txt'))
    log_every   = max(1, len(train_loader) // 100)
    global_step = 0
    records     = []
    steps_since_log  = 0
    active_since_log = 0

    # Guiding-batch reuse-window state
    current_guide_batch   = None
    current_guide_indices = None
    baseline_loss         = None
    window_steps          = []
    window_start_step     = None
    steps_on_batch        = 0
    batch_id              = 0
    n_traces_saved        = 0

    def _flush_window(complete: bool):
        nonlocal n_traces_saved
        if not window_steps:
            return
        end_step = window_steps[-1]['global_step']
        trace = {
            'batch_id':          batch_id,
            'guide_indices':     current_guide_indices,
            'start_global_step': window_start_step,
            'end_global_step':   end_step,
            'guide_reuse_steps': args.guide_reuse_steps,
            'complete':          complete,
            'baseline_loss':     baseline_loss,
            'steps':             window_steps,
        }
        trace_path = os.path.join(
            trace_dir, f'trace_batch{batch_id:04d}_step{end_step:06d}.json')
        with open(trace_path, 'w') as f:
            json.dump(trace, f)
        n_traces_saved += 1

        if not args.no_step_ckpts:
            torch.save(model.state_dict(), os.path.join(step_ckpt_dir, f'step_{end_step:06d}.pth'))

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
                if greats_active:
                    if current_guide_batch is None:
                        current_guide_batch   = guiding_pool.sample()
                        current_guide_indices = list(guiding_pool.last_indices)
                        batch_id      += 1
                        steps_on_batch = 0
                        window_steps   = []
                        baseline_loss  = None

                    (sel_idx, train_batch, S_matrix,
                     row_scores, guide_losses, guide_grad_norms) = select_and_return_s(
                        model, train_batch, current_guide_batch,
                        pred_len        = args.pred_len,
                        device          = device,
                        selection_ratio = args.selection_ratio,
                    )
                    if baseline_loss is None:
                        baseline_loss = guide_losses.detach().cpu().tolist()

                optimizer.zero_grad()
                loss = training_step(model, train_batch, device, args)
                loss.backward()
                optimizer.step()
                scheduler.step()
                epoch_losses.append(loss.item())
                global_step += 1

                if greats_active:
                    # Recompute the SAME guiding batch's loss under the model we
                    # just updated — this is the new per-step trace point.
                    post_loss = _per_sample_loss(
                        model, current_guide_batch, args.pred_len, device).tolist()
                    steps_on_batch += 1
                    if not window_steps:
                        window_start_step = global_step
                    window_steps.append({
                        'global_step':    global_step,
                        'step_in_window': steps_on_batch,
                        'guide_losses':   post_loss,
                    })

                    if steps_on_batch >= args.guide_reuse_steps:
                        _flush_window(complete=True)
                        current_guide_batch = None   # next active step draws a fresh one

                # Save S matrix + guide stats at requested interval
                if greats_active and S_matrix is not None and global_step % args.save_s_every == 0:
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

        # Flush a final, partial trailing window (if training stopped mid-window;
        # a window that already completed normally reset current_guide_batch to
        # None, so this correctly skips re-writing it).
        if current_guide_batch is not None and window_steps:
            _flush_window(complete=False)

        print('Done.', flush=True)
    finally:
        tee.close()

    # Write S-matrix log
    log_path = os.path.join(args.checkpoints, 's_matrix.json')
    with open(log_path, 'w') as f:
        json.dump({'config': vars(args), 'records': records}, f)
    print(f'S-matrix log saved → {log_path}  ({len(records)} snapshots)', flush=True)
    print(f'Guide-reuse traces saved → {trace_dir}  ({n_traces_saved} windows)', flush=True)
    if not args.no_step_ckpts:
        print(f'Window-aligned checkpoints saved → {step_ckpt_dir}  '
              f'({n_traces_saved + 1} files, incl. step_000000.pth)', flush=True)

    return model


if __name__ == '__main__':
    train(build_args())
