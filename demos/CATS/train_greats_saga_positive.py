#!/usr/bin/env python3
"""SAGA-guided GREATS with a positive-alignment rule instead of a fixed ratio.

Identical to `train_greats_saga.py` in every respect except the selection step:

    train_greats_saga.py    sel = topk(scores, k = round(selection_ratio · B))
    this file               sel = { i : score_i > 0 }

with `scores = G_tr @ ĝ_val` and `ĝ_val` the SAGA control-variate estimate

    ĝ_val,t = h̄ + (1/|B_t|) Σ_{i∈B_t} [ g_i(θ_t) − h_i ]

over a pool of `--saga_pool_size` validation windows. Everything else — the
projection, the cache, the resync, the `--no_saga` fallback — is imported
unchanged from `train_greats_saga.py`, so the two differ in exactly one line.

Why the pair matters
--------------------
This is the companion to `train_greats_positive.py`, and together they are a
controlled test of one claim:

> Top-k needs only the **ranking** to be roughly right. A threshold at zero
> needs the **sign** to be right. Sign-level decisions are therefore licensed by
> guide precision, not by the selection rule.

`train_greats_positive.py` applies the rule with a fresh `--guiding_size`
minibatch as the guide — a high-variance estimate, so `sign(⟨g_i, ĝ_val⟩)` is
near-arbitrary for any candidate whose true score is small. This file applies
the same rule with a variance-reduced guide. If positive-selection works here
and fails there, the claim holds.

Conveniently, this script alone gives two of the three arms: `--no_saga` uses
the plain batch mean of the same `--saga_batch_size` validation draw through an
otherwise identical code path, so the guide's variance changes and nothing else
does. `--saga_pool_size` then sweeps precision continuously.

Three things that affect the sign, and are all logged
-----------------------------------------------------
1. **Guide variance** — the point of the experiment. Watch `frac_positive`:
   under a pure-noise guide the sign is a coin flip and it sits at ≈0.5; under
   an informative guide it should start away from 0.5 and drift back toward it
   as training converges and `g_val → 0`.
2. **Projection noise** — scores are computed on rank-`--saga_proj_rank`
   sketches, which preserve inner products only in expectation with variance
   `O(1/r)`. At `r=16` the sketch alone can flip the sign of a small score, so
   `--saga_proj_rank` is a second precision knob, independent of SAGA.
3. **Gradient scale** — `_scoring_backward` in the SAGA path uses
   `((out−tgt)**2).mean(dim=(1,2)).sum()`, so per-sample gradients are exact
   rather than carrying the `1/B_total` factor of the plain GREATS path. The
   sign is unaffected either way (the factor is positive), but the score
   *magnitudes* are not comparable between the two scripts — only the fractions
   are.

Budget behaviour
----------------
The number selected varies per step, so **the realized selection fraction must
be reported when comparing against a fixed-ratio run**, or a win may just be
more data. Logged per step, summarised per epoch and at the end.

    --min_keep N   fall back to the top N by score when fewer are positive
                   (default 1: never take an empty step)
    --min_keep 0   skip the optimizer step entirely when nothing is positive;
                   this also skips scheduler.step(), so OneCycleLR will not
                   complete its anneal. Skip count is logged.
    --max_keep N   cap the selection (0 = uncapped) for compute control.
    --score_threshold T   cutoff other than 0.0.

Usage
-----
    python train_greats_saga_positive.py --data ETTh1 --greats_data ETTh1 \
        --dataset_path ../local_data --univariate \
        --saga_pool_size 2048 --saga_batch_size 32 --saga_proj_rank 16 \
        --greats_start_step 100 --checkpoints ./runs/saga_positive/ETTh1

    # the guide-precision arm inside one script
    ... --no_saga                       # plain batch-mean guide
    ... --saga_pool_size 128            # smaller pool, less precise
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
from train_greats_saga import (
    _GradProjector,
    _project_grads,
    _scoring_backward,
    _SAGACache,
    _build_val_pool,
    _collate,
    _init_cache,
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
# Positive-alignment selection
# ---------------------------------------------------------------------------

@torch.no_grad()
def _select_positive(scores, threshold=0.0, min_keep=1, max_keep=0):
    """Indices of every sample above `threshold`, in descending score order."""
    order = torch.argsort(scores, descending=True)
    k = int((scores > threshold).sum().item())
    if min_keep > 0:
        k = max(k, min(min_keep, scores.numel()))
    if max_keep > 0:
        k = min(k, max_keep)
    return order[:k]


def select_by_saga_ghost_positive(
    model, train_batch, val_batch, val_idx, cache, projector, args, device
):
    """SAGA-guided scoring, then keep everything with a positive score.

    Structurally identical to train_greats_saga.select_by_saga_ghost; only the
    final selection differs. Returns (sel_idx, selected_batch, info), with
    selected_batch None when the selection is empty (possible only under
    --min_keep 0).
    """
    was_train = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    bx_tr, by_tr, bxm_tr, bym_tr = train_batch
    bx_va, by_va, _, _ = val_batch

    B_tr   = bx_tr.shape[0]
    B_va   = bx_va.shape[0]
    n_vars = bx_tr.shape[2]

    bx_tr = bx_tr.float().to(device)
    by_tr = by_tr.float().to(device)
    bx_va = bx_va.float().to(device)
    by_va = by_va.float().to(device)

    bx_all = torch.cat([bx_tr, bx_va], dim=0)
    by_all = torch.cat([by_tr, by_va], dim=0)

    caches, _ = _scoring_backward(model, bx_all, by_all, args.pred_len)
    G = _project_grads(caches, B_tr + B_va, n_vars, projector)

    info: dict = {}
    if G is None:
        sel_idx = torch.arange(min(1, B_tr), device=device)
        info['scores_ok'] = False
    else:
        G_tr = G[:B_tr]
        G_va = G[B_tr:]

        if args.no_saga:
            g_hat = G_va.mean(dim=0)                      # plain GREATS guide
        else:
            g_hat = cache.estimate(val_idx, G_va).to(G_tr.device)
            cache.update(val_idx, G_va)                   # refresh AFTER estimating

        scores = G_tr @ g_hat
        n_pos  = int((scores > args.score_threshold).sum().item())
        info.update({
            'n_pos':         n_pos,
            'frac_positive': n_pos / B_tr,
            'score_mean':    float(scores.mean().item()),
            'score_std':     float(scores.std().item()) if B_tr > 1 else 0.0,
            'score_max':     float(scores.max().item()),
            'score_min':     float(scores.min().item()),
            'g_hat_norm':    float(g_hat.norm().item()),
        })
        sel_idx = _select_positive(scores, args.score_threshold,
                                   args.min_keep, args.max_keep)

    info['n_selected']    = int(sel_idx.numel())
    info['frac_selected'] = float(sel_idx.numel()) / B_tr

    if was_train:
        model.train()

    if sel_idx.numel() == 0:
        return sel_idx, None, info

    def _sel(t):
        return t[sel_idx.cpu()] if isinstance(t, torch.Tensor) else t

    selected = (_sel(bx_tr.cpu()), _sel(by_tr.cpu()), _sel(bxm_tr), _sel(bym_tr))
    return sel_idx, selected, info


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(
        description='CATS — SAGA-guided GREATS keeping every positively-aligned sample')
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
    p.add_argument('--select_ratio',    type=float, default=None,
                   help='Random sub-selection ratio during warm-up only.')
    # SAGA
    p.add_argument('--saga_pool_size',    type=int, default=2048,
                   help='Validation windows in the SAGA pool (the guide precision knob).')
    p.add_argument('--saga_batch_size',   type=int, default=32,
                   help='Validation windows drawn per step to refresh the estimate.')
    p.add_argument('--saga_init_size',    type=int, default=0,
                   help='Windows used for the initialization pass (0 = whole pool).')
    p.add_argument('--saga_proj_rank',    type=int, default=16,
                   help='Sketch rank per (layer, axis). Also a sign-precision knob: the '
                        'projection preserves inner products only in expectation, with '
                        'variance O(1/r).')
    p.add_argument('--saga_seed',         type=int, default=0)
    p.add_argument('--saga_resync_every', type=int, default=500)
    p.add_argument('--saga_cache_device', type=str, default='gpu', choices=['gpu', 'cpu'])
    p.add_argument('--saga_chunk_size',   type=int, default=64)
    p.add_argument('--no_saga',           action='store_true',
                   help='Disable the control variate: use the plain batch mean of the '
                        'validation draw. Same code path, noisier guide — this is the '
                        'control arm for the sign-reliability experiment.')
    # GREATS
    p.add_argument('--greats_start_step', type=int, default=0)
    # --- positive-alignment rule ---
    p.add_argument('--score_threshold', type=float, default=0.0,
                   help='Cutoff on the alignment score (default 0.0).')
    p.add_argument('--min_keep', type=int, default=1,
                   help='Minimum windows to keep when too few are positive. '
                        '0 = skip the optimizer step (also skips the LR scheduler).')
    p.add_argument('--max_keep', type=int, default=0,
                   help='Cap on windows kept per step (0 = uncapped).')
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

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f'Config saved → {cfg_path}', flush=True)
    tee = _Tee(os.path.join(args.checkpoints, 'log.txt'))
    log_every = max(1, len(train_loader) // 100)

    # --- SAGA setup (identical to train_greats_saga.py) --------------------
    print('Preparing SAGA validation pool ...', flush=True)
    val_ds, pool = _build_val_pool(args)
    N = len(pool)
    print(f'  val split={len(val_ds):,}  pool N={N:,}  |B_t|={args.saga_batch_size}',
          flush=True)

    projector    = _GradProjector(args.saga_proj_rank, args.saga_seed, device)
    cache_device = device if args.saga_cache_device == 'gpu' else torch.device('cpu')

    probe_bx, probe_by, _, _ = _collate(val_ds, pool[: min(2, N)])
    model.zero_grad(set_to_none=True)
    probe_caches, _ = _scoring_backward(
        model, probe_bx.float().to(device), probe_by.float().to(device), args.pred_len)
    probe_G = _project_grads(probe_caches, probe_bx.shape[0], probe_bx.shape[2], projector)
    if probe_G is None:
        raise RuntimeError('No scoreable layers found — cannot run SAGA.')
    D_proj = probe_G.shape[1]
    del probe_caches, probe_G

    print(f'  projected dim D={D_proj:,} (rank={args.saga_proj_rank})'
          f'  cache={N * D_proj * 4 / 1e6:.1f} MB on {cache_device}', flush=True)

    cache = _SAGACache(N, D_proj, cache_device, resync_every=args.saga_resync_every)
    if not args.no_saga:
        _init_cache(model, val_ds, pool, cache, projector, args, device)
    else:
        print('  --no_saga: control variate disabled, using plain batch mean', flush=True)

    print(f'  rule: keep score > {args.score_threshold}'
          f'  min_keep={args.min_keep}  max_keep={args.max_keep or "none"}', flush=True)

    val_rng = torch.Generator().manual_seed(args.saga_seed + 2)

    global_step   = 0
    loss_records  = []
    skipped_steps = 0
    frac_log, pos_log = [], []
    epoch_fracs = []

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []
            epoch_fracs  = []

            for step, train_batch in enumerate(train_loader, 1):
                greats_active = global_step >= args.greats_start_step

                rec = {'global_step': global_step + 1, 'epoch': epoch, 'step': step,
                       'lr': float(scheduler.get_last_lr()[0]),
                       'greats_active': greats_active, 'cache_count': cache.count}

                if greats_active:
                    k_val   = min(args.saga_batch_size, N)
                    val_idx = torch.randperm(N, generator=val_rng)[:k_val]
                    val_batch = _collate(val_ds, pool[val_idx])

                    _, sel_batch, info = select_by_saga_ghost_positive(
                        model, train_batch, val_batch, val_idx,
                        cache, projector, args, device)
                    rec.update(info)
                    if 'frac_selected' in info:
                        frac_log.append(info['frac_selected'])
                        epoch_fracs.append(info['frac_selected'])
                    if 'frac_positive' in info:
                        pos_log.append(info['frac_positive'])

                    if sel_batch is None:            # nothing positive, min_keep=0
                        skipped_steps += 1
                        rec['loss'] = None
                        rec['skipped'] = True
                        loss_records.append(rec)
                        global_step += 1
                        continue
                    train_batch = sel_batch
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

                if step % log_every == 0 or step == len(train_loader):
                    status = 'on' if greats_active else 'warmup'
                    extra  = (f'  kept={np.mean(frac_log):.1%}  pos={np.mean(pos_log):.1%}'
                              if frac_log else '')
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  [GREATS {status}  cache {cache.count}/{N}]{extra}',
                          flush=True)
                    frac_log, pos_log = [], []

            ckpt_path = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)
            kept = f'  kept={np.mean(epoch_fracs):.1%}' if epoch_fracs else ''
            print(f'Epoch {epoch}/{args.train_epochs}  train={np.mean(epoch_losses):.4f}'
                  f'{kept}  -> {ckpt_path}', flush=True)

        print('Done.', flush=True)
    finally:
        tee.close()

    fracs = [r['frac_selected'] for r in loss_records if 'frac_selected' in r]
    poss  = [r['frac_positive'] for r in loss_records if 'frac_positive' in r]
    if fracs:
        print(f'Realized selection fraction: mean={np.mean(fracs):.3f}'
              f'  min={np.min(fracs):.3f}  max={np.max(fracs):.3f}', flush=True)
        print(f'Positive fraction: mean={np.mean(poss):.3f}  std={np.std(poss):.3f}'
              f'  (0.5 with std ~1/sqrt(B) means the sign carries no information)',
              flush=True)
    if skipped_steps:
        print(f'Skipped steps (no positive samples): {skipped_steps}', flush=True)

    loss_path = os.path.join(args.checkpoints, 'loss_log.json')
    with open(loss_path, 'w') as f:
        json.dump({'config': vars(args), 'steps': loss_records,
                   'skipped_steps': skipped_steps}, f)
    print(f'Loss log saved → {loss_path}', flush=True)

    return model


if __name__ == '__main__':
    train(build_args())
