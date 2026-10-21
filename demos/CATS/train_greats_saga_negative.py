#!/usr/bin/env python3
"""SAGA-guided GREATS trained on the *negatively* aligned samples — control arm.

Mirror of `train_greats_saga_positive.py`. Identical to `train_greats_saga.py`
except the selection step:

    train_greats_saga.py             sel = topk(scores, k = selection_ratio · B)
    train_greats_saga_positive.py    sel = { i : score_i > 0 }
    this file                        sel = { i : score_i < 0 }

with `scores = G_tr @ ĝ_val` and `ĝ_val` the SAGA control-variate estimate over a
`--saga_pool_size` pool. The projector, cache, init pass and `--no_saga`
fallback are imported unchanged from `train_greats_saga.py`, so the only
difference from the positive script is the comparison direction (and the
ordering, ascending, so `--max_keep` takes the most harmful windows).

What this is for
----------------
A falsification test, not a method. The score predicts the change in validation
loss from including a window, so a negative score says the window should hurt.
If training exclusively on negatively-scored windows is *not* worse than a
random subset of the same size, the estimator carries no usable signal.

The quantity of interest is the gap between the three arms at matched budget:

    positive-only   <   random   <   negative-only          (if the score works)

which is an oracle-free, cheap approximation to the question [19] answers with
TSLOO retraining — and which eighteen of the nineteen papers never ask at all
(**D0** / **OP13**).

Run it with **and** without `--no_saga`. The size of the positive/negative gap
is itself a measure of guide precision: a noisier guide should shrink it. That
makes this pair the natural companion to the sign-stability measurement, since
both ask how much the sign of the score is worth.

Budget matching
---------------
The negative set is small (~15–25% of a batch in smoke runs) and varies per
step, so an unmatched comparison confounds "these windows are harmful" with
"there were fewer of them". For the clean three-arm experiment, pin it:

    --min_keep 16 --max_keep 16      exactly the 16 most-negative windows,
                                     the exact mirror of --selection_ratio 0.5

Realized fractions are logged per step and printed at the end regardless.

Usage
-----
    python train_greats_saga_negative.py --data ETTh1 --greats_data ETTh1 \
        --dataset_path ../local_data --univariate \
        --saga_pool_size 4096 --saga_init_size 4096 --saga_batch_size 32 \
        --saga_chunk_size 64 --saga_proj_rank 8 --greats_start_step 100 \
        --min_keep 16 --max_keep 16 \
        --checkpoints ./runs/saga_negative/ETTh1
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
# Negative-alignment selection
# ---------------------------------------------------------------------------

@torch.no_grad()
def _select_negative(scores, threshold=0.0, min_keep=1, max_keep=0):
    """Indices of every sample below `threshold`, most negative first."""
    order = torch.argsort(scores, descending=False)
    k = int((scores < threshold).sum().item())
    if min_keep > 0:
        k = max(k, min(min_keep, scores.numel()))
    if max_keep > 0:
        k = min(k, max_keep)
    return order[:k]


def select_by_saga_ghost_negative(
    model, train_batch, val_batch, val_idx, cache, projector, args, device
):
    """SAGA-guided scoring, then keep everything with a negative score.

    Returns (sel_idx, selected_batch, info); selected_batch is None when the
    selection is empty, possible only under --min_keep 0.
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
        n_neg  = int((scores < args.score_threshold).sum().item())
        info.update({
            'n_neg':         n_neg,
            'frac_negative': n_neg / B_tr,
            'score_mean':    float(scores.mean().item()),
            'score_std':     float(scores.std().item()) if B_tr > 1 else 0.0,
            'score_max':     float(scores.max().item()),
            'score_min':     float(scores.min().item()),
            'g_hat_norm':    float(g_hat.norm().item()),
        })
        sel_idx = _select_negative(scores, args.score_threshold,
                                   args.min_keep, args.max_keep)
        if sel_idx.numel():
            info['score_sel_mean'] = float(scores[sel_idx].mean().item())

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
        description='CATS — SAGA-guided GREATS on negatively-aligned samples (control)')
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
    p.add_argument('--saga_pool_size',    type=int, default=2048)
    p.add_argument('--saga_batch_size',   type=int, default=32)
    p.add_argument('--saga_init_size',    type=int, default=0,
                   help='Windows used for the initialization pass (0 = whole pool).')
    p.add_argument('--saga_proj_rank',    type=int, default=16)
    p.add_argument('--saga_seed',         type=int, default=0)
    p.add_argument('--saga_resync_every', type=int, default=500)
    p.add_argument('--saga_cache_device', type=str, default='gpu', choices=['gpu', 'cpu'])
    p.add_argument('--saga_chunk_size',   type=int, default=64)
    p.add_argument('--no_saga',           action='store_true',
                   help='Disable the control variate (plain batch-mean guide). The '
                        'positive/negative gap should shrink with a noisier guide.')
    # GREATS
    p.add_argument('--greats_start_step', type=int, default=0)
    # --- negative-alignment rule ---
    p.add_argument('--score_threshold', type=float, default=0.0,
                   help='Cutoff on the alignment score (default 0.0).')
    p.add_argument('--min_keep', type=int, default=1,
                   help='Minimum windows to keep when too few are negative; the most '
                        'negative are taken. 0 = skip the step (also skips the scheduler).')
    p.add_argument('--max_keep', type=int, default=0,
                   help='Cap on windows kept per step (0 = uncapped). Set --min_keep and '
                        '--max_keep equal for a budget-matched control.')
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

    print(f'  rule: keep score < {args.score_threshold}  (ANTI-GUIDE CONTROL)'
          f'  min_keep={args.min_keep}  max_keep={args.max_keep or "none"}', flush=True)

    val_rng = torch.Generator().manual_seed(args.saga_seed + 2)

    global_step   = 0
    loss_records  = []
    skipped_steps = 0
    frac_log, neg_log, epoch_fracs = [], [], []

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

                    _, sel_batch, info = select_by_saga_ghost_negative(
                        model, train_batch, val_batch, val_idx,
                        cache, projector, args, device)
                    rec.update(info)
                    if 'frac_selected' in info:
                        frac_log.append(info['frac_selected'])
                        epoch_fracs.append(info['frac_selected'])
                    if 'frac_negative' in info:
                        neg_log.append(info['frac_negative'])

                    if sel_batch is None:            # nothing negative, min_keep=0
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
                    extra  = (f'  kept={np.mean(frac_log):.1%}  neg={np.mean(neg_log):.1%}'
                              if frac_log else '')
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  [GREATS {status}  cache {cache.count}/{N}]{extra}',
                          flush=True)
                    frac_log, neg_log = [], []

            ckpt_path = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)
            kept = f'  kept={np.mean(epoch_fracs):.1%}' if epoch_fracs else ''
            print(f'Epoch {epoch}/{args.train_epochs}  train={np.mean(epoch_losses):.4f}'
                  f'{kept}  -> {ckpt_path}', flush=True)

        print('Done.', flush=True)
    finally:
        tee.close()

    fracs = [r['frac_selected'] for r in loss_records if 'frac_selected' in r]
    negs  = [r['frac_negative'] for r in loss_records if 'frac_negative' in r]
    if fracs:
        print(f'Realized selection fraction: mean={np.mean(fracs):.3f}'
              f'  min={np.min(fracs):.3f}  max={np.max(fracs):.3f}', flush=True)
        print(f'Negative fraction: mean={np.mean(negs):.3f}  std={np.std(negs):.3f}',
              flush=True)
    if skipped_steps:
        print(f'Skipped steps (nothing negative): {skipped_steps}', flush=True)

    loss_path = os.path.join(args.checkpoints, 'loss_log.json')
    with open(loss_path, 'w') as f:
        json.dump({'config': vars(args), 'steps': loss_records,
                   'skipped_steps': skipped_steps}, f)
    print(f'Loss log saved → {loss_path}', flush=True)

    return model


if __name__ == '__main__':
    train(build_args())
