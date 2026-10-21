#!/usr/bin/env python3
"""GREATS with a static guide: the full validation gradient, computed once.

After warm-up, sweep the **entire** validation split once, accumulate the mean
gradient `ĝ_val`, freeze it, and use that single fixed direction to score every
training window for the rest of the run:

    score_i = <g_i(θ_t), ĝ_val(θ_warmup)>

This is the "score once after a brief warm-up" regime of [08] GIST, [01] IPROX
and [15] Influence Distillation, which is the opposite camp from [03] OPUS /
[16] DOTS / ours in disagreement **D1**. [08]'s Theorem 3.3 is the argument for
it: past the initial high-noise phase the task subspace stabilises, so a guide
computed once stays usable. [18] ERACS is the argument against: staleness is
real and fast. Nobody has measured which holds for a *targeted* signal in
forecasting — `--guide_probe_every` below measures it directly.

Why a static guide is cheaper, not just different
-------------------------------------------------
Because only the *aggregate* validation gradient is needed, three costs vanish:

1. **No per-step validation pass.** GREATS and SAGA both put a validation batch
   through the scoring forward/backward every step (32 train + 32 val = 64
   samples). Here the scoring pass sees the training batch only — roughly half
   the scoring cost.
2. **No projection.** The rank-`r` sketch in `train_greats_saga.py` exists to
   make an `N × D_proj` per-sample cache affordable. A single mean vector is
   ~1.1M floats (≈4.4 MB), so it is stored **exactly**, at full parameter
   resolution. Scores here carry no sketching noise at all — unlike SAGA, where
   `--saga_proj_rank 8` perturbs every score.
3. **No per-sample gradient is ever formed.** With a fixed `Ĝ`, the ghost
   identity collapses to a single contraction:

       <g_i, Ĝ> = Σ_t (A[t,:] Ĝᵀ) · B[t,:]      →  einsum('bth,kh,btk->b')

   so the `[B, d_in·d_out]` intermediate that `_compute_scores` builds is never
   materialised either.

The guide itself is computed by ordinary backprop over the val split (no ghost
hooks needed — only the mean is wanted), in `--guide_chunk_size` chunks.

Flags that matter
-----------------
    --guide_pool_size 0        use the whole validation split (default)
    --guide_warmup_step N      when to compute the guide; default = --greats_start_step
    --guide_refresh_every N    recompute every N steps (0 = never, i.e. fully static).
                               Sweeping this turns the script into the cadence
                               experiment: 0 is [08]'s one-shot regime, 1 is
                               per-step re-estimation, everything between is the
                               unexplored middle of **OP4**.
    --guide_probe_every N      every N steps, take a small fresh validation batch
                               and log cos(static guide, fresh guide). This is the
                               D1 measurement — how fast the frozen direction
                               rots — and it costs one small backward.

Usage
-----
    python train_greats_staticguide.py --data ETTh1 --greats_data ETTh1 \
        --dataset_path ../local_data --univariate \
        --greats_start_step 100 --selection_ratio 0.5 \
        --guide_probe_every 100 \
        --checkpoints ./runs/staticguide/ETTh1
"""

import sys
import os
import copy
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from train_greats import _data_provider, _to_bth
from train_greats_saga import _scoring_backward

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model    = _cats_train.build_model
training_step  = _cats_train.training_step
_Tee           = _cats_train._Tee
_random_select = _cats_train._random_select


# ---------------------------------------------------------------------------
# The static guide
# ---------------------------------------------------------------------------

@torch.no_grad()
def _clone_grads(model) -> dict:
    return {id(p): p.grad.detach().clone()
            for p in model.parameters() if p.grad is not None}


def compute_guide(model, val_ds, indices, args, device) -> tuple:
    """Mean gradient of the validation loss over `indices`, at the current θ.

    Plain backprop — the guide is an aggregate, so no per-sample machinery is
    needed. Each chunk contributes `Σ_i ℓ_i / N`, so the accumulated `p.grad` is
    exactly `∇_θ (1/N) Σ_i ℓ_i` regardless of how the chunking falls.

    Returns (guide dict keyed by id(param), its L2 norm).
    """
    was_train = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    N  = len(indices)
    cs = max(1, args.guide_chunk_size)
    for s in range(0, N, cs):
        chunk = indices[s:s + cs]
        bx, by, _, _ = torch.utils.data.default_collate(
            [val_ds[int(i)] for i in chunk])
        bx = bx.float().to(device)
        by = by.float().to(device)
        out = model(bx)[:, -args.pred_len:, :]
        tgt = by[:, -args.pred_len:, :]
        (((out - tgt) ** 2).mean(dim=(1, 2)).sum() / N).backward()

    guide = _clone_grads(model)
    model.zero_grad(set_to_none=True)
    if was_train:
        model.train()

    norm = float(torch.sqrt(sum((g ** 2).sum() for g in guide.values())).item())
    return guide, norm


def guide_cosine(a: dict, b: dict) -> float:
    """Cosine between two guides, over the parameters they share."""
    keys = set(a) & set(b)
    if not keys:
        return float('nan')
    dot = sum(float((a[k] * b[k]).sum()) for k in keys)
    na  = float(torch.sqrt(sum((a[k] ** 2).sum() for k in keys)))
    nb  = float(torch.sqrt(sum((b[k] ** 2).sum() for k in keys)))
    return dot / (na * nb) if na > 0 and nb > 0 else float('nan')


# ---------------------------------------------------------------------------
# Scoring against a fixed guide — no per-sample gradient, no projection
# ---------------------------------------------------------------------------

@torch.no_grad()
def _scores_against_guide(caches: dict, B_tr: int, n_vars: int,
                          guide: dict) -> torch.Tensor | None:
    """[B_tr] inner products <g_i, ĝ_val>, contracted directly from the factors.

    For a Linear layer the per-sample weight gradient is `Σ_t B[t,:]ᵀ A[t,:]`, so

        <g_i, Ĝ> = Σ_t (A[t,:] Ĝᵀ) · B[t,:]

    which never forms the `[B, d_in·d_out]` outer product. LayerNorm and biases
    contract the same way against their own stored slices of the guide.
    """
    scores: torch.Tensor | None = None

    for cache in caches.values():
        mod     = cache.module
        b_by_ci = {ci: B for ci, B in cache.B_pairs}
        g_w = guide.get(id(mod.weight)) if getattr(mod, 'weight', None) is not None else None
        g_b = guide.get(id(mod.bias))   if getattr(mod, 'bias',   None) is not None else None
        if g_w is None and g_b is None:
            continue

        for ci, A in enumerate(cache.A_list):
            if A is None:
                continue
            B = b_by_ci.get(ci)
            if B is None:
                continue
            A_n, ok_a = _to_bth(A, B_tr, n_vars)
            B_n, ok_b = _to_bth(B, B_tr, n_vars)
            if not (ok_a and ok_b):
                continue

            s_l = None
            if isinstance(mod, nn.Linear):
                if g_w is not None:
                    # g_w is [d_out, d_in]; A is [B,T,d_in]; B is [B,T,d_out]
                    AG  = A_n @ g_w.t().to(A_n.dtype)          # [B, T, d_out]
                    s_l = (AG * B_n).sum(dim=(1, 2))
            elif isinstance(mod, nn.LayerNorm):
                if g_w is not None:
                    m  = A_n.mean(-1, keepdim=True)
                    v  = A_n.var(-1, unbiased=False, keepdim=True)
                    xh = (A_n - m) / (v + mod.eps).sqrt()
                    s_l = ((B_n * xh).sum(1) * g_w.to(A_n.dtype)).sum(-1)
            else:
                continue

            if g_b is not None:
                sb = (B_n.sum(1) * g_b.to(B_n.dtype)).sum(-1)
                s_l = sb if s_l is None else (s_l + sb)

            if s_l is not None:
                scores = s_l if scores is None else (scores + s_l)

    return scores


def select_by_static_guide(model, train_batch, guide, pred_len, device,
                           selection_ratio: float):
    """Score the training batch against the frozen guide and take the top-k.

    The scoring pass sees the training batch only — no validation samples.
    """
    was_train = model.training
    model.eval()

    bx_tr, by_tr, bxm_tr, bym_tr = train_batch
    B_tr   = bx_tr.shape[0]
    n_vars = bx_tr.shape[2]

    bx = bx_tr.float().to(device)
    by = by_tr.float().to(device)

    caches, _ = _scoring_backward(model, bx, by, pred_len)
    scores = _scores_against_guide(caches, B_tr, n_vars, guide)

    k = max(1, min(int(round(selection_ratio * B_tr)), B_tr))
    if scores is None:
        sel_idx = torch.arange(k, device=device)
        info = {'scores_ok': False, 'k': k}
    else:
        sel_idx = torch.topk(scores, k=k, largest=True).indices
        info = {
            'k':             k,
            'score_mean':    float(scores.mean().item()),
            'score_std':     float(scores.std().item()) if B_tr > 1 else 0.0,
            'frac_positive': float((scores > 0).float().mean().item()),
        }

    if was_train:
        model.train()

    def _sel(t):
        return t[sel_idx.cpu()] if isinstance(t, torch.Tensor) else t

    selected = (_sel(bx_tr.cpu()), _sel(by_tr.cpu()), _sel(bxm_tr), _sel(bym_tr))
    return sel_idx, selected, info


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(
        description='CATS — GREATS with a full-validation guide computed once')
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
    # Selection
    p.add_argument('--selection_ratio',   type=float, default=0.5)
    p.add_argument('--greats_start_step', type=int,   default=0)
    p.add_argument('--greats_pause',      type=int,   default=0)
    # --- static guide ---
    p.add_argument('--guide_pool_size', type=int, default=0,
                   help='Validation windows to average. 0 (default) = the entire '
                        'validation split of --greats_data.')
    p.add_argument('--guide_warmup_step', type=int, default=None,
                   help='Step at which the guide is computed. Default: --greats_start_step.')
    p.add_argument('--guide_chunk_size', type=int, default=64,
                   help='Batch size for the guide accumulation pass (memory only — the '
                        'result is identical for any chunking).')
    p.add_argument('--guide_refresh_every', type=int, default=0,
                   help='Recompute the guide every N steps. 0 = never (fully static). '
                        'Sweep this for the cadence experiment.')
    p.add_argument('--guide_probe_every', type=int, default=0,
                   help='Every N steps, take a fresh --guide_probe_size validation batch '
                        'and log cos(static guide, fresh guide) — how fast the frozen '
                        'direction goes stale. 0 = off.')
    p.add_argument('--guide_probe_size', type=int, default=64,
                   help='Windows in the staleness probe batch.')
    p.add_argument('--guide_seed', type=int, default=0,
                   help='Seed for subsampling the pool and drawing probe batches.')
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

    # Validation split that the guide is built from.
    guide_args = copy.copy(args)
    guide_args.data = args.greats_data
    val_ds, _ = _data_provider(guide_args, 'val')

    rng = np.random.default_rng(args.guide_seed)
    if args.guide_pool_size and args.guide_pool_size < len(val_ds):
        pool = np.sort(rng.choice(len(val_ds), args.guide_pool_size, replace=False))
    else:
        pool = np.arange(len(val_ds))
    print(f'  guide pool    : {len(pool):,} of {len(val_ds):,} validation windows',
          flush=True)

    print('Building model ...', flush=True)
    model = build_model(args, train_ds.enc_in).to(device)
    print(f'  enc_in={train_ds.enc_in}  device={device}', flush=True)

    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = OneCycleLR(optimizer, max_lr=args.learning_rate,
                           steps_per_epoch=len(train_loader),
                           epochs=args.train_epochs)

    warm = (args.guide_warmup_step if args.guide_warmup_step is not None
            else args.greats_start_step)
    print(f'  guide: computed at step {warm}'
          f'  refresh={args.guide_refresh_every or "never"}'
          f'  probe={args.guide_probe_every or "off"}', flush=True)

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f'Config saved → {cfg_path}', flush=True)
    tee = _Tee(os.path.join(args.checkpoints, 'log.txt'))

    guide         = None
    guide_step    = None      # step at which the current guide was computed
    guide_norm    = None
    guide_at_calc = None      # copy kept for the staleness cosine
    probe_rng     = torch.Generator().manual_seed(args.guide_seed + 1)

    global_step  = 0
    log_every    = max(1, len(train_loader) // 100)
    loss_records = []
    steps_since_log, active_since_log = 0, 0
    pos_log, cos_log = [], []

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, train_batch in enumerate(train_loader, 1):
                # ---- build / refresh the guide -------------------------
                due = (guide is None and global_step >= warm) or (
                    guide is not None and args.guide_refresh_every > 0
                    and (global_step - guide_step) >= args.guide_refresh_every)
                if due:
                    t_guide, guide_norm = compute_guide(model, val_ds, pool, args, device)
                    guide, guide_step   = t_guide, global_step
                    guide_at_calc       = {k: v.clone() for k, v in guide.items()}
                    print(f'  [guide] computed at step {global_step}'
                          f'  over {len(pool):,} windows  ‖ĝ_val‖={guide_norm:.4e}',
                          flush=True)

                greats_active = (
                    guide is not None
                    and global_step >= args.greats_start_step
                    and (global_step - args.greats_start_step) % (args.greats_pause + 1) == 0
                )

                rec = {'global_step': global_step + 1, 'epoch': epoch, 'step': step,
                       'lr': float(scheduler.get_last_lr()[0]),
                       'greats_active': greats_active,
                       'guide_age': (global_step - guide_step) if guide_step is not None else None}

                # ---- staleness probe -----------------------------------
                if (guide is not None and args.guide_probe_every > 0
                        and global_step % args.guide_probe_every == 0):
                    k = min(args.guide_probe_size, len(val_ds))
                    idx = torch.randperm(len(val_ds), generator=probe_rng)[:k].numpy()
                    fresh, fresh_norm = compute_guide(model, val_ds, idx, args, device)
                    rec['guide_cos']        = guide_cosine(guide_at_calc, fresh)
                    rec['guide_norm_fresh'] = fresh_norm
                    rec['guide_norm_static'] = guide_norm
                    cos_log.append(rec['guide_cos'])
                    del fresh

                if greats_active:
                    _, train_batch, info = select_by_static_guide(
                        model, train_batch, guide,
                        pred_len        = args.pred_len,
                        device          = device,
                        selection_ratio = args.selection_ratio)
                    rec.update(info)
                    if 'frac_positive' in info:
                        pos_log.append(info['frac_positive'])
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
                    extra = ''
                    if pos_log:
                        extra += f'  pos={np.mean(pos_log):.1%}'
                    if cos_log:
                        extra += f'  cos(static,fresh)={np.mean(cos_log):.3f}'
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  [static {active_since_log}/{steps_since_log} on]{extra}',
                          flush=True)
                    steps_since_log, active_since_log = 0, 0
                    pos_log, cos_log = [], []

            ckpt_path = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)
            print(f'Epoch {epoch}/{args.train_epochs}  train={np.mean(epoch_losses):.4f}'
                  f'  -> {ckpt_path}', flush=True)

        print('Done.', flush=True)
    finally:
        tee.close()

    cosines = [r['guide_cos'] for r in loss_records if 'guide_cos' in r]
    if cosines:
        print(f'Guide staleness cos(static, fresh): first={cosines[0]:.4f}'
              f'  last={cosines[-1]:.4f}  min={np.min(cosines):.4f}', flush=True)

    loss_path = os.path.join(args.checkpoints, 'loss_log.json')
    with open(loss_path, 'w') as f:
        json.dump({'config': vars(args), 'steps': loss_records}, f)
    print(f'Loss log saved → {loss_path}', flush=True)

    return model


if __name__ == '__main__':
    train(build_args())
