#!/usr/bin/env python3
"""GREATS with gradient **ascent** on the negatively-aligned samples.

Selection is the same as before — keep `{ i : score_i < 0 }` — but the update
direction is flipped: instead of descending on those windows we ascend, i.e.
we train on their opposite.

Why ascent on negatives should *help*
-------------------------------------
GREATS' score is the predicted change in validation loss from a window's
contribution to the update. Descending on the selected set moves

    Δθ = −η · mean_{i∈S} g_i        ⇒   ΔL_val ≈ −η · mean_{i∈S} score_i

so descent on **positively**-scored windows lowers validation loss. Ascending
flips the sign of Δθ, so ascent on **negatively**-scored windows *also* lowers
it, by the same first-order argument:

    Δθ = +η · mean_{i∈S} g_i,   score_i < 0   ⇒   ΔL_val ≈ +η · mean(score_i) < 0

Both arms are therefore predicted to improve the target. Descent-on-positive is
what everyone runs; **ascent-on-negative is untested anywhere in the 19 papers**,
and it is only available to a method whose estimator is trusted at the level of
the *sign*, not merely the ranking. That makes it the sharpest test of the guide
we have: top-k needs the ordering to be roughly right, ascent needs the sign to
be right.

Note this is unlearning only in a weak sense. These windows were seen during
warm-up (random selection), so ascent partially undoes that; but the
justification above does not depend on prior exposure — it is a statement about
the direction of the next step, not about forgetting.

Why a naive sign flip does not work
-----------------------------------
Maximizing MSE is unbounded: the model can inflate its predictions arbitrarily
and the loss grows without limit, so `(-loss).backward()` diverges quickly. This
is the well-known failure mode of gradient-ascent unlearning, and it is worse for
regression than for cross-entropy because there is no saturating ceiling at all.
Three guards, all on by default:

1. **Bounded surrogate.** The ascent objective is `−mean_i min(ℓ_i, τ)`, i.e. a
   window stops being pushed once its own loss exceeds `τ`. `torch.clamp` gives
   exactly this — gradient 1 below the ceiling, 0 above.
2. **Relative, frozen ceiling.** `τ = --ascend_ceiling × ref`, where `ref` is the
   mean training loss measured during warm-up and then **frozen**. A ceiling
   derived from the current loss would drift upward with the damage it is meant
   to bound.
3. **Gradient-norm clipping** on ascent steps (`--ascend_clip_grad`), plus a
   non-finite-loss guard that skips the step rather than poisoning the weights.

`--direction descend` recovers the previous behaviour (plain descent on the
negative set) so the two can be compared through one code path.

Reading the logs
----------------
`loss=` in the progress line is always the **unsigned** mean MSE of the trained
windows, so it stays comparable to every other script; the optimizer minimized
its negation. Per step the log also carries `ascend_clamped_frac` (how much of
the set has hit the ceiling — if this goes to 1.0 the ascent has saturated and
nothing is happening), `grad_norm` before clipping, and the skip count.

Budget caveat, unchanged
------------------------
Early in training ~85–90% of windows score positive, so the negative set is 3–5
windows and you are measuring a tiny batch as much as a direction. Either pin the
budget (`--min_keep 16 --max_keep 16`, giving bottom-k) or start from a
checkpoint where the positive fraction has stabilised near 0.5, at which point
the two sets are naturally the same size.

Usage
-----
    python train_greats_negative.py --data ETTh1 --greats_data ETTh1 \
        --dataset_path ../local_data --univariate \
        --guiding_size 32 --guiding_random --greats_start_step 100 \
        --checkpoints ./runs/ascend/ETTh1

    # the descent control, same selection
    ... --direction descend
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

from train_greats import (
    _data_provider,
    _register_scoring_hooks,
    _compute_scores,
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
# Negative-alignment selection
# ---------------------------------------------------------------------------

@torch.no_grad()
def _select_negative(
    scores:    torch.Tensor,
    threshold: float = 0.0,
    min_keep:  int   = 1,
    max_keep:  int   = 0,
) -> torch.Tensor:
    """Indices of every sample below `threshold`, most negative first."""
    order = torch.argsort(scores, descending=False)
    k = int((scores < threshold).sum().item())
    if min_keep > 0:
        k = max(k, min(min_keep, scores.numel()))
    if max_keep > 0:
        k = min(k, max_keep)
    return order[:k]


def select_by_ghost_negative(
    model:       nn.Module,
    train_batch: tuple,
    guide_batch: tuple,
    pred_len:    int,
    device:      torch.device,
    threshold:   float = 0.0,
    min_keep:    int   = 1,
    max_keep:    int   = 0,
):
    """GREATS scoring, then keep everything with a negative alignment score.

    Returns (sel_idx, selected_batch, info); selected_batch is None when the
    selection is empty, which is possible only under --min_keep 0.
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
    info: dict = {}

    if S is None:
        sel_idx = torch.arange(B_tr, device=device)
        info['scores_ok'] = False
    else:
        scores = S.mean(dim=1)
        n_neg  = int((scores < threshold).sum().item())
        info.update({
            'n_neg':         n_neg,
            'frac_negative': n_neg / B_tr,
            'score_mean':    float(scores.mean().item()),
            'score_std':     float(scores.std().item()) if B_tr > 1 else 0.0,
            'score_max':     float(scores.max().item()),
            'score_min':     float(scores.min().item()),
        })
        sel_idx = _select_negative(scores, threshold, min_keep, max_keep)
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

    selected_batch = (_sel(bx_tr.cpu()), _sel(by_tr.cpu()), _sel(bxm_tr), _sel(bym_tr))
    return sel_idx, selected_batch, info


# ---------------------------------------------------------------------------
# Bounded ascent objective
# ---------------------------------------------------------------------------

def ascent_loss(model, batch, device, args, ceiling: float | None):
    """Objective whose descent is *ascent* on the per-sample MSE.

        L = − mean_i  min( ℓ_i , τ )

    `torch.clamp(max=τ)` passes gradient 1 below the ceiling and 0 above, so a
    window that has already been pushed to `τ` contributes nothing further and
    the objective cannot run away. Returns (objective, mean_mse, clamped_frac);
    `mean_mse` is the unsigned quantity reported in the logs.
    """
    bx, by = batch[0].float().to(device), batch[1].float().to(device)
    out = model(bx)[:, -args.pred_len:, :]
    tgt = by[:, -args.pred_len:, :]
    per_sample = ((out - tgt) ** 2).mean(dim=(1, 2))

    if ceiling is not None and ceiling > 0:
        bounded = per_sample.clamp(max=ceiling)
        clamped = float((per_sample >= ceiling).float().mean().item())
    else:
        bounded = per_sample
        clamped = 0.0

    return -args.ascend_weight * bounded.mean(), float(per_sample.mean().item()), clamped


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(
        description='CATS — GREATS with gradient ascent on negatively-aligned samples')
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
    # GREATS
    p.add_argument('--guiding_size',      type=int,   default=8)
    p.add_argument('--greats_start_step', type=int,   default=0)
    p.add_argument('--greats_pause',      type=int,   default=0)
    p.add_argument('--guiding_fixed',     action='store_true')
    p.add_argument('--guiding_from_end',  action='store_true')
    p.add_argument('--guiding_random',    action='store_true')
    # --- negative-alignment rule ---
    p.add_argument('--score_threshold', type=float, default=0.0,
                   help='Cutoff on the alignment score (default 0.0).')
    p.add_argument('--min_keep', type=int, default=1,
                   help='Minimum windows to keep when too few are negative; the most '
                        'negative are taken. 0 = skip the step entirely.')
    p.add_argument('--max_keep', type=int, default=0,
                   help='Cap on windows kept per step (0 = uncapped). Set --min_keep and '
                        '--max_keep equal for a budget-matched (bottom-k) run.')
    # --- ascent ---
    p.add_argument('--direction', type=str, default='ascend', choices=['ascend', 'descend'],
                   help='ascend (default) trains on the opposite of the selected windows; '
                        'descend recovers plain training on them, as the control arm.')
    p.add_argument('--ascend_ceiling', type=float, default=3.0,
                   help='Ceiling on a window\'s loss during ascent, as a multiple of the '
                        'warm-up reference loss. Once a window passes it, it stops being '
                        'pushed. 0 disables the bound — expect divergence.')
    p.add_argument('--ascend_weight', type=float, default=1.0,
                   help='Scale on the ascent objective; acts as a separate learning rate '
                        'for ascent steps. Lower it if the run is unstable.')
    p.add_argument('--ascend_clip_grad', type=float, default=1.0,
                   help='Max gradient norm on ascent steps (0 = no clipping). Descent '
                        'steps are never clipped, so the control arm is unaffected.')
    p.add_argument('--ascend_ref_beta', type=float, default=0.99,
                   help='EMA decay for the warm-up reference loss that sets the ceiling.')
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

    guiding_pool = _GuidingPool(args)
    print(f'  rule: keep score < {args.score_threshold}  direction={args.direction.upper()}'
          f'  min_keep={args.min_keep}  max_keep={args.max_keep or "none"}', flush=True)
    if args.direction == 'ascend':
        print(f'  ascent guards: ceiling={args.ascend_ceiling}x ref  '
              f'weight={args.ascend_weight}  clip_grad={args.ascend_clip_grad or "off"}',
              flush=True)

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f'Config saved → {cfg_path}', flush=True)
    tee = _Tee(os.path.join(args.checkpoints, 'log.txt'))

    global_step   = 0
    log_every     = max(1, len(train_loader) // 100)
    loss_records  = []
    skipped_steps = 0
    diverged_steps = 0
    ref_ema       = None      # running descent-phase loss
    ascend_ref    = None      # frozen at the first ascent step
    steps_since_log, active_since_log = 0, 0
    frac_log, neg_log, epoch_fracs = [], [], []

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []
            epoch_fracs  = []

            for step, train_batch in enumerate(train_loader, 1):
                greats_active = (
                    global_step >= args.greats_start_step
                    and (global_step - args.greats_start_step) % (args.greats_pause + 1) == 0
                )

                rec = {'global_step': global_step + 1, 'epoch': epoch, 'step': step,
                       'lr': float(scheduler.get_last_lr()[0]),
                       'greats_active': greats_active}

                if greats_active:
                    guide_batch = guiding_pool.sample()
                    _, sel_batch, info = select_by_ghost_negative(
                        model, train_batch, guide_batch,
                        pred_len  = args.pred_len,
                        device    = device,
                        threshold = args.score_threshold,
                        min_keep  = args.min_keep,
                        max_keep  = args.max_keep,
                    )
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
                        steps_since_log += 1
                        continue
                    train_batch = sel_batch
                else:
                    ratio = getattr(args, 'select_ratio', None)
                    if ratio is not None and ratio < 1.0:
                        train_batch = _random_select(train_batch, ratio)

                ascending = greats_active and args.direction == 'ascend'
                optimizer.zero_grad()

                if ascending:
                    if ascend_ref is None:
                        # Freeze the ceiling reference at the moment ascent starts.
                        ascend_ref = ref_ema
                    ceiling = (args.ascend_ceiling * ascend_ref
                               if (ascend_ref and args.ascend_ceiling > 0) else None)
                    obj, mse, clamped = ascent_loss(model, train_batch, device, args, ceiling)
                    if ceiling is None and args.ascend_ceiling > 0:
                        # No warm-up happened; seed the reference from this batch.
                        ascend_ref = mse
                    if not torch.isfinite(obj):
                        diverged_steps += 1
                        rec['loss'], rec['diverged'] = None, True
                        loss_records.append(rec)
                        global_step += 1
                        steps_since_log += 1
                        continue
                    obj.backward()
                    gnorm = float(torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        args.ascend_clip_grad if args.ascend_clip_grad > 0 else float('inf')))
                    rec.update({'ascend_clamped_frac': clamped, 'grad_norm': gnorm,
                                'ascend_ceiling_abs': ceiling})
                    loss_val = mse
                else:
                    loss = training_step(model, train_batch, device, args)
                    loss.backward()
                    loss_val = loss.item()
                    ref_ema = (loss_val if ref_ema is None
                               else args.ascend_ref_beta * ref_ema
                                    + (1 - args.ascend_ref_beta) * loss_val)

                optimizer.step()
                scheduler.step()

                epoch_losses.append(loss_val)
                global_step += 1
                rec['loss'] = loss_val
                rec['direction'] = 'ascend' if ascending else 'descend'
                loss_records.append(rec)

                steps_since_log  += 1
                active_since_log += int(greats_active)
                if step % log_every == 0 or step == len(train_loader):
                    extra = (f'  kept={np.mean(frac_log):.1%}  neg={np.mean(neg_log):.1%}'
                             if frac_log else '')
                    tag = 'ASC' if args.direction == 'ascend' else 'DES'
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  [{tag} {active_since_log}/{steps_since_log} on]{extra}',
                          flush=True)
                    steps_since_log, active_since_log = 0, 0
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
    clamp = [r['ascend_clamped_frac'] for r in loss_records if 'ascend_clamped_frac' in r]
    if fracs:
        print(f'Realized selection fraction: mean={np.mean(fracs):.3f}'
              f'  min={np.min(fracs):.3f}  max={np.max(fracs):.3f}', flush=True)
        print(f'Negative fraction: mean={np.mean(negs):.3f}  std={np.std(negs):.3f}',
              flush=True)
    if clamp:
        print(f'Ascent: ceiling ref={ascend_ref:.4f}'
              f'  clamped fraction mean={np.mean(clamp):.3f}'
              f'  (→1.0 means ascent has saturated)', flush=True)
    if skipped_steps:
        print(f'Skipped steps (nothing negative): {skipped_steps}', flush=True)
    if diverged_steps:
        print(f'Skipped steps (non-finite ascent loss): {diverged_steps}', flush=True)

    loss_path = os.path.join(args.checkpoints, 'loss_log.json')
    with open(loss_path, 'w') as f:
        json.dump({'config': vars(args), 'steps': loss_records,
                   'skipped_steps': skipped_steps,
                   'diverged_steps': diverged_steps,
                   'ascend_ref': ascend_ref}, f)
    print(f'Loss log saved → {loss_path}', flush=True)

    return model


if __name__ == '__main__':
    train(build_args())
