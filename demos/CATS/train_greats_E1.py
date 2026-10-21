#!/usr/bin/env python3
"""E1 — Targeting vs fidelity vs blend, on one setup.

RESEARCH_IDEAS.md §E1 (rank 3, "novel — the experiment nobody has run", OP5).

The gap
-------
The literature splits into two problems that share every estimator but never
share a benchmark:

    Problem 1 (targeting)  v = -H⁻¹ g_val    — pick data that helps a target set
    Problem 2 (fidelity)   v = -H⁻¹ g_train  — pick data that represents the
                                               training distribution

Nobody runs them against each other on one setup.  This script does, with one
flag, plus the convex blend between them:

    ĝ = α · g_val + (1 − α) · g_train
    score_i = <g_i, ĝ> = α · <g_i, g_val> + (1 − α) · <g_i, g_train>

Because the ghost inner product is linear in the guide, the blend costs
nothing beyond appending a second guide block to the scoring batch: one
forward + backward over concat(train, val_guide, train_guide) yields both
score blocks, and they are combined afterwards.

    --blend_alpha 1.0   pure targeting  (== plain train_greats.py)
    --blend_alpha 0.0   pure fidelity
    --blend_alpha 0.5   even blend
    sweep α ∈ {0, 0.25, 0.5, 0.75, 1}  → the §E1 result

The forecasting story for an interior optimum: fidelity protects against
overfitting the validation regime, targeting adapts to the test regime — and
val sits between train and test on the time axis, so neither endpoint is
obviously right.  If the optimum is interior, that is the quotable result
("the right target is neither the validation set nor the training set"); if it
is at α=1 that is a clean defence of targeting.  Either way it is publishable,
which is why §E1 says it should be in the paper regardless of outcome.

Free measurement
----------------
Every scoring step logs the agreement between the two guides on the *same*
batch — Spearman ρ and cosine between the val-score and train-score vectors,
plus their top-k overlap and relative norms.  This is the OP5 question in its
sharpest form: if ρ ≈ 1 the two problems are the same problem on this data and
the whole distinction is empty; if ρ ≈ 0 the α sweep is measuring a real
trade-off.  Note that ρ is computed on the score vectors regardless of α, so
even the α=1 and α=0 arms produce the full diagnostic.

A caveat worth stating in the paper: the fidelity guide is drawn from the same
training split the candidates come from, so a candidate can occasionally appear
in its own guide batch (probability ≈ B_fid·B_train/N per step, ~0.4% for the
ETTh1 defaults). That is self-influence, and it inflates a candidate's fidelity
score. Use --fidelity_data with a held-out source, or a large --fidelity_size,
if this matters for a given experiment.

Usage
-----
    # the sweep
    for a in 0 0.25 0.5 0.75 1.0; do
        python train_greats_E1.py --data ETTh1 --greats_data ETTh1 \
            --greats_start_step 100 --selection_ratio 0.5 \
            --blend_alpha $a --checkpoints ckpt/E1_alpha$a
    done

    # fidelity guide from a different corpus than the candidates
    python train_greats_E1.py --data ETTh1 --fidelity_data ETTh1 ETTh2 --blend_alpha 0.5
"""

import sys
import os
import copy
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
    _compute_s_tr_tr,
    _greedy_diverse_topk,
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
# Fidelity pool — the g_train side of the blend
# ---------------------------------------------------------------------------

class _FidelityPool:
    """Supplies guide batches drawn from the *training* distribution.

    By default it samples from the very dataset the model is training on (the
    object returned by _data_provider, i.e. after --downsample / --channels /
    --random), so <g_i, g_train> estimates alignment with the training loss the
    model is actually minimising.  Pass --fidelity_data to draw from a
    different corpus instead.

    Modes:
      random (default) — a fresh independent draw of `size` windows each call,
                         i.e. an unbiased minibatch estimate of g_train.
      sequential       — cycle through the dataset in order, like _GuidingPool's
                         default; lower variance across a run, but the guide is
                         a moving window over the data rather than an iid draw.
    """

    def __init__(self, args, train_ds=None):
        if getattr(args, 'fidelity_data', None):
            fid_args            = copy.copy(args)
            fid_args.data       = args.fidelity_data
            fid_args.batch_size = args.fidelity_size
            self._dataset, _    = _data_provider(fid_args, 'train')
            self.source         = '+'.join(args.fidelity_data)
        else:
            if train_ds is None:
                raise ValueError('_FidelityPool needs either --fidelity_data or train_ds')
            self._dataset = train_ds
            self.source   = 'train split (same as candidates)'

        self._n       = len(self._dataset)
        self._bs      = int(args.fidelity_size)
        self._random  = not getattr(args, 'fidelity_sequential', False)
        self._pos     = 0
        self.last_indices = None

    def __len__(self):
        return self._n

    def sample(self):
        k = min(self._bs, self._n)
        if k <= 0:
            return None
        if self._random:
            idx = torch.randperm(self._n)[:k].tolist()
        else:
            if self._pos >= self._n:
                self._pos = 0
            end = min(self._pos + k, self._n)
            idx = list(range(self._pos, end))
            self._pos = end
        self.last_indices = idx
        return torch.utils.data.default_collate([self._dataset[i] for i in idx])


# ---------------------------------------------------------------------------
# Agreement diagnostics
# ---------------------------------------------------------------------------

def _ranks(x: torch.Tensor) -> torch.Tensor:
    """Ordinal ranks of x (ties broken by position — fine for continuous scores)."""
    order = torch.argsort(x)
    r = torch.empty_like(order, dtype=torch.float32)
    r[order] = torch.arange(len(x), dtype=torch.float32, device=x.device)
    return r


def _pearson(u: torch.Tensor, v: torch.Tensor) -> float:
    u = u - u.mean()
    v = v - v.mean()
    den = u.norm() * v.norm()
    if den == 0:
        return float('nan')
    return float((u @ v / den).item())


def _spearman(u: torch.Tensor, v: torch.Tensor) -> float:
    return _pearson(_ranks(u), _ranks(v))


def _cos(u: torch.Tensor, v: torch.Tensor) -> float:
    den = u.norm() * v.norm()
    if den == 0:
        return float('nan')
    return float((u @ v / den).item())


# ---------------------------------------------------------------------------
# Selection entry point
# ---------------------------------------------------------------------------

def select_by_ghost_blend(
    model:            nn.Module,
    train_batch:      tuple,
    val_guide:        tuple,
    fid_guide:        tuple | None,
    pred_len:         int,
    device:           torch.device,
    selection_ratio:  float,
    alpha:            float = 1.0,
    blend_normalize:  str   = 'none',
    diversity_weight: float = 0.0,
    lr:               float = 1e-4,
):
    """One-pass GREATS scoring against two guides at once.

    The scoring batch is concat(train, val_guide, fid_guide); _compute_scores
    returns [B_tr, B_val + B_fid], whose column blocks are the targeting and
    fidelity scores.  Row means give <g_i, g_val> and <g_i, g_train>, which are
    combined as α·val + (1−α)·train.

    Returns (sel_idx, selected_batch, info).
    """
    was_train = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    bx_tr, by_tr, bxm_tr, bym_tr = train_batch
    bx_va, by_va, _, _           = val_guide

    B_tr   = bx_tr.shape[0]
    B_va   = bx_va.shape[0]
    n_vars = bx_tr.shape[2]

    bx_tr = bx_tr.float().to(device)
    by_tr = by_tr.float().to(device)
    parts_x = [bx_tr, bx_va.float().to(device)]
    parts_y = [by_tr, by_va.float().to(device)]

    B_fi = 0
    if fid_guide is not None:
        bx_fi, by_fi, _, _ = fid_guide
        B_fi = bx_fi.shape[0]
        parts_x.append(bx_fi.float().to(device))
        parts_y.append(by_fi.float().to(device))

    bx_all = torch.cat(parts_x, dim=0)
    by_all = torch.cat(parts_y, dim=0)
    B_gu   = B_va + B_fi

    handles, caches = _register_scoring_hooks(model)
    out_all = model(bx_all)[:, -pred_len:, :]
    tgt_all = by_all[:, -pred_len:, :]
    F.mse_loss(out_all, tgt_all).backward()
    for h in handles:
        h.remove()
    model.zero_grad(set_to_none=True)

    S = _compute_scores(caches, B_tr, B_gu, n_vars)
    k = max(1, min(int(round(selection_ratio * B_tr)), B_tr))
    info = {'k': k, 'alpha': alpha, 'B_val': B_va, 'B_fid': B_fi}

    if S is None:
        sel_idx = torch.arange(B_tr, device=device)
    else:
        s_val = S[:, :B_va].mean(dim=1)
        s_fid = (S[:, B_va:].mean(dim=1) if B_fi > 0
                 else torch.zeros_like(s_val))

        info['val_score_norm'] = float(s_val.norm().item())
        info['fid_score_norm'] = float(s_fid.norm().item())
        if B_fi > 0:
            info['guide_spearman'] = _spearman(s_val, s_fid)
            info['guide_cos']      = _cos(s_val, s_fid)
            tv = set(torch.topk(s_val, k=k).indices.tolist())
            tf = set(torch.topk(s_fid, k=k).indices.tolist())
            info['guide_topk_overlap'] = len(tv & tf) / float(k)

        # The literal convex blend lives in gradient space, where both guides
        # are mean gradients in the same units — hence 'none' is the default.
        # The rescaled variants exist for the case where one guide's magnitude
        # swamps the other and alpha stops behaving like a mixing weight.
        if blend_normalize == 'std':
            s_val = s_val / (s_val.std() + 1e-12)
            s_fid = s_fid / (s_fid.std() + 1e-12)
        elif blend_normalize == 'l2':
            s_val = s_val / (s_val.norm() + 1e-12)
            s_fid = s_fid / (s_fid.norm() + 1e-12)

        row_scores = alpha * s_val + (1.0 - alpha) * s_fid

        if diversity_weight > 0.0:
            S_tr_tr = _compute_s_tr_tr(caches, B_tr, B_gu, n_vars)
            if S_tr_tr is not None:
                sel_idx = _greedy_diverse_topk(row_scores, S_tr_tr, k, lr, diversity_weight)
            else:
                sel_idx = torch.topk(row_scores, k=k, largest=True).indices
        else:
            sel_idx = torch.topk(row_scores, k=k, largest=True).indices

        if B_fi > 0:
            tb = set(torch.topk(row_scores, k=k).indices.tolist())
            info['blend_vs_val_overlap'] = len(tb & tv) / float(k)
            info['blend_vs_fid_overlap'] = len(tb & tf) / float(k)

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
        description='CATS — GREATS with a targeting/fidelity guide blend (idea E1)')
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
    p.add_argument('--diversity_weight',  type=float, default=0.0)
    p.add_argument('--guiding_fixed',     action='store_true')
    p.add_argument('--guiding_from_end',  action='store_true')
    p.add_argument('--guiding_random',    action='store_true')
    # --- E1: targeting / fidelity blend ---
    p.add_argument('--blend_alpha', type=float, default=0.5,
                   help='α in ĝ = α·g_val + (1−α)·g_train. '
                        '1.0 = pure targeting (identical to plain GREATS), '
                        '0.0 = pure fidelity, interior = blend. Sweep this.')
    p.add_argument('--fidelity_size', type=int, default=8,
                   help='Windows per fidelity (g_train) guide batch. '
                        '0 disables the fidelity block entirely — only valid with '
                        '--blend_alpha 1.0, and mainly useful as a cost control.')
    p.add_argument('--fidelity_data', type=str, nargs='+', default=None,
                   help='Dataset(s) for the fidelity guide. Default: the same training '
                        'dataset the candidates are drawn from (post --downsample etc.).')
    p.add_argument('--fidelity_sequential', action='store_true',
                   help='Cycle through the fidelity dataset in order instead of drawing '
                        'a fresh iid batch each step.')
    p.add_argument('--blend_normalize', type=str, default='none',
                   choices=['none', 'std', 'l2'],
                   help="How to scale the two score vectors before mixing. 'none' "
                        '(default) is the literal convex blend in gradient space; '
                        "'std'/'l2' rescale each vector first, which makes α a pure "
                        'ranking-mixing weight when one guide dominates in magnitude.')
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

    if args.fidelity_size <= 0 and args.blend_alpha != 1.0:
        raise ValueError('--fidelity_size 0 removes g_train, so --blend_alpha must be 1.0')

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
    fidelity_pool = (_FidelityPool(args, train_ds) if args.fidelity_size > 0 else None)
    print(f'  blend: alpha={args.blend_alpha}  '
          f'val_guide={args.guiding_size}  fid_guide={args.fidelity_size}'
          f'  normalize={args.blend_normalize}', flush=True)
    if fidelity_pool is not None:
        print(f'  fidelity source: {fidelity_pool.source}  ({len(fidelity_pool):,} windows)',
              flush=True)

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
    rho_since_log = []

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, train_batch in enumerate(train_loader, 1):
                greats_active = (
                    global_step >= args.greats_start_step
                    and (global_step - args.greats_start_step) % (args.greats_pause + 1) == 0
                )

                rec = {'global_step': global_step + 1, 'epoch': epoch, 'step': step,
                       'lr': float(scheduler.get_last_lr()[0]),
                       'greats_active': greats_active}

                if greats_active:
                    val_guide = guiding_pool.sample()
                    fid_guide = fidelity_pool.sample() if fidelity_pool is not None else None
                    _, train_batch, info = select_by_ghost_blend(
                        model, train_batch, val_guide, fid_guide,
                        pred_len         = args.pred_len,
                        device           = device,
                        selection_ratio  = args.selection_ratio,
                        alpha            = args.blend_alpha,
                        blend_normalize  = args.blend_normalize,
                        diversity_weight = args.diversity_weight,
                        lr               = args.learning_rate,   # scales the diversity
                    )
                    rec.update(info)
                    rho = info.get('guide_spearman')
                    if rho is not None and not np.isnan(rho):
                        rho_since_log.append(rho)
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
                    rho_str = (f'  rho(val,train)={np.mean(rho_since_log):+.3f}'
                               if rho_since_log else '')
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  [GREATS {active_since_log}/{steps_since_log} on]{rho_str}',
                          flush=True)
                    steps_since_log, active_since_log = 0, 0
                    rho_since_log = []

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
