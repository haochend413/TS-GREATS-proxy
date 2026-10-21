#!/usr/bin/env python3
"""GREATS training that records which windows it selected and abandoned.

Behaviourally identical to `train_greats.py` — same scoring, same top-k, same
update — with one addition: every step's selection is written to a JSON file so
the decisions can be analysed afterwards.

    --selection_json PATH    where to write (default: <checkpoints>/selection.json)

Schema (shared with `train_greats_saga_savesamples.py`, read by
`load_saved_samples.py`):

    meta       script, n_train, batch_size, selection_ratio, steps_logged
    config     the full argparse namespace, so the dataset can be rebuilt exactly
    index_map  one row per training index: [source, channel, window_start],
               so temporal / per-series analysis needs no dataset rebuild
    steps      per step: global_step, epoch, step, active,
               selected[], abandoned[], scores_selected[], scores_abandoned[]

Indices are positions in the training dataset **as constructed by this run's
flags** (after `--downsample`, `--random`, `--channels`, `--univariate`). Those
flags are seeded, so `load_saved_samples.SavedSelection.dataset()` rebuilds the
identical object and `ds[i]` returns the window that index refers to.

Warm-up steps (before `--greats_start_step`, or paused ones) are logged with
`active: false`; there the selection is random or the full batch, so exclude
them from any analysis of the scoring rule — `SavedSelection.active_steps()`
does that for you.

The dump is rewritten at the end of every epoch as well as at the end of the
run, so a crash costs at most one epoch of records.

Usage
-----
    python train_greats_savesamples.py --data ETTh1 --greats_data ETTh1 \
        --dataset_path ../local_data --univariate \
        --guiding_size 32 --guiding_random --selection_ratio 0.5 \
        --greats_start_step 100 --checkpoints ./runs/greats_dump/ETTh1

    python load_saved_samples.py ./runs/greats_dump/ETTh1/selection.json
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
from torch.utils.data import Dataset, DataLoader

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
from load_saved_samples import build_index_map

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model    = _cats_train.build_model
training_step  = _cats_train.training_step
_Tee           = _cats_train._Tee
_random_select = _cats_train._random_select


def _r(x) -> float:
    """6 significant digits — keeps the JSON readable without losing anything."""
    return float(f'{float(x):.6g}')


class _IndexedDataset(Dataset):
    """Pass-through wrapper that appends the dataset index to each sample."""

    def __init__(self, base: Dataset):
        self.base   = base
        self.enc_in = getattr(base, 'enc_in', 1)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx: int):
        return (*self.base[idx], idx)


# ---------------------------------------------------------------------------
# Selection (identical rule to train_greats.py, but it returns the scores too)
# ---------------------------------------------------------------------------

def select_and_record(
    model:            nn.Module,
    train_batch:      tuple,
    guide_batch:      tuple,
    pred_len:         int,
    device:           torch.device,
    selection_ratio:  float,
    diversity_weight: float = 0.0,
    lr:               float = 1e-4,
):
    """One-pass GREATS scoring and top-k, returning (sel_idx, batch, scores)."""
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

    if S is None:
        sel_idx = torch.arange(B_tr, device=device)
        scores  = torch.zeros(B_tr, device=device)
    else:
        scores = S.mean(dim=1)
        if diversity_weight > 0.0:
            S_tr_tr = _compute_s_tr_tr(caches, B_tr, B_gu, n_vars)
            if S_tr_tr is not None:
                sel_idx = _greedy_diverse_topk(scores, S_tr_tr, k, lr, diversity_weight)
            else:
                sel_idx = torch.topk(scores, k=k, largest=True).indices
        else:
            sel_idx = torch.topk(scores, k=k, largest=True).indices

    if was_train:
        model.train()

    def _sel(t):
        return t[sel_idx.cpu()] if isinstance(t, torch.Tensor) else t

    selected_batch = (_sel(bx_tr.cpu()), _sel(by_tr.cpu()), _sel(bxm_tr), _sel(bym_tr))
    return sel_idx, selected_batch, scores


# ---------------------------------------------------------------------------
# Argument parsing (train_greats.py's flags plus --selection_json)
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(
        description='CATS — GREATS training that dumps its per-step selections')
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
    # --- dumping ---
    p.add_argument('--selection_json', type=str, default=None,
                   help='Where to write the selection dump. '
                        'Default: <checkpoints>/selection.json')
    p.add_argument('--no_index_map', action='store_true',
                   help='Skip the index -> (source, channel, window_start) table. '
                        'Saves space; analysis then has to rebuild the dataset.')
    p.add_argument('--no_scores', action='store_true',
                   help='Do not record per-sample scores (smaller file).')
    p.add_argument('--log_warmup', action='store_true',
                   help='Also record warm-up / paused steps (active=false). Off by '
                        'default since their selection is random, not scored.')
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

    indexed_ds   = _IndexedDataset(train_ds)
    train_loader = DataLoader(
        indexed_ds,
        batch_size  = args.batch_size,
        shuffle     = True,
        num_workers = args.num_workers,
        drop_last   = True,
    )
    n_train = len(train_ds)
    print(f'  train samples : {n_train:,}  ({len(train_loader)} batches)', flush=True)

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

    dump_path = args.selection_json or os.path.join(args.checkpoints, 'selection.json')
    os.makedirs(os.path.dirname(os.path.abspath(dump_path)) or '.', exist_ok=True)

    index_map = None
    if not args.no_index_map:
        print('Building index map (source / channel / window start) ...', flush=True)
        index_map = build_index_map(train_ds)

    tee = _Tee(os.path.join(args.checkpoints, 'log.txt'))

    step_records = []

    def _dump():
        payload = {
            'meta': {
                'script':          os.path.basename(__file__),
                'n_train':         n_train,
                'batch_size':      args.batch_size,
                'selection_ratio': args.selection_ratio,
                'greats_start_step': args.greats_start_step,
                'steps_logged':    len(step_records),
            },
            'config':    vars(args),
            'index_map': index_map,
            'steps':     step_records,
        }
        tmp = dump_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(payload, f, default=str)
        os.replace(tmp, dump_path)          # atomic, so a crash never truncates

    global_step  = 0
    log_every    = max(1, len(train_loader) // 100)
    loss_records = []
    steps_since_log, active_since_log = 0, 0

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, raw_batch in enumerate(train_loader, 1):
                *train_batch, sample_idx = raw_batch
                train_batch = tuple(train_batch)
                idx_np = sample_idx.numpy()

                greats_active = (
                    global_step >= args.greats_start_step
                    and (global_step - args.greats_start_step) % (args.greats_pause + 1) == 0
                )

                if greats_active:
                    guide_batch = guiding_pool.sample()
                    sel_idx, train_batch, scores = select_and_record(
                        model, train_batch, guide_batch,
                        pred_len         = args.pred_len,
                        device           = device,
                        selection_ratio  = args.selection_ratio,
                        diversity_weight = args.diversity_weight,
                        lr               = args.learning_rate,
                    )
                    sel_pos  = sel_idx.cpu().numpy()
                    mask     = np.zeros(len(idx_np), dtype=bool)
                    mask[sel_pos] = True
                    aban_pos = np.nonzero(~mask)[0]
                    sc       = scores.detach().cpu().numpy()

                    rec = {
                        'global_step': global_step + 1,
                        'epoch':       epoch,
                        'step':        step,
                        'active':      True,
                        'selected':    idx_np[sel_pos].tolist(),
                        'abandoned':   idx_np[aban_pos].tolist(),
                    }
                    if not args.no_scores:
                        rec['scores_selected']  = [_r(v) for v in sc[sel_pos]]
                        rec['scores_abandoned'] = [_r(v) for v in sc[aban_pos]]
                    step_records.append(rec)
                else:
                    ratio = getattr(args, 'select_ratio', None)
                    if ratio is not None and ratio < 1.0:
                        train_batch = _random_select(train_batch, ratio)
                    if args.log_warmup:
                        step_records.append({
                            'global_step': global_step + 1, 'epoch': epoch,
                            'step': step, 'active': False,
                            'selected': idx_np.tolist(), 'abandoned': [],
                        })

                optimizer.zero_grad()
                loss = training_step(model, train_batch, device, args)
                loss.backward()
                optimizer.step()
                scheduler.step()

                loss_val = loss.item()
                epoch_losses.append(loss_val)
                global_step += 1
                loss_records.append({'global_step': global_step, 'epoch': epoch,
                                     'step': step, 'loss': loss_val,
                                     'lr': float(scheduler.get_last_lr()[0]),
                                     'greats_active': greats_active})

                steps_since_log  += 1
                active_since_log += int(greats_active)
                if step % log_every == 0 or step == len(train_loader):
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  [GREATS {active_since_log}/{steps_since_log} on]'
                          f'  recorded={len(step_records)}', flush=True)
                    steps_since_log, active_since_log = 0, 0

            ckpt_path = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)
            _dump()                                    # crash costs at most one epoch
            print(f'Epoch {epoch}/{args.train_epochs}  train={np.mean(epoch_losses):.4f}'
                  f'  -> {ckpt_path}  (selection dump updated)', flush=True)

        print('Done.', flush=True)
    finally:
        _dump()
        tee.close()

    loss_path = os.path.join(args.checkpoints, 'loss_log.json')
    with open(loss_path, 'w') as f:
        json.dump({'config': vars(args), 'steps': loss_records}, f)
    print(f'Loss log saved → {loss_path}', flush=True)
    print(f'Selection dump saved → {dump_path}  ({len(step_records):,} steps)', flush=True)

    return model


if __name__ == '__main__':
    train(build_args())
