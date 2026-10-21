#!/usr/bin/env python3
"""SAGA-guided GREATS training that records which windows it selected/abandoned.

Behaviourally identical to `train_greats_saga.py` — same SAGA control-variate
guide, same projection, same top-k, same unweighted update — plus a per-step
dump of the selection, in the same schema as `train_greats_savesamples.py` so
one loader reads both.

    --selection_json PATH    where to write (default: <checkpoints>/selection.json)

Extra field over the plain-GREATS dump: `val_idx`, the pool positions that
formed the guide at that step, so guide composition can be correlated with the
selections it produced.

Two differences from `train_greats_savesamples.py` worth remembering when the
two dumps are compared:

1. **The guide.** `ĝ_val = h̄ + mean(g_i − h_i)` over a `--saga_pool_size` pool,
   versus a fresh `--guiding_size` minibatch mean. This is the difference the
   comparison is meant to isolate.
2. **The space.** Scores here are computed on rank-`--saga_proj_rank` sketches,
   not exact ghost inner products. So a GREATS-vs-SAGA diff mixes *guide
   variance* with *projection noise*. To isolate the guide, run this script
   twice — once normally, once with `--no_saga` — which keeps the projection
   fixed and changes only the estimator.

Usage
-----
    python train_greats_saga_savesamples.py --data ETTh1 --greats_data ETTh1 \
        --dataset_path ../local_data --univariate \
        --saga_pool_size 4096 --saga_init_size 4096 --saga_batch_size 32 \
        --saga_chunk_size 64 --saga_proj_rank 8 \
        --selection_ratio 0.5 --greats_start_step 100 \
        --checkpoints ./runs/saga_dump/ETTh1

    python load_saved_samples.py ./runs/saga_dump/ETTh1/selection.json \
                                 ./runs/greats_dump/ETTh1/selection.json
"""

import sys
import os
import json
import argparse
import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import Dataset, DataLoader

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
# Selection (identical rule to train_greats_saga.py, returning the scores)
# ---------------------------------------------------------------------------

def select_and_record(
    model, train_batch, val_batch, val_idx, cache, projector, args, device
):
    """SAGA-guided scoring and top-k. Returns (sel_idx, selected_batch, scores)."""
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

    k = max(1, min(int(round(args.selection_ratio * B_tr)), B_tr))
    if G is None:
        sel_idx = torch.arange(k, device=device)
        scores  = torch.zeros(B_tr, device=device)
    else:
        G_tr = G[:B_tr]
        G_va = G[B_tr:]

        if args.no_saga:
            g_hat = G_va.mean(dim=0)                     # plain GREATS guide
        else:
            g_hat = cache.estimate(val_idx, G_va).to(G_tr.device)
            cache.update(val_idx, G_va)                  # refresh AFTER estimating

        scores  = G_tr @ g_hat
        sel_idx = torch.topk(scores, k=k, largest=True).indices

    if was_train:
        model.train()

    def _sel(t):
        return t[sel_idx.cpu()] if isinstance(t, torch.Tensor) else t

    selected = (_sel(bx_tr.cpu()), _sel(by_tr.cpu()), _sel(bxm_tr), _sel(bym_tr))
    return sel_idx, selected, scores


# ---------------------------------------------------------------------------
# Argument parsing (train_greats_saga.py's flags plus --selection_json)
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(
        description='CATS — SAGA-guided GREATS that dumps its per-step selections')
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
    # SAGA
    p.add_argument('--saga_pool_size',    type=int, default=2048)
    p.add_argument('--saga_batch_size',   type=int, default=32)
    p.add_argument('--saga_init_size',    type=int, default=0)
    p.add_argument('--saga_proj_rank',    type=int, default=16)
    p.add_argument('--saga_seed',         type=int, default=0)
    p.add_argument('--saga_resync_every', type=int, default=500)
    p.add_argument('--saga_cache_device', type=str, default='gpu', choices=['gpu', 'cpu'])
    p.add_argument('--saga_chunk_size',   type=int, default=64)
    p.add_argument('--no_saga',           action='store_true',
                   help='Plain batch-mean guide instead of the control variate. Run the '
                        'script twice with and without this to isolate the guide from '
                        'the projection.')
    # GREATS
    p.add_argument('--selection_ratio',   type=float, default=0.5)
    p.add_argument('--greats_start_step', type=int,   default=0)
    # --- dumping ---
    p.add_argument('--selection_json', type=str, default=None,
                   help='Where to write the dump. Default: <checkpoints>/selection.json')
    p.add_argument('--no_index_map', action='store_true',
                   help='Skip the index -> (source, channel, window_start) table.')
    p.add_argument('--no_scores', action='store_true',
                   help='Do not record per-sample scores (smaller file).')
    p.add_argument('--no_val_idx', action='store_true',
                   help='Do not record which pool entries formed the guide each step.')
    p.add_argument('--log_warmup', action='store_true',
                   help='Also record warm-up steps (active=false).')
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

    val_rng = torch.Generator().manual_seed(args.saga_seed + 2)

    step_records = []

    def _dump():
        payload = {
            'meta': {
                'script':            os.path.basename(__file__),
                'n_train':           n_train,
                'batch_size':        args.batch_size,
                'selection_ratio':   args.selection_ratio,
                'greats_start_step': args.greats_start_step,
                'saga_pool_size':    N,
                'saga_proj_rank':    args.saga_proj_rank,
                'no_saga':           bool(args.no_saga),
                'steps_logged':      len(step_records),
            },
            'config':    vars(args),
            'index_map': index_map,
            'steps':     step_records,
        }
        tmp = dump_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(payload, f, default=str)
        os.replace(tmp, dump_path)

    global_step  = 0
    loss_records = []

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, raw_batch in enumerate(train_loader, 1):
                *train_batch, sample_idx = raw_batch
                train_batch = tuple(train_batch)
                idx_np = sample_idx.numpy()

                greats_active = global_step >= args.greats_start_step

                if greats_active:
                    k_val   = min(args.saga_batch_size, N)
                    val_idx = torch.randperm(N, generator=val_rng)[:k_val]
                    val_batch = _collate(val_ds, pool[val_idx])

                    sel_idx, train_batch, scores = select_and_record(
                        model, train_batch, val_batch, val_idx,
                        cache, projector, args, device)

                    sel_pos = sel_idx.cpu().numpy()
                    mask    = np.zeros(len(idx_np), dtype=bool)
                    mask[sel_pos] = True
                    aban_pos = np.nonzero(~mask)[0]
                    sc = scores.detach().cpu().numpy()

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
                    if not args.no_val_idx:
                        rec['val_idx'] = val_idx.tolist()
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
                                     'greats_active': greats_active,
                                     'cache_count': cache.count})

                if step % log_every == 0 or step == len(train_loader):
                    status = 'on' if greats_active else 'warmup'
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  [GREATS {status}  cache {cache.count}/{N}]'
                          f'  recorded={len(step_records)}', flush=True)

            ckpt_path = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)
            _dump()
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
