#!/usr/bin/env python3
"""Loss-magnitude data selection — the cheapest dynamic baseline.

Based on `train.py`, with `_random_select` replaced by selection on the
**per-sample forward loss**: run one no-grad forward over the candidate batch,
score each window by its own loss, keep the top-k.

    score_i = ‖ŷ_i − y_i‖² / (pred_len · C)        (per-sample MSE — the "loss norm")
    S       = top-k by score

No guiding set, no gradients, no backward pass for scoring. One extra forward
per step, which is roughly a third of a training step, versus GREATS' full
forward+backward over `train ∪ guide`.

Why this baseline matters
-------------------------
It is the control that the whole gradient-selection apparatus has to beat.
Loss magnitude is the crudest possible notion of "this sample has something to
teach", and if it matches `⟨g_i, g_val⟩` or `⟨g_i, v⟩` on ETTh1, then the ghost
gradients, the projection, the SAGA caches and the curvature solve are not
earning their cost. A reviewer will ask for exactly this comparison, and it is
cheaper to run it ourselves. It also sits directly on disagreement **D5**
(are gradients worth their cost?) from a third angle: not representations vs
gradients, but *loss* vs gradients.

The known failure mode, and why `--loss_order band` exists
----------------------------------------------------------
Pure max-loss selection is classic hard-example mining, and its failure mode is
well understood: the highest-loss windows are often the ones that are
**unlearnable** — regime breaks, sensor faults, level shifts with no in-window
evidence. A window that cannot be predicted stays high-loss forever, so it is
re-selected at every epoch and consumes budget permanently. Loss-based scoring
has **no annealing**: nothing about training a sample reduces its future score,
which is exactly the property [16] DOTS argues a selection criterion must have.

[16]'s Theorem 1 makes this quantitative in their setting: gradient signal is
maximized at 50% success rate, i.e. at *middle* difficulty, not maximum. The
forecasting analogue is a **loss percentile band** rather than a top-k, which
is what `--loss_order band` implements (RESEARCH_IDEAS C2, option 2).

So this file is two things at once: the cheap baseline, and the band-scoring
arm that tests whether the band beats the extreme.

Arms (all through one code path)
--------------------------------
    --loss_order largest    hard-example mining (default; what was asked for)
    --loss_order smallest   easy-example / curriculum control
    --loss_order band       keep windows nearest the --loss_band_center quantile
    --loss_order random     reproduces train.py's --select_ratio behaviour,
                            so compute is matched and only the rule differs

Diagnostics written to loss_log.json / selection_log.json
---------------------------------------------------------
Per step: mean batch loss, mean selected loss, their ratio, and the batch loss
std — how peaked the selection actually is.

Across the run: per-window selection counts, from which the file reports
**coverage** (how many distinct windows were ever selected), the repeat-rate,
and the most-selected windows. This is the direct test of the annealing problem
above: if the same few hundred windows are selected every epoch, hard-example
mining has collapsed onto a fixed hard core and the effective training set is
much smaller than the nominal one.

Usage
-----
    python train_loss.py --data ETTh1 --dataset_path ../local_data \
        --univariate --selection_ratio 0.5 --loss_start_step 100 \
        --loss_order largest --checkpoints ./runs/loss/ETTh1

    # controls
    ... --loss_order random      # matched-compute random baseline
    ... --loss_order smallest    # is it the hard ones that matter, or just any subset?
    ... --loss_order band --loss_band_center 0.5
"""

import sys
import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import Dataset, DataLoader

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model    = _cats_train.build_model
training_step  = _cats_train.training_step
_Tee           = _cats_train._Tee
_random_select = _cats_train._random_select
_data_provider = _cats_train._data_provider


# ---------------------------------------------------------------------------
# Index plumbing — so selection counts can be attributed to windows
# ---------------------------------------------------------------------------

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
# Selection
# ---------------------------------------------------------------------------

@torch.no_grad()
def per_sample_loss(model, batch, pred_len, device, metric='mse',
                    eval_mode=True) -> torch.Tensor:
    """[B] forward loss for every window in the batch — one no-grad forward.

    Scoring runs in eval mode by default so dropout and Query-Adaptive Masking
    do not randomize the ranking; this matches the convention in
    train_greats.py's scoring pass. `--score_train_mode` keeps them active,
    which makes the score a (noisy) estimate of the loss the *training* forward
    would actually see.
    """
    was_train = model.training
    if eval_mode:
        model.eval()

    bx, by = batch[0].float().to(device), batch[1].float().to(device)
    out = model(bx)[:, -pred_len:, :]
    tgt = by[:, -pred_len:, :]

    if metric == 'mae':
        losses = (out - tgt).abs().mean(dim=(1, 2))
    else:
        losses = ((out - tgt) ** 2).mean(dim=(1, 2))

    if was_train:
        model.train()
    return losses


@torch.no_grad()
def select_by_loss(
    model,
    batch,
    pred_len:        int,
    device,
    selection_ratio: float,
    order:           str   = 'largest',
    band_center:     float = 0.5,
    metric:          str   = 'mse',
    eval_mode:       bool  = True,
):
    """Select k windows from the batch by per-sample forward loss.

    order:
      largest  — top-k by loss (hard-example mining)
      smallest — bottom-k by loss (easy-example control)
      band     — the k windows whose loss *percentile* is closest to
                 `band_center`; band_center=0.5 keeps the median-difficulty
                 windows, which is the [16]-style middle-difficulty arm
      random   — uniform, ignoring the loss; the matched-compute control

    Returns (sel_idx, selected_batch, info).
    """
    losses = per_sample_loss(model, batch, pred_len, device, metric, eval_mode)
    B = losses.numel()
    k = max(1, min(int(round(selection_ratio * B)), B))

    if order == 'largest':
        sel_idx = torch.topk(losses, k=k, largest=True).indices
    elif order == 'smallest':
        sel_idx = torch.topk(losses, k=k, largest=False).indices
    elif order == 'band':
        # percentile rank of each sample within the batch, then keep the k
        # closest to band_center
        rank = torch.empty(B, device=losses.device, dtype=torch.float32)
        rank[torch.argsort(losses)] = torch.arange(B, device=losses.device,
                                                   dtype=torch.float32)
        pct = rank / max(1, B - 1)
        sel_idx = torch.topk((pct - band_center).abs(), k=k, largest=False).indices
    elif order == 'random':
        sel_idx = torch.randperm(B, device=losses.device)[:k]
    else:
        raise ValueError(f'unknown --loss_order {order!r}')

    sel_cpu = sel_idx.cpu()
    selected_batch = tuple(
        t[sel_cpu] if isinstance(t, torch.Tensor) else t for t in batch
    )

    info = {
        'k':              k,
        'loss_batch_mean': float(losses.mean().item()),
        'loss_batch_std':  float(losses.std().item()) if B > 1 else 0.0,
        'loss_sel_mean':   float(losses[sel_idx].mean().item()),
    }
    info['loss_ratio'] = (info['loss_sel_mean'] / info['loss_batch_mean']
                          if info['loss_batch_mean'] > 0 else float('nan'))
    return sel_idx, selected_batch, info


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(
        description='CATS — training with loss-magnitude data selection')
    # Data (identical to train.py)
    p.add_argument('--data',        type=str, nargs='+', default=['ETTh1'])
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
    # --- loss-based selection ---
    p.add_argument('--selection_ratio', type=float, default=0.5,
                   help='Fraction of each batch to keep (0, 1]. Default 0.5.')
    p.add_argument('--loss_order', type=str, default='largest',
                   choices=['largest', 'smallest', 'band', 'random'],
                   help='largest = keep the highest-loss windows (hard-example mining); '
                        'smallest = lowest-loss control; band = keep windows nearest the '
                        '--loss_band_center loss percentile ([16]-style middle difficulty); '
                        'random = matched-compute uniform control.')
    p.add_argument('--loss_band_center', type=float, default=0.5,
                   help='Target loss percentile for --loss_order band (0=easiest, 1=hardest).')
    p.add_argument('--loss_metric', type=str, default='mse', choices=['mse', 'mae'],
                   help='Per-sample loss used for scoring. The training objective is '
                        'always MSE regardless of this flag.')
    p.add_argument('--loss_start_step', type=int, default=0,
                   help='Warm-up steps before loss selection activates. Before this, '
                        'selection is random at the same ratio, so compute is matched and '
                        'an untrained model does not rank windows by noise.')
    p.add_argument('--loss_pause', type=int, default=0,
                   help='Steps to skip between loss-selection applications '
                        '(0 = every step). Paused steps fall back to random selection.')
    p.add_argument('--score_train_mode', action='store_true',
                   help='Score with dropout / QAM active instead of in eval mode. '
                        'Default (eval) makes the ranking deterministic and matches '
                        "train_greats.py's scoring convention.")
    # Training
    p.add_argument('--train_epochs',  type=int,   default=10)
    p.add_argument('--learning_rate', type=float, default=1e-4)
    p.add_argument('--patience',      type=int,   default=3)
    p.add_argument('--checkpoints',   type=str,   default=os.path.join(MODEL_DIR, 'checkpoints'))
    # Model (identical to train.py)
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

    # Re-wrap so every batch carries its dataset indices (for coverage stats).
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

    print(f'  selection: order={args.loss_order}  ratio={args.selection_ratio}'
          f'  metric={args.loss_metric}  start_step={args.loss_start_step}'
          + (f'  band_center={args.loss_band_center}'
             if args.loss_order == 'band' else ''), flush=True)

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f'Config saved → {cfg_path}', flush=True)
    tee = _Tee(os.path.join(args.checkpoints, 'log.txt'))

    global_step   = 0
    log_every     = max(1, len(train_loader) // 100)
    loss_records  = []
    sel_counts    = np.zeros(n_train, dtype=np.int64)   # per-window selection count
    steps_since_log, active_since_log = 0, 0
    ratio_log = []

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, raw_batch in enumerate(train_loader, 1):
                *batch, sample_idx = raw_batch
                batch = tuple(batch)

                select_active = (
                    global_step >= args.loss_start_step
                    and (global_step - args.loss_start_step) % (args.loss_pause + 1) == 0
                )

                rec = {'global_step': global_step + 1, 'epoch': epoch, 'step': step,
                       'lr': float(scheduler.get_last_lr()[0]),
                       'select_active': select_active}

                order = args.loss_order if select_active else 'random'
                sel_idx, batch, info = select_by_loss(
                    model, batch,
                    pred_len        = args.pred_len,
                    device          = device,
                    selection_ratio = args.selection_ratio,
                    order           = order,
                    band_center     = args.loss_band_center,
                    metric          = args.loss_metric,
                    eval_mode       = not args.score_train_mode,
                )
                rec.update(info)
                sel_counts[sample_idx[sel_idx.cpu()].numpy()] += 1
                if select_active:
                    ratio_log.append(info['loss_ratio'])

                optimizer.zero_grad()
                loss = training_step(model, batch, device, args)
                loss.backward()
                optimizer.step()
                scheduler.step()

                loss_val = loss.item()
                epoch_losses.append(loss_val)
                global_step += 1
                rec['loss'] = loss_val
                loss_records.append(rec)

                steps_since_log  += 1
                active_since_log += int(select_active)
                if step % log_every == 0 or step == len(train_loader):
                    extra = (f'  sel/batch loss={np.mean(ratio_log):.2f}x'
                             if ratio_log else '')
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  [select {active_since_log}/{steps_since_log} on]{extra}',
                          flush=True)
                    steps_since_log, active_since_log = 0, 0
                    ratio_log = []

            seen = int((sel_counts > 0).sum())
            ckpt_path = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)
            print(f'Epoch {epoch}/{args.train_epochs}  train={np.mean(epoch_losses):.4f}'
                  f'  coverage={seen:,}/{n_train:,} ({seen/n_train:.1%})'
                  f'  -> {ckpt_path}', flush=True)

        print('Done.', flush=True)
    finally:
        tee.close()

    loss_path = os.path.join(args.checkpoints, 'loss_log.json')
    with open(loss_path, 'w') as f:
        json.dump({'config': vars(args), 'steps': loss_records}, f)
    print(f'Loss log saved → {loss_path}', flush=True)

    # --- selection coverage: has hard-example mining collapsed onto a core? ---
    total = int(sel_counts.sum())
    seen  = int((sel_counts > 0).sum())
    order_idx = np.argsort(-sel_counts)
    top = [{'window': int(i), 'count': int(sel_counts[i])} for i in order_idx[:20]]
    # share of all selections taken by the most-selected 10% of windows
    n_top10 = max(1, n_train // 10)
    top10_share = float(sel_counts[order_idx[:n_top10]].sum() / max(1, total))

    sel_path = os.path.join(args.checkpoints, 'selection_log.json')
    with open(sel_path, 'w') as f:
        json.dump({
            'n_train':          n_train,
            'total_selections': total,
            'distinct_windows': seen,
            'coverage':         seen / n_train,
            'mean_count':       float(sel_counts.mean()),
            'max_count':        int(sel_counts.max()),
            'top10pct_share':   top10_share,
            'most_selected':    top,
            'counts':           sel_counts.tolist(),
        }, f)
    print(f'Selection log saved → {sel_path}', flush=True)
    print(f'  coverage {seen:,}/{n_train:,} ({seen/n_train:.1%})'
          f'  max_count={int(sel_counts.max())}'
          f'  top-10% of windows took {top10_share:.1%} of all selections', flush=True)

    return model


if __name__ == '__main__':
    train(build_args())
