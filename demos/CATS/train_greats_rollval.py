#!/usr/bin/env python3
"""GREATS whose validation set walks forward in time on its own predictions.

Two changes to train_greats.py, both about the guide.

1. The guide is the WHOLE validation split, not a sampled batch
---------------------------------------------------------------
`train_greats.py` draws a small `--guiding_size` batch each step, so the guide
direction carries sampling noise that changes step to step. Here the guide is
the mean gradient over every window of the validation span (fixed by
`--val_range`), which makes it a deterministic function of theta alone. That is
`train_greats_staticguide.py`'s machinery, reused unchanged.

2. When the validation loss plateaus, the validation set rolls forward
----------------------------------------------------------------------
The reason to want this: validation sits *behind* test in time, so a guide built
from it steers selection toward a distribution the model has already moved past.
Rather than forecasting the test span in one piece, this walks the guide toward
it in `pred_len` steps, and only when the model has stopped learning from where
it currently is:

    while training:
        if the val loss has stopped improving:
            y_new  = model(val_series[-seq_len:])        # pred_len points
            val_series = concat(val_series[pred_len:], y_new)
            rebuild the guide windows and recompute the guide

Each roll advances the guiding distribution by `pred_len` raw steps and replaces
that much real data with the model's own output.

What this costs, stated plainly
-------------------------------
After k rolls the newest `k * pred_len` steps of the guide are generated, not
observed, so the model is increasingly being steered toward its own
extrapolation. That is a feedback loop, and it is the thing to watch: the run
reports the generated fraction at every roll, and `--max_rolls` bounds it. The
loss on the *original* validation span keeps being reported alongside, because
the rolling loss stops being a clean signal the moment the first roll lands —
after that it is measured partly against the model's own predictions, which it
can drive down by becoming self-consistent rather than correct.

Usage
-----
    python train_greats_rollval.py --data ETTh1 --greats_data ETTh1 \
        --dataset_path ../local_data --univariate --channels 6 \
        --seq_len 384 --label_len 0 --pred_len 96 \
        --guide_refresh_every 20 --roll_patience 3 --roll_tol 0.002 \
        --selection_ratio 0.5 --greats_start_step 100 \
        --checkpoints ./runs/rollval/ETTh1 --gpu 0
"""

import os
import sys
import copy
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import Dataset

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

import train_greats_staticguide as SG
from data_provider.dataset import TSFMDataset

build_model = SG.build_model if hasattr(SG, 'build_model') else None
if build_model is None:
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
    _m = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_m)
    build_model = _m.build_model


# ---------------------------------------------------------------------------
# The validation series, and the windows drawn from it
# ---------------------------------------------------------------------------

def leaf_series(ds, channel):
    """The raw [T, C] array behind a provider dataset, reduced to one channel.

    The guide has to be able to *grow*, so the underlying series is needed, not
    just the window view the provider hands back.
    """
    seen = set()
    stack = [ds]
    while stack:
        d = stack.pop()
        if id(d) in seen:
            continue
        seen.add(id(d))
        if isinstance(d, TSFMDataset):
            a = d.data_x
            if a.shape[1] == 1:
                return a[:, :1].astype(np.float64)
            c = min(channel, a.shape[1] - 1)
            return a[:, c:c + 1].astype(np.float64)
        for attr in ('base', 'dataset'):
            if hasattr(d, attr):
                stack.append(getattr(d, attr))
        if hasattr(d, 'datasets'):
            stack.extend(d.datasets)
    raise SystemExit('could not find the underlying series behind the validation '
                     'dataset — --univariate with a single --channels is the '
                     'supported case here.')


class SeriesWindows(Dataset):
    """Sliding (x, y) windows over a series that can be replaced in place."""

    def __init__(self, series, seq_len, pred_len, stride=1):
        self.seq_len, self.pred_len, self.stride = seq_len, pred_len, stride
        self.enc_in = series.shape[1]
        self.set_series(series)

    def set_series(self, series):
        self.series = np.ascontiguousarray(series, dtype=np.float32)
        span = self.seq_len + self.pred_len
        n = max(0, (len(self.series) - span) // self.stride + 1)
        self.starts = np.arange(n) * self.stride
        return n

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        a = int(self.starts[i])
        x = torch.from_numpy(self.series[a:a + self.seq_len])
        y = torch.from_numpy(self.series[a + self.seq_len:
                                         a + self.seq_len + self.pred_len])
        z = torch.zeros(len(x), 4)
        return x, y, z, torch.zeros(len(y), 4)


def guide_and_loss(model, ds, indices, args, device):
    """Mean gradient AND mean loss over `indices`, in one sweep.

    The loss comes free with the backward pass the guide already needs, and it
    is what the plateau detector runs on — so no separate validation pass.
    """
    was_train = model.training
    model.eval()
    model.zero_grad(set_to_none=True)
    N = len(indices)
    cs = max(1, args.guide_chunk_size)
    tot = 0.0
    for s in range(0, N, cs):
        chunk = indices[s:s + cs]
        bx, by, _, _ = torch.utils.data.default_collate([ds[int(i)] for i in chunk])
        bx = bx.float().to(device)
        by = by.float().to(device)
        out = model(bx)[:, -args.pred_len:, :]
        tgt = by[:, -args.pred_len:, :]
        per = ((out - tgt) ** 2).mean(dim=(1, 2))
        (per.sum() / N).backward()
        tot += float(per.sum().item())
    guide = SG._clone_grads(model)
    model.zero_grad(set_to_none=True)
    if was_train:
        model.train()
    norm = float(torch.sqrt(sum((g ** 2).sum() for g in guide.values())).item())
    return guide, norm, tot / max(1, N)


@torch.no_grad()
def eval_loss(model, ds, indices, args, device):
    """Plain mean loss, for the frozen-original monitor."""
    was_train = model.training
    model.eval()
    tot, cs = 0.0, max(1, args.guide_chunk_size)
    for s in range(0, len(indices), cs):
        chunk = indices[s:s + cs]
        bx, by, _, _ = torch.utils.data.default_collate([ds[int(i)] for i in chunk])
        bx = bx.float().to(device)
        by = by.float().to(device)
        out = model(bx)[:, -args.pred_len:, :]
        tgt = by[:, -args.pred_len:, :]
        tot += float(((out - tgt) ** 2).mean(dim=(1, 2)).sum().item())
    if was_train:
        model.train()
    return tot / max(1, len(indices))


@torch.no_grad()
def roll_once(model, series, seq_len, pred_len, device):
    """Append the model's own pred_len continuation, drop the oldest pred_len.

    The length is preserved, so the guide keeps the same number of windows and
    the guide gradient stays comparable across rolls — only the span it covers
    moves forward.
    """
    was_train = model.training
    model.eval()
    x = torch.from_numpy(series[-seq_len:]).float().unsqueeze(0).to(device)
    y = model(x)[0, -pred_len:, :].cpu().numpy().astype(np.float64)
    if was_train:
        model.train()
    return np.concatenate([series[pred_len:], y], axis=0), y


# ---------------------------------------------------------------------------

def build_args():
    p = SG.build_args.__wrapped__ if hasattr(SG.build_args, '__wrapped__') else None
    # SG.build_args() parses immediately, so the flags are re-declared here on
    # top of a copy of its parser rather than trying to reuse the parsed object.
    import argparse as _a
    ap = _a.ArgumentParser(description=__doc__,
                           formatter_class=_a.RawDescriptionHelpFormatter,
                           add_help=False)
    ap.add_argument('--roll_patience', type=int, default=3,
                    help='Guide recomputations with no improvement before the '
                         'validation set rolls forward.')
    ap.add_argument('--roll_tol', type=float, default=2e-3,
                    help='Relative improvement in the rolling val loss that still '
                         'counts as progress. Below this for --roll_patience '
                         'checks in a row is "stabilised".')
    ap.add_argument('--roll_min_gap', type=int, default=0,
                    help='Minimum training steps between rolls; 0 = no floor.')
    ap.add_argument('--max_rolls', type=int, default=0,
                    help='Cap on rolls; 0 derives it from the test span, i.e. as '
                         'many as it takes for the guide to reach test.')
    ap.add_argument('--roll_window_stride', type=int, default=1,
                    help='Stride between guide windows over the val series.')
    ap.add_argument('--roll_signal', default='original',
                    choices=['original', 'rolling'],
                    help='Which loss the plateau detector watches. "original" '
                         '(default) uses the FROZEN validation span, which is the '
                         'only signal that stays honest once rolling starts. '
                         '"rolling" watches the live guide, which after a few '
                         'rolls is mostly the model scoring its own output — it '
                         'falls whether or not the model is improving, so the '
                         'detector degenerates into a fixed cadence.')
    ap.add_argument('--max_generated', type=float, default=0.5,
                    help='Stop rolling once this fraction of the guide series is '
                         'model-generated. 1.0 to disable. At 0.86 the guide is '
                         'mostly synthetic and its loss is meaningless.')
    ap.add_argument('--no_roll', action='store_true',
                    help='Full-validation guide with no rolling — the control arm.')
    known, rest = ap.parse_known_args()

    sys.argv = [sys.argv[0]] + rest
    args = SG.build_args()
    for k, v in vars(known).items():
        setattr(args, k, v)
    return args


def train(args):
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    print('Loading training data ...', flush=True)
    train_ds, train_loader = SG._data_provider(args, 'train')
    print(f'  train samples : {len(train_ds):,}  ({len(train_loader)} batches)',
          flush=True)

    guide_args = copy.copy(args)
    guide_args.data = args.greats_data
    val_ds, _ = SG._data_provider(guide_args, 'val')
    ch = (args.channels[0] if getattr(args, 'channels', None) else 0)
    series0 = leaf_series(val_ds, ch)

    ds = SeriesWindows(series0.copy(), args.seq_len, args.pred_len,
                       args.roll_window_stride)
    frozen = SeriesWindows(series0.copy(), args.seq_len, args.pred_len,
                           args.roll_window_stride)
    pool = np.arange(len(ds))
    if len(pool) == 0:
        raise SystemExit(
            f'the validation span holds {len(series0):,} steps but a guide window '
            f'needs seq_len + pred_len = {args.seq_len + args.pred_len:,}. Widen '
            f'--val_range or lower the lengths.')

    max_rolls = args.max_rolls
    if max_rolls <= 0:
        try:
            _, spans = __import__('train_coarse').split_spans(guide_args)
            n_test = spans[2][1] - spans[2][0]
            max_rolls = max(1, int(np.ceil(n_test / args.pred_len)))
        except Exception:
            max_rolls = 10

    print(f'  guide: the WHOLE validation span — {len(series0):,} steps -> '
          f'{len(pool):,} windows at stride {args.roll_window_stride}', flush=True)
    print(f'  each roll advances it by pred_len = {args.pred_len} raw steps; '
          f'max {max_rolls} rolls = {max_rolls * args.pred_len:,} steps', flush=True)
    if not args.no_roll:
        print(f'  roll when the {args.roll_signal} val loss improves '
              f'< {args.roll_tol:g} (relative) for {args.roll_patience} '
              f'consecutive guide recomputations', flush=True)
        print(f'  stop rolling past {args.max_generated:.0%} generated', flush=True)
    refresh = args.guide_refresh_every or 0
    if refresh == 0:
        print('  ! --guide_refresh_every 0 freezes the guide, so the plateau '
              'detector never fires and nothing can roll. Set it > 0.', flush=True)
    else:
        print(f'  guide recomputed every {refresh} steps: {len(pool):,} extra '
              f'fwd+bwd per recomputation, ~{len(pool) / refresh / args.batch_size:.1f}x '
              f'the cost of a training step, amortised', flush=True)

    print('Building model ...', flush=True)
    model = build_model(args, train_ds.enc_in).to(device)
    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = OneCycleLR(optimizer, max_lr=args.learning_rate,
                           steps_per_epoch=len(train_loader), epochs=args.train_epochs)
    os.makedirs(args.checkpoints, exist_ok=True)
    with open(os.path.join(args.checkpoints, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)

    warm = (args.guide_warmup_step if args.guide_warmup_step is not None
            else args.greats_start_step)
    guide, guide_step, guide_norm = None, None, None
    best, bad, n_roll, last_roll = None, 0, 0, -10 ** 9
    records, rolls, global_step = [], [], 0
    log_every = max(1, len(train_loader) // 50)

    for epoch in range(1, args.train_epochs + 1):
        model.train()
        losses = []
        for step, train_batch in enumerate(train_loader, 1):
            due = (guide is None and global_step >= warm) or (
                guide is not None and refresh > 0
                and (global_step - guide_step) >= refresh)

            if due:
                guide, guide_norm, vloss = guide_and_loss(model, ds, pool, args, device)
                guide_step = global_step
                # The frozen span is scored whenever it is the detector's signal,
                # or when rolling has begun and the live loss can no longer be
                # trusted as a report of anything.
                oloss = (eval_loss(model, frozen, pool, args, device)
                         if (args.roll_signal == 'original' or n_roll > 0) else vloss)
                rec_extra = {'guide_norm': guide_norm, 'val_loss': vloss,
                             'orig_val_loss': oloss, 'n_roll': n_roll}
                watch = oloss if args.roll_signal == 'original' else vloss

                gen_now = min(1.0, n_roll * args.pred_len / len(ds.series))
                # ---- plateau detector -----------------------------------
                if (not args.no_roll and n_roll < max_rolls
                        and gen_now < args.max_generated):
                    # `best is None` is the first check, which establishes the
                    # baseline and must not count against patience. Using inf as
                    # the sentinel made (inf - w)/inf evaluate to nan, nan > tol
                    # is False, so every check incremented `bad` and the roll
                    # fired after exactly roll_patience refreshes no matter what
                    # the loss did — a fixed cadence masquerading as a detector.
                    if best is None:
                        best, bad = watch, 0
                    else:
                        improved = (best - watch) / max(abs(best), 1e-12)
                        if improved > args.roll_tol:
                            best, bad = watch, 0
                        else:
                            bad += 1
                    if bad >= args.roll_patience and \
                            global_step - last_roll >= args.roll_min_gap:
                        new, y = roll_once(model, ds.series.astype(np.float64),
                                           args.seq_len, args.pred_len, device)
                        ds.set_series(new)
                        n_roll += 1
                        last_roll = global_step
                        gen = min(1.0, n_roll * args.pred_len / len(ds.series))
                        guide, guide_norm, vloss = guide_and_loss(
                            model, ds, pool, args, device)
                        guide_step = global_step
                        orig = eval_loss(model, frozen, pool, args, device)
                        # Only the live loss is about a changed target and has to
                        # be forgotten. The frozen span did not move, so its best
                        # carries over — otherwise every roll would hand the
                        # detector a free "improvement" and the cadence would be
                        # fixed rather than earned.
                        bad = 0
                        if args.roll_signal == 'rolling':
                            best = None
                        rolls.append({'roll': n_roll, 'step': global_step,
                                      'val_loss_after': vloss,
                                      'orig_val_loss': orig,
                                      'generated_fraction': gen,
                                      'advanced_steps': n_roll * args.pred_len})
                        print(f'  [roll {n_roll}/{max_rolls}] step {global_step}: '
                              f'guide advanced {n_roll * args.pred_len:,} steps, '
                              f'{gen:.0%} of it now generated  '
                              f'| val {vloss:.4f}  original-val {orig:.4f}',
                              flush=True)
                        rec_extra.update(rolled=True, orig_val_loss=orig)
                elif not args.no_roll and gen_now >= args.max_generated and \
                        n_roll < max_rolls:
                    if not getattr(args, '_capped', False):
                        print(f'  [roll] stopped at {gen_now:.0%} generated '
                              f'(--max_generated {args.max_generated:.0%}); the '
                              f'guide is frozen from here.', flush=True)
                        args._capped = True
                else:
                    if best is None or watch < best:
                        best = watch

            greats_active = (
                guide is not None and global_step >= args.greats_start_step
                and (global_step - args.greats_start_step) % (args.greats_pause + 1) == 0)

            rec = {'global_step': global_step + 1, 'epoch': epoch, 'step': step,
                   'lr': float(scheduler.get_last_lr()[0]),
                   'greats_active': greats_active, 'n_roll': n_roll}
            if due:
                rec.update(rec_extra)

            if greats_active:
                _, train_batch, info = SG.select_by_static_guide(
                    model, train_batch, guide, pred_len=args.pred_len,
                    device=device, selection_ratio=args.selection_ratio)
                rec.update(info)

            bx, by, _, _ = train_batch
            bx = bx.float().to(device)
            by = by.float().to(device)
            optimizer.zero_grad()
            out = model(bx)[:, -args.pred_len:, :]
            loss = nn.functional.mse_loss(out, by[:, -args.pred_len:, :])
            loss.backward()
            optimizer.step()
            scheduler.step()

            losses.append(loss.item())
            rec['loss'] = loss.item()
            records.append(rec)
            global_step += 1
            if step % log_every == 0 or step == len(train_loader):
                print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                      f'  loss={np.mean(losses):.4f}  rolls={n_roll}'
                      f'  [{"GREATS" if greats_active else "off"}]', flush=True)

        ck = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
        torch.save(model.state_dict(), ck)
        print(f'Epoch {epoch}/{args.train_epochs}  train={np.mean(losses):.4f}'
              f'  rolls={n_roll}  -> {ck}', flush=True)

    with open(os.path.join(args.checkpoints, 'loss_log.json'), 'w') as f:
        json.dump({'records': records, 'rolls': rolls}, f, indent=2)
    print(f'\n{n_roll} roll(s); the guide ended {n_roll * args.pred_len:,} raw steps '
          f'ahead of where validation started.', flush=True)
    if rolls:
        print('  roll   step   val_loss   original_val   generated   gap between rolls')
        prev = None
        for r in rolls:
            gapn = '-' if prev is None else str(r['step'] - prev)
            prev = r['step']
            print('  %4d %6d %10.4f %14.4f %10.0f%% %14s'
                  % (r['roll'], r['step'], r['val_loss_after'],
                     r['orig_val_loss'], 100 * r['generated_fraction'], gapn))
        print('  original_val is measured against the untouched validation span '
              'and is the only uncontaminated number here.')
        gaps = [rolls[i]['step'] - rolls[i - 1]['step'] for i in range(1, len(rolls))]
        if gaps and len(set(gaps)) == 1:
            print(f'  ! every gap is exactly {gaps[0]} steps — the detector is not '
                  f'detecting a plateau, it is running out of patience on a '
                  f'schedule. With --roll_signal rolling that is expected, since '
                  f'each roll makes the target easier and resets the baseline.')
        o = [r['orig_val_loss'] for r in rolls]
        if len(o) > 2 and min(o[len(o) // 2:]) >= min(o[:len(o) // 2]):
            print('  ! the frozen validation loss stopped improving partway '
                  'through the rolls — past that point the run was optimising '
                  'self-consistency, not accuracy.')
    print(f'Loss log saved → {args.checkpoints}/loss_log.json', flush=True)
    return model


if __name__ == '__main__':
    train(build_args())
