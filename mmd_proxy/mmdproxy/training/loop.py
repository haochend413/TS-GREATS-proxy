"""One training loop, for every arm.

There is deliberately only one. In the code this was extracted from, each
selection method was its own copy of a training script, which meant an
experiment comparing two methods was also comparing two loops — different
schedules, different warmups, different orders — and no result could be
attributed to the selection rule alone. Here the loop is fixed and the selector
is an argument, so the arms differ in exactly one thing.

What a step does:

    1. the loader hands a batch and the corpus positions it came from
    2. a batch selector, if there is one, keeps some of it
    3. the optimiser steps on what was kept
    4. the recorder writes down which positions those were, and what the
       selector scored them

A pool selector never reaches step 2: it narrows the corpus before the loop
starts, so its arm trains on whole batches of a smaller corpus. That asymmetry
is real and is the thing to keep in mind when reading the results — a pool
selector sees each of its windows every epoch, a batch selector re-picks every
epoch — which is why `steps_per_epoch` is reported per arm and why `full` is in
the ladder at all.
"""

import json
import os
import time

import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

from ..data.windows import IndexedDataset
from ..models import build_model
from ..selection.base import take
from ..selection.recorder import SelectionRecord
from .evaluate import evaluate, mse_loss, summarize


def make_loader(ds, batch_size, shuffle=True, drop_last=True, num_workers=0,
                indexed=False, seed=0):
    if indexed:
        ds = IndexedDataset(ds)
    g = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, num_workers=num_workers, generator=g)


def train_arm(arm, selector, bundle, ctx, cfg, seed, out_dir, device,
              record=True, progress=None):
    """Train one arm end to end and return its record.

    Returns a dict with the per-epoch val/test metrics, the summary, the
    selector's own report, and — when `record` is on — the positions it kept and
    the scores it gave, saved beside the checkpoints.
    """
    t_cfg, s_cfg = cfg.training, cfg.selection
    torch.manual_seed(seed)
    np.random.seed(seed)

    # --- the corpus this arm trains on ----------------------------------
    pool_positions, pool_scores = None, None
    train_ds = bundle.train
    batch_size = int(t_cfg['batch_size'])
    if selector.kind == 'pool':
        t0 = time.time()
        if getattr(selector, '_preset', None) is None:
            print(f'  [{arm}] choosing an offline subset of '
                  f'{len(bundle.train):,} windows ...', flush=True)
        pool_positions, pool_scores = selector.select_pool(ctx)
        train_ds = bundle.restricted(pool_positions)
        print(f'  [{arm}] training on {len(train_ds):,} of '
              f'{len(bundle.train):,} windows'
              + (f' (chosen in {time.time() - t0:.0f}s)'
                 if getattr(selector, '_preset', None) is None else ''),
              flush=True)
        # A batch selector's *effective* batch is already `ratio x batch_size`:
        # it is handed 32 windows, keeps 16, and steps the optimiser on 16. A
        # pool selector is handed a corpus that is `ratio` of the size and then
        # trains on whole batches of it — so at the same `batch_size` it takes
        # half the optimiser steps at double the batch, over the same number of
        # windows per epoch, and `OneCycleLR` (built from steps_per_epoch) is a
        # different schedule too. `mmd_val - random` would then be measuring the
        # subset *and* the schedule at once.
        #
        # Scaling the pool arm's batch by the same ratio makes the two exactly
        # comparable: floor(N/B) steps of round(ratio*B) windows either way
        # (4,536/32 = 141 steps of 16; 2,268/16 = 141 steps of 16), leaving the
        # choice of windows as the only difference. `training.pool_batch:
        # "same"` restores the old behaviour for a run that has to match results
        # produced before this existed.
        if str(t_cfg.get('pool_batch', 'match')).lower() == 'match':
            batch_size = max(1, int(round(s_cfg['ratio'] * batch_size)))
            print(f'  [{arm}] batch {batch_size} (= ratio x '
                  f'{t_cfg["batch_size"]}), to match the optimiser steps a '
                  'batch selector takes', flush=True)
    elif hasattr(selector, 'start_run'):
        selector.start_run(ctx)

    train_loader = make_loader(train_ds, batch_size, shuffle=True,
                               drop_last=True, num_workers=t_cfg['num_workers'],
                               indexed=True, seed=seed)
    if len(train_loader) == 0:
        raise SystemExit(
            f'{arm}: {len(train_ds):,} windows is fewer than one batch of '
            f'{batch_size}. Lower training.batch_size, or raise the '
            'budget / selection ratio.')

    model = build_model(cfg.model, bundle.enc_in, bundle.seq_len,
                        bundle.pred_len, device=device).to(device)
    optimizer = Adam(model.parameters(), lr=t_cfg['lr'])
    if ctx is not None:             # arms that select nothing may pass none
        ctx.optimizer = optimizer
    scheduler = OneCycleLR(optimizer, max_lr=t_cfg['lr'],
                           steps_per_epoch=len(train_loader),
                           epochs=t_cfg['epochs'])

    ckpt_dir = os.path.join(out_dir, 'runs', f'{arm}_seed{seed}')
    os.makedirs(ckpt_dir, exist_ok=True)
    keep_ckpt = t_cfg.get('keep_checkpoints', 'all')

    interval = t_cfg.get('overlap_every_steps', 0) if arm == 'greats' else 0
    if type(interval) is not int or interval < 0:
        raise ValueError('training.overlap_every_steps must be a nonnegative integer')
    probe = None
    if interval:
        from ..selection.overlap import OverlapProbe
        probe = OverlapProbe(model, selector, ctx, ckpt_dir, batch_size)
    final_step = len(train_loader) * t_cfg['epochs']

    # Positions are recorded against the *corpus*, not against this arm's
    # narrowed view of it, so every arm's record is indexed the same way and two
    # arms' choices are directly comparable as sets.
    to_corpus = (np.asarray(pool_positions, dtype=int) if pool_positions is not None
                 else None)
    rec = SelectionRecord(len(bundle.train), t_cfg['epochs']) if record else None

    print(f'  [{arm}] {len(train_ds):,} windows, {len(train_loader)} batches/epoch '
          f'of {batch_size}, {t_cfg["epochs"]} epochs, {selector.describe()}',
          flush=True)
    if progress:
        progress({'event': 'arm_started', 'arm': arm, 'seed': seed,
                  'epochs_total': int(t_cfg['epochs']),
                  'steps_per_epoch': len(train_loader)})

    rows, losses, step = [], [], 0
    best_val, best_epoch = float('inf'), None
    best_path = os.path.join(ckpt_dir, 'best_val.pth')
    t_start = time.time()
    for epoch in range(1, t_cfg['epochs'] + 1):
        model.train()
        epoch_losses = []
        log_every = max(1, len(train_loader) // 5)
        for i, batch in enumerate(train_loader, 1):
            tensors, positions = batch[:-1], batch[-1].numpy()
            scores = None
            if selector.kind == 'batch':
                idx, scores = selector.select_batch(model, tensors, step, ctx)
                kept = np.asarray(idx, dtype=int)
                tensors = take(tensors, torch.as_tensor(kept, dtype=torch.long))
            else:
                kept = np.arange(len(positions))

            optimizer.zero_grad()
            loss = mse_loss(model, tensors, device, bundle.pred_len)
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_losses.append(loss.item())
            step += 1

            if probe is not None and (step % interval == 0 or step == final_step):
                probe.observe(model, step)

            if rec is not None:
                p = positions if to_corpus is None else to_corpus[positions]
                rec.observe(epoch, p[kept], scores=scores, offered_positions=p)
            if i % log_every == 0 or i == len(train_loader):
                print(f'    epoch {epoch:>3} step {i}/{len(train_loader)}  '
                      f'loss={np.mean(epoch_losses):.5f}', flush=True)

        torch.save(model.state_dict(), os.path.join(ckpt_dir, f'e{epoch}.pth'))
        # Every epoch of every run is a checkpoint, and nothing deletes them: at
        # 15 epochs x 961 cells x 3 arms x 3 seeds that is ~130,000 files and
        # ~570 GB for a `cats` grid. Only `probe` ever reads a mid-training
        # checkpoint, so a grid that is not probed can keep the last few.
        if keep_ckpt != 'all':
            stale = epoch - (1 if keep_ckpt == 'last' else int(keep_ckpt))
            if stale >= 1:
                try:
                    os.remove(os.path.join(ckpt_dir, f'e{stale}.pth'))
                except OSError:
                    pass
        row = {'epoch': epoch, 'train_loss': float(np.mean(epoch_losses))}
        for k, v in evaluate(model, bundle.val, device, bundle.pred_len,
                             t_cfg['batch_size'] * 2).items():
            row[f'val_{k}'] = v
        if row[f'val_{cfg.report["metric"]}'] < best_val:
            best_val = row[f'val_{cfg.report["metric"]}']
            best_epoch = epoch
            torch.save(model.state_dict(), best_path)
        rows.append(row)
        losses.append(row['train_loss'])
        print(f'  [{arm}] epoch {epoch}/{t_cfg["epochs"]}  '
              f'train={row["train_loss"]:.5f}  val_mse={row["val_mse"]:.5f}',
              flush=True)
        if progress:
            # Only training/validation information is published while model
            # selection is in progress. The holdout does not exist in live
            # status until the validation-selected checkpoint is final.
            progress({'event': 'epoch_completed', 'arm': arm, 'seed': seed,
                      'epoch': epoch, 'epochs_total': int(t_cfg['epochs']),
                      'train_loss': row['train_loss'],
                      'val_mse': row['val_mse']})

    # The holdout is opened exactly once for the checkpoint policy committed in
    # the config. ``selected`` lets validation choose; ``last`` fixes the final
    # epoch and removes checkpoint selection from the val-axis comparison.
    # Neither policy can react to test because no test metric exists yet.
    policy = cfg.report.get('summary', 'selected')
    if policy == 'selected':
        eval_epoch = best_epoch
        eval_path = best_path
        model.load_state_dict(torch.load(eval_path, map_location=device))
    elif policy == 'last':
        eval_epoch = int(t_cfg['epochs'])
        eval_path = os.path.join(ckpt_dir, f'e{eval_epoch}.pth')
        # `model` already holds this state; loading is unnecessary and avoiding
        # it also lets a keep-checkpoints policy prune older files freely.
    else:
        raise ValueError(f'unknown report.summary {policy!r}')
    test_metrics = evaluate(model, bundle.test, device, bundle.pred_len,
                            t_cfg['batch_size'] * 2)
    evaluated = rows[eval_epoch - 1]
    for k, v in test_metrics.items():
        evaluated[f'test_{k}'] = v
    checkpoint_label = ('validation-selected' if policy == 'selected'
                        else 'precommitted final')
    print(f'  [{arm}] holdout evaluated once at {checkpoint_label} epoch '
          f'{eval_epoch}: test_mse={test_metrics["mse"]:.5f}', flush=True)
    if progress:
        progress({'event': 'holdout_completed', 'arm': arm, 'seed': seed,
                  'evaluation_policy': policy, 'evaluation_epoch': eval_epoch,
                  'test_evaluations': 1})

    secs = time.time() - t_start
    out = {
        'arm': arm, 'seed': seed, 'ckpt_dir': ckpt_dir,
        'selector': selector.info(),
        'n_train_windows': len(train_ds),
        'n_corpus_windows': len(bundle.train),
        'steps_per_epoch': len(train_loader),
        'batch_size': batch_size,
        'keep_checkpoints': keep_ckpt,
        'best_val_checkpoint': best_path,
        'evaluation_checkpoint': eval_path,
        'test_evaluations': 1,
        'windows_per_step': (batch_size if selector.kind != 'batch'
                             else max(1, int(round(s_cfg['ratio'] * batch_size)))),
        'train_secs': round(secs, 1),
        'epochs': rows,
        'summary': summarize(rows, cfg.report['metric'], policy),
    }
    if probe is not None:
        probe.save(len(train_loader))
        out['overlap_record'] = os.path.join(ckpt_dir, 'overlap.npz')
    if pool_positions is not None:
        np.savez_compressed(os.path.join(ckpt_dir, 'pool_selection.npz'),
                            positions=np.asarray(pool_positions, dtype=np.int32),
                            scores=np.asarray(pool_scores, dtype=np.float32)
                            if pool_scores is not None else np.zeros(0, np.float32))
        out['pool_selection'] = os.path.join(ckpt_dir, 'pool_selection.npz')
    if rec is not None:
        rec.save(os.path.join(ckpt_dir, 'selection.npz'))
        out['selection_record'] = os.path.join(ckpt_dir, 'selection.npz')
        out['selection_summary'] = rec.summary()
    with open(os.path.join(ckpt_dir, 'run.json'), 'w') as f:
        json.dump(out, f, indent=2)
    return out, rec, (to_corpus if to_corpus is not None else None)
