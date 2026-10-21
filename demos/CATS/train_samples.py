#!/usr/bin/env python3
"""Train the coarse model on the CSVs build_samples.py emitted.

Unlike train_coarse.py, no windowing or pooling happens here — the samples are
already coarse windows of exactly seq_len + pred_len points. This script only
decides how much of each source the model sees, and trains.

Mixing
------
Every batch element is drawn by first picking a source from `--probability`, then
a row uniformly from it. That is Chronos's scheme, and it decouples the mixture
from how many rows each file happens to have: 392 real windows and 5,000 mixup
windows can still be sampled 45/45 if that is what you want. The defaults follow
Chronos — 0.9 of the mass on data that resembles the target series (real +
tsmixup) and 0.1 on kernelsynth, which is there to teach the shape vocabulary,
not the dataset.

    --sources real tsmixup kernelsynth --probability 0.45 0.45 0.1

Per-sample normalization
------------------------
kernelsynth draws come out of a GP prior with whatever scale the kernel implies,
sometimes orders of magnitude above the real windows. The model instance-
normalizes internally and denormalizes back, so the loss lands in each sample's
own units — a synthetic window with std 100 would then contribute 10,000x the
gradient of a real one and quietly dominate training. `--sample_norm input`
(default) standardizes every row by its own *input* statistics, which is the
same quantity the model's internal norm uses and reads nothing from the target.

Holdout
-------
These CSVs have no val split, and the honest evaluation is the one-shot test
forecast in pipeline_coarse.py stage 3. As a cheap in-loop signal, `--holdout N`
reserves the last N real windows — the most recent coarse data, closest to the
test span — and scores them each epoch. They are excluded from training.

The run writes a config.json that pipeline_coarse.py can adopt, including
coarse_order=pool_first, so stage 3 rebuilds its input the way build_samples.py
built these rows rather than the way train_coarse.py does.

Usage
-----
    python train_samples.py --dir ./samples/ETTh1_c6 \
        --sources real tsmixup kernelsynth --probability 0.45 0.45 0.1 \
        --train_epochs 200 --checkpoints ./runs/samples_ETTh1_c6

    python pipeline_coarse.py --stage all \
        --checkpoints ./runs/samples_ETTh1_c6 --ckpt best_e200 \
        --data ETTh1 --dataset_path ../local_data --out_dir ./pipe/samples_ETTh1_c6
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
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
build_model = _cats_train.build_model
_Tee = _cats_train._Tee


def load_sources(d, names):
    """{name: [N, T] array} for each requested CSV that exists."""
    out = {}
    for n in names:
        p = os.path.join(d, f'{n}.csv')
        if not os.path.isfile(p):
            raise SystemExit(f'{p} not found. build_samples.py writes real.csv, '
                             f'kernelsynth.csv and tsmixup.csv; --sources must name '
                             f'files that exist.')
        a = pd.read_csv(p).iloc[:, 1:].values.astype(np.float32)
        if len(a):
            out[n] = a
    return out


class MixedSamples(Dataset):
    """Every row of every source, once per epoch.

    Coverage rather than sampling: an epoch is the concatenation of the chosen
    CSVs, so each row is seen exactly once and "epoch" means what it usually
    means. The mixture is then whatever the row counts are — which is already
    what --n_kernelsynth and --n_tsmixup decide, so there is no second knob to
    contradict the first.

    `--source_repeat` tiles a source an integer number of times when you want to
    weight it up without regenerating the files. Real windows are the scarce
    source (a few hundred against thousands of synthetic), so repeating them is
    the usual reason to reach for it. Everything is still covered.

    `--mix sample` switches to drawing by probability instead — Chronos's
    scheme, which makes sense when training by step count over far more data
    than one epoch can cover.
    """

    def __init__(self, sources, seq_len, pred_len, norm, seed,
                 repeats=None, mode='concat', probs=None, n_per_epoch=None):
        self.names = list(sources)
        self.arrays = [sources[n] for n in self.names]
        self.seq_len, self.pred_len = seq_len, pred_len
        self.norm = norm
        self.mode = mode
        self.repeats = repeats or [1] * len(self.names)
        self.probs = (np.asarray(probs, float) / float(np.sum(probs))
                      if probs is not None else None)
        self.n = n_per_epoch
        self.rng = np.random.default_rng(seed)
        self.enc_in = 1
        self.resample()

    def resample(self):
        if self.mode == 'concat':
            pairs = [(i, r) for i, a in enumerate(self.arrays)
                     for _ in range(self.repeats[i]) for r in range(len(a))]
            self.index = np.asarray(pairs, dtype=np.int64)
        else:
            s = self.rng.choice(len(self.arrays), size=self.n, p=self.probs)
            r = np.array([self.rng.integers(len(self.arrays[i])) for i in s])
            self.index = np.stack([s, r], axis=1)
        self.n = len(self.index)
        self.counts = {n: int((self.index[:, 0] == i).sum())
                       for i, n in enumerate(self.names)}

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        si, ri = self.index[i]
        row = self.arrays[si][ri].astype(np.float32)
        if self.norm == 'input':
            head = row[:self.seq_len]
            m, sd = head.mean(), head.std()
            row = (row - m) / (sd + 1e-5)
        x = torch.from_numpy(row[:self.seq_len]).unsqueeze(-1)
        y = torch.from_numpy(row[self.seq_len:]).unsqueeze(-1)
        return x, y


def as_batch(arr, seq_len, norm):
    """A whole array of rows as one (x, y) pair, normalized like the dataset."""
    a = arr.astype(np.float32).copy()
    if norm == 'input':
        head = a[:, :seq_len]
        m = head.mean(axis=1, keepdims=True)
        sd = head.std(axis=1, keepdims=True)
        a = (a - m) / (sd + 1e-5)
    x = torch.from_numpy(a[:, :seq_len]).unsqueeze(-1)
    y = torch.from_numpy(a[:, seq_len:]).unsqueeze(-1)
    return x, y


@torch.no_grad()
def score(model, x, y, device, bs=64):
    model.eval()
    se = ae = n = 0
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].to(device)
        yb = y[i:i + bs].to(device)
        out = model(xb)[:, -yb.shape[1]:, :]
        se += float(((out - yb) ** 2).sum())
        ae += float((out - yb).abs().sum())
        n += yb.numel()
    model.train()
    return se / max(n, 1), ae / max(n, 1)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', required=True, help='folder written by build_samples.py')
    p.add_argument('--sources', nargs='+', default=['real', 'tsmixup', 'kernelsynth'])
    p.add_argument('--mix', choices=['concat', 'sample'], default='concat',
                   help='concat (default): one epoch is every row of every source, '
                        'exactly once. sample: draw each batch element by '
                        '--probability, so an epoch is a fixed number of draws '
                        'with replacement — Chronos\'s scheme, for when there is '
                        'far more data than an epoch can cover.')
    p.add_argument('--source_repeat', type=int, nargs='+', default=None,
                   help='Tile each source this many times per epoch, parallel to '
                        '--sources. Weights a scarce source up without '
                        'regenerating files, and still covers everything. '
                        'e.g. --source_repeat 8 1 1')
    p.add_argument('--probability', type=float, nargs='+', default=None,
                   help='--mix sample only; defaults to equal shares.')
    p.add_argument('--sample_norm', choices=['input', 'none'], default='input')
    p.add_argument('--samples_per_epoch', type=int, default=0,
                   help='0 = the total number of rows across the chosen sources.')
    p.add_argument('--holdout', type=int, default=32,
                   help='Last N real windows kept out of training and scored each '
                        'epoch. 0 disables.')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--train_epochs', type=int, default=200)
    p.add_argument('--learning_rate', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--checkpoints', required=True)
    # Model (same surface as train.py / train_coarse.py)
    p.add_argument('--d_model', type=int, default=256)
    p.add_argument('--d_ff', type=int, default=256)
    p.add_argument('--n_heads', type=int, default=16)
    p.add_argument('--d_layers', type=int, default=3)
    p.add_argument('--patch_len', type=int, default=24)
    p.add_argument('--stride', type=int, default=24)
    p.add_argument('--dropout', type=float, default=0.2)
    p.add_argument('--QAM_start', type=float, default=0.1)
    p.add_argument('--QAM_end', type=float, default=0.2)
    p.add_argument('--query_independence', action='store_true')
    p.add_argument('--store_attn', action='store_true')
    p.add_argument('--padding_patch', type=str, default='end')
    p.add_argument('--gpu', type=int, default=0)
    args = p.parse_args()

    meta_path = os.path.join(args.dir, 'meta.json')
    if not os.path.isfile(meta_path):
        raise SystemExit(f'no meta.json in {args.dir} — this must be a folder '
                         f'written by build_samples.py.')
    meta = json.load(open(meta_path))
    args.seq_len, args.pred_len = meta['seq_len'], meta['pred_len']

    for flag, val in (('--probability', args.probability),
                      ('--source_repeat', args.source_repeat)):
        if val is not None and len(val) != len(args.sources):
            raise SystemExit(f'--sources has {len(args.sources)} entries but '
                             f'{flag} has {len(val)}.')
    if args.probability is not None and args.mix != 'sample':
        print('  ! --probability is ignored under --mix concat; use '
              '--source_repeat to weight a source, or --mix sample.', flush=True)

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    src = load_sources(args.dir, args.sources)

    geom = (f'gap={meta["gap"]:,}' if meta.get('kind') == 'gapped'
            else f'G={meta.get("G", 1)}')
    print(f'{meta["dataset"]} ch{meta["channel"]} ({meta.get("channel_name")})  '
          f'{geom}  {args.seq_len} -> {args.pred_len}', flush=True)

    held = None
    if args.holdout > 0 and 'real' in src:
        k = min(args.holdout, max(0, len(src['real']) - 1))
        if k:
            held = src['real'][-k:]
            src['real'] = src['real'][:-k]
            print(f'  holdout: last {k} real windows kept out of training', flush=True)
        if len(src['real']) == 0:
            del src['real']

    keep = [i for i, n in enumerate(args.sources) if n in src]
    names = [args.sources[i] for i in keep]
    reps = [args.source_repeat[i] for i in keep] if args.source_repeat else None
    probs = ([args.probability[i] for i in keep] if args.probability
             else [1.0] * len(names)) if args.mix == 'sample' else None
    per_epoch = args.samples_per_epoch or sum(len(src[n]) for n in names)

    ds = MixedSamples({n: src[n] for n in names}, args.seq_len, args.pred_len,
                      args.sample_norm, args.seed, repeats=reps, mode=args.mix,
                      probs=probs, n_per_epoch=per_epoch)

    print(f'  {"source":<13} {"rows":>8} {"repeat":>7} {"per epoch":>10} {"share":>7}',
          flush=True)
    for i, n in enumerate(names):
        c = ds.counts[n]
        print(f'  {n:<13} {len(src[n]):>8,} {(reps[i] if reps else 1):>7} '
              f'{c:>10,} {c / len(ds):>7.1%}', flush=True)
    print(f'  epoch = {len(ds):,} samples ({args.mix}), batch {args.batch_size}, '
          f'sample_norm={args.sample_norm}', flush=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, drop_last=True)

    model = build_model(args, 1).to(device)
    opt = Adam(model.parameters(), lr=args.learning_rate)
    sched = OneCycleLR(opt, max_lr=args.learning_rate,
                       steps_per_epoch=len(loader), epochs=args.train_epochs)

    hx = hy = None
    if held is not None:
        hx, hy = as_batch(held, args.seq_len, args.sample_norm)

    os.makedirs(args.checkpoints, exist_ok=True)
    cfg = dict(vars(args))
    cfg.update({
        'data': [meta['dataset']], 'channels': [meta['channel']], 'univariate': True,
        'features': 'M', 'label_len': 0, 'train_on': 'train+val',
        'kind': meta.get('kind', 'coarse'),
        'samples_dir': os.path.abspath(args.dir),
        'smooth_kernel': meta['settings'].get('smooth_kernel', 'hann'),
        'smooth_causal': meta['settings'].get('smooth_causal', False),
    })
    if meta.get('kind') == 'gapped':
        # No pooling in this geometry; what stage-3-equivalent generation needs is
        # the gap and the raw smoothing, both carried straight through.
        cfg.update({'gap': meta['gap'], 'gen_stride': meta['gen_stride'],
                    'smooth_window': meta['settings'].get('smooth_window', 0),
                    'downsample_factor': 1})
    else:
        cfg.update({
            'downsample_factor': meta['G'],
            'downsample_method': meta['settings']['downsample_method'],
            # build_samples pools and then smooths; pipeline_coarse must do the
            # same or step 3 hands the model an input it never trained on.
            'coarse_order': 'pool_first',
            'presmooth': meta['settings']['presmooth'],
            'smooth_coarse': meta['settings']['smooth_coarse'],
            'smooth_window': 0, 'smooth_scale': None,
        })
    with open(os.path.join(args.checkpoints, 'config.json'), 'w') as f:
        json.dump(cfg, f, indent=2, default=str)
    tee = _Tee(os.path.join(args.checkpoints, 'log.txt'))

    log_every = max(1, len(loader) // 20)
    records = []
    try:
        for epoch in range(1, args.train_epochs + 1):
            ds.resample()
            model.train()
            losses = []
            for step, (x, y) in enumerate(loader, 1):
                x, y = x.float().to(device), y.float().to(device)
                opt.zero_grad()
                out = model(x)[:, -args.pred_len:, :]
                loss = nn.functional.mse_loss(out, y)
                loss.backward()
                opt.step()
                sched.step()
                losses.append(loss.item())
                if step % log_every == 0 or step == len(loader):
                    print(f'  Epoch {epoch}  step {step}/{len(loader)}'
                          f'  loss={np.mean(losses):.4f}', flush=True)
            ck = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
            torch.save(model.state_dict(), ck)
            extra = ''
            rec = {'epoch': epoch, 'train': float(np.mean(losses)),
                   'lr': float(sched.get_last_lr()[0])}
            if hx is not None:
                mse, mae = score(model, hx, hy, device)
                extra = f'  holdout_mse={mse:.4f} holdout_mae={mae:.4f}'
                rec.update(holdout_mse=mse, holdout_mae=mae)
            records.append(rec)
            print(f'Epoch {epoch}/{args.train_epochs}  train={np.mean(losses):.4f}'
                  f'{extra}  -> {ck}', flush=True)
        print('Done.', flush=True)
    finally:
        tee.close()

    with open(os.path.join(args.checkpoints, 'loss_log.json'), 'w') as f:
        json.dump(records, f, indent=2)
    print(f'Loss log saved → {args.checkpoints}/loss_log.json', flush=True)


if __name__ == '__main__':
    main()
