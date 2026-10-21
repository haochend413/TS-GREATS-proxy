#!/usr/bin/env python3
"""Step 4 of the guiding-set ablation: look at what the models actually predict.

The correlation plots say a distant guiding block costs you test loss. This says
*where* and *how*. Point it at one or more trained runs and it re-runs them over
the test block and draws their forecasts against the truth.

Naming a run
------------
    <method>:<split>[:<seed>[:<epoch>]]      e.g.  greats:3        greats:3:0:12
    /path/to/best_e12.pth                    any checkpoint, config read from
                                             its own directory

`<split>` is the guiding block the run was trained with — the whole point of the
comparison is putting `greats:3` (guided by a block far from test) next to
`greats:6` (guided by a near one) on the same axes. Seed defaults to 0. Epoch
defaults to `--epoch selected`, the epoch the guiding block itself chose, which
is the model the ablation reports.

Three figures
-------------
    06_stitch.png    The test block end to end. Windows are taken at stride =
                     pred_len so the forecasts tile the span without overlapping,
                     which makes the panel a genuine continuous forecast rather
                     than a smear of overlapping predictions. Residuals below.
    07_windows.png   A handful of individual windows at full size: input context,
                     truth, and every run's forecast. This is where you see
                     whether a bad run is off in level, in phase, or in amplitude.
    08_profile.png   Two error views — MAE against horizon step (does the run
                     fall apart at h=1 or only at h=96?) and MAE against position
                     in the test block (is the damage everywhere or in one
                     regime?).

Everything is drawn in the scaled units every loss in this project is computed
in. `--unscale` inverts the StandardScaler for a plot in the data's own units;
the metrics stay scaled either way so they match results.json.

Usage
-----
    python predict_ablation.py --dir ./ablation/ETTh1_ch6 --runs greats:3 greats:6
    python predict_ablation.py --dir ./ablation/ETTh1_ch6 \
        --runs baseline:3 greats:3 saba_greats:3 --epoch final --n_windows 6
"""

import sys
import os
import json
import argparse

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from ablation_data import load_scaled_series, AblationSplits

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model = _cats_train.build_model

TRUTH_COLOR = '#222222'
PALETTE = ['#4C72B0', '#C44E52', '#55A868', '#DD8452', '#8172B3', '#937860']


# ---------------------------------------------------------------------------
# Resolving a run spec to a checkpoint
# ---------------------------------------------------------------------------

def _epoch_for(res, method, split, seed, policy):
    """Which epoch's checkpoint a policy names, from what results.json recorded."""
    if policy not in ('selected', 'final', 'best'):
        return int(policy)
    for r in res.get('runs', []):
        if (r['method'], r['split'], r['seed']) != (method, split, seed):
            continue
        rows = r.get('epochs') or []
        if not rows:
            break
        if policy == 'selected':
            e = r['summary'].get('selected_epoch')
            if e is not None:
                return int(e)
        if policy == 'best':
            return int(min(rows, key=lambda x: x['test_mse'])['epoch'])
        return int(rows[-1]['epoch'])
    raise SystemExit(
        f'--epoch {policy} needs results.json to hold run {method}:{split}:{seed}; '
        'it does not. Give an explicit epoch number instead.')


def resolve(spec, root, res, policy):
    """(label, ckpt_path, config dict) for one run spec."""
    if spec.endswith('.pth') or os.path.sep in spec:
        path = os.path.abspath(spec)
        if not os.path.exists(path):
            raise SystemExit(f'{path} not found')
        cdir = os.path.dirname(path)
        label = f'{os.path.basename(cdir)}/{os.path.basename(path)[:-4]}'
    else:
        parts = spec.split(':')
        method = parts[0]
        split = int(parts[1]) if len(parts) > 1 else 0
        seed = int(parts[2]) if len(parts) > 2 else 0
        epoch = _epoch_for(res, method, split, seed,
                           parts[3] if len(parts) > 3 else policy)
        cdir = os.path.join(root, 'runs', method, f'split{split}_seed{seed}')
        path = os.path.join(cdir, f'best_e{epoch}.pth')
        if not os.path.exists(path):
            raise SystemExit(
                f'{path} not found. `./ablation.sh status` lists what has been '
                'trained; --epoch takes selected/final/best or a number.')
        label = f'{method} P{split} (e{epoch})'
    cfg_path = os.path.join(cdir, 'config.json')
    if not os.path.exists(cfg_path):
        raise SystemExit(f'{cfg_path} missing — the run did not finish setting up')
    with open(cfg_path) as f:
        cfg = json.load(f)
    return label, path, cfg


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict(ckpt_path, cfg, dataset, indices, device):
    """[N, pred_len, C] forecasts for the given window indices, in scaled units."""
    ns = argparse.Namespace(**cfg)
    model = build_model(ns, dataset.enc_in).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    out = []
    B = 64
    for i in range(0, len(indices), B):
        batch = [dataset[int(j)] for j in indices[i:i + B]]
        bx = torch.stack([b[0] for b in batch]).float().to(device)
        out.append(model(bx)[:, -ns.pred_len:, :].cpu().numpy())
    return np.concatenate(out, axis=0)


def truths(dataset, indices, pred_len):
    return np.stack([dataset[int(j)][1][-pred_len:].numpy() for j in indices])


def metrics(pred, true):
    d = pred - true
    return {'mse': float((d ** 2).mean()), 'mae': float(np.abs(d).mean())}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_stitch(runs, true, t0, pred_len, ctx, args, path, title):
    """The whole test block: truth, each run's tiled forecast, and residuals."""
    n = true.shape[0] * pred_len
    x = t0 + np.arange(n)
    flat = lambda a: a[:, :, 0].reshape(-1)

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(16, 7), sharex=True,
                                  height_ratios=[2.2, 1], layout='constrained')
    if ctx is not None:
        ax.plot(np.arange(t0 - len(ctx), t0), ctx, lw=0.8, color='#999999',
                label='context (train side)')
    ax.plot(x, flat(true), lw=1.3, color=TRUTH_COLOR, label='truth', zorder=5)
    for i, r in enumerate(runs):
        c = PALETTE[i % len(PALETTE)]
        ax.plot(x, flat(r['pred']), lw=1.2, alpha=0.9, color=c,
                label=f"{r['label']}   mse={r['metrics']['mse']:.4f}")
        ax2.plot(x, flat(r['pred']) - flat(true), lw=1.0, alpha=0.9, color=c)
    # Window borders: each segment is one independent forecast, not a rolling one.
    for b in range(0, n + 1, pred_len):
        for a_ in (ax, ax2):
            a_.axvline(t0 + b, color='#CCCCCC', lw=0.6, zorder=0)
    ax2.axhline(0, color=TRUTH_COLOR, lw=1.0)
    ax.legend(fontsize=9, ncol=2, loc='best')
    ax.set_ylabel('value' + ('' if args.unscale else ' (scaled)'))
    ax2.set_ylabel('residual')
    ax2.set_xlabel('timestep')
    ax2.grid(alpha=0.25)
    ax.set_title(title + f'  —  test block tiled at stride={pred_len} '
                 '(vertical lines = independent forecasts)')
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f'  -> {path}', flush=True)


def fig_windows(runs, true, ds, idx, seq_len, pred_len, t0, args, path, title):
    """A few windows at full size, with their input context."""
    k = min(args.n_windows, len(idx))
    pick = np.linspace(0, len(idx) - 1, k).astype(int)
    ncol = 2
    nrow = int(np.ceil(k / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.5 * ncol, 3.0 * nrow),
                             squeeze=False, layout='constrained')
    for cell, p in enumerate(pick):
        ax = axes[cell // ncol][cell % ncol]
        w = int(idx[p])
        ctx = ds[w][0][:, 0].numpy()
        if args.unscale:
            ctx = _unscale(ctx, args)
        ts = t0 + w
        ax.plot(np.arange(ts, ts + seq_len), ctx, lw=1.0, color='#999999',
                label='input')
        fx = np.arange(ts + seq_len, ts + seq_len + pred_len)
        ax.plot(fx, true[p, :, 0], lw=1.6, color=TRUTH_COLOR, label='truth')
        for i, r in enumerate(runs):
            ax.plot(fx, r['pred'][p, :, 0], lw=1.3, alpha=0.9,
                    color=PALETTE[i % len(PALETTE)], label=r['label'])
        ax.axvline(ts + seq_len, color='#BBBBBB', lw=1.0, ls='--')
        ax.set_title(f'window {w}  (t={ts})', fontsize=9)
        ax.grid(alpha=0.25)
        if cell == 0:
            ax.legend(fontsize=8)
    for cell in range(k, nrow * ncol):
        axes[cell // ncol][cell % ncol].axis('off')
    fig.suptitle(title + '  —  individual forecasts', fontsize=12)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f'  -> {path}', flush=True)


def fig_profile(runs, true, t0, pred_len, path, title):
    """Where the error lives: along the horizon, and along the test block."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4), layout='constrained')
    for i, r in enumerate(runs):
        c = PALETTE[i % len(PALETTE)]
        err = np.abs(r['pred'] - true)                    # [N, pred_len, C]
        ax.plot(np.arange(1, pred_len + 1), err.mean(axis=(0, 2)), lw=1.6,
                color=c, label=r['label'])
        centers = t0 + np.arange(len(err)) * pred_len + pred_len / 2
        ax2.plot(centers, err.mean(axis=(1, 2)), lw=1.4, marker='o', ms=3, color=c)
    ax.set_xlabel('horizon step h')
    ax.set_ylabel('MAE')
    ax.set_title('error vs horizon — does it fail immediately or only far out?')
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    ax2.set_xlabel('timestep (test block)')
    ax2.set_ylabel('MAE per window')
    ax2.set_title('error vs position — everywhere, or one regime?')
    ax2.grid(alpha=0.25)
    fig.suptitle(title, fontsize=12)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f'  -> {path}', flush=True)


def _unscale(a, args):
    sc = args._scaler
    if sc is None:
        return a
    flat = np.asarray(a).reshape(-1, 1)
    return sc.inverse_transform(flat).reshape(np.shape(a))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(
        description="Run trained ablation models on the test block and plot them")
    p.add_argument('--dir', type=str, required=True,
                   help='Ablation directory (holds results.json and runs/).')
    p.add_argument('--runs', type=str, nargs='+', required=True,
                   help='Run specs: method:split[:seed[:epoch]], or a path to a '
                        '.pth. e.g. --runs greats:3 greats:6 baseline:3')
    p.add_argument('--epoch', type=str, default='selected',
                   help='Default epoch policy for specs that do not name one: '
                        'selected (the epoch the guiding block chose — the model '
                        'the ablation reports), final, best, or a number.')
    p.add_argument('--n_windows', type=int, default=4,
                   help='How many individual windows to draw in 07_windows.png.')
    p.add_argument('--stride', type=int, default=None,
                   help='Window stride for the stitched view. Default pred_len, '
                        'which tiles the test block with non-overlapping forecasts.')
    p.add_argument('--unscale', action='store_true',
                   help="Plot in the data's own units instead of scaled ones. "
                        'Metrics stay scaled either way so they match results.json.')
    p.add_argument('--context', type=int, default=0,
                   help='Timesteps of pre-test series to draw for orientation.')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--out_dir', type=str, default=None,
                   help='Default: <dir>/predictions')
    return p.parse_args()


def main():
    args = build_args()
    res_path = os.path.join(args.dir, 'results.json')
    if not os.path.exists(res_path):
        raise SystemExit(f'{res_path} not found — run `./ablation.sh train` first.')
    with open(res_path) as f:
        res = json.load(f)
    cfg = res['config']

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    series = load_scaled_series(
        cfg['data'], dataset_path=cfg.get('dataset_path'), channel=cfg.get('channel'),
        features=cfg.get('features', 'M'), target=cfg.get('target', 'OT'),
        n_splits=cfg.get('n_splits', 9))
    splits = AblationSplits(series, cfg['seq_len'], cfg['label_len'], cfg['pred_len'],
                            context=cfg.get('context', False))
    test = splits.test
    seq_len, pred_len = cfg['seq_len'], cfg['pred_len']

    # Non-overlapping windows: consecutive test windows share seq_len-1 steps, so
    # a stride of 1 would draw the same stretch of series a hundred times over.
    stride = args.stride or pred_len
    idx = np.arange(0, len(test), stride)
    n_full = (len(test) - 1) // stride + 1
    idx = idx[:n_full]

    args._scaler = series['scaler'] if args.unscale else None

    true = truths(test, idx, pred_len)
    runs = []
    for spec in args.runs:
        label, path, rcfg = resolve(spec, args.dir, res, args.epoch)
        print(f'  {label:<26} <- {path}', flush=True)
        pred = predict(path, rcfg, test, idx, device)
        runs.append({'label': label, 'spec': spec, 'ckpt': path,
                     'pred': pred, 'metrics': metrics(pred, true)})

    print(f'\n{"run":<28}{"test mse":>12}{"test mae":>12}   (on {len(idx)} '
          f'non-overlapping windows, stride={stride})')
    print('-' * 64)
    for r in runs:
        print(f'{r["label"]:<28}{r["metrics"]["mse"]:>12.5f}{r["metrics"]["mae"]:>12.5f}')

    out = args.out_dir or os.path.join(args.dir, 'predictions')
    os.makedirs(out, exist_ok=True)

    t0 = test.read_from + seq_len          # global timestep of the first target
    ctx = None
    if args.context > 0:
        a = max(0, t0 - args.context)
        ctx = series['values'][a:t0, 0]
        if args.unscale:
            ctx = _unscale(ctx, args)

    true_p = _unscale(true, args) if args.unscale else true
    runs_p = runs
    if args.unscale:
        runs_p = [dict(r, pred=_unscale(r['pred'], args)) for r in runs]

    ch = series['cols'][0]
    title = f'{series["name"]}  ch={ch}'
    fig_stitch(runs_p, true_p, t0, pred_len, ctx, args,
               os.path.join(out, '06_stitch.png'), title)
    fig_windows(runs_p, true_p, test, idx, seq_len, pred_len, test.read_from, args,
                os.path.join(out, '07_windows.png'), title)
    fig_profile(runs, true, t0, pred_len, os.path.join(out, '08_profile.png'), title)

    npz = os.path.join(out, 'predictions.npz')
    np.savez_compressed(
        npz, true=true, indices=idx, t0=t0, pred_len=pred_len,
        labels=np.array([r['label'] for r in runs]),
        **{f'pred_{i}': r['pred'] for i, r in enumerate(runs)})
    print(f'  -> {npz}   (arrays, for your own plots)', flush=True)


if __name__ == '__main__':
    main()
