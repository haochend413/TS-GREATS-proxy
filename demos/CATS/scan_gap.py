#!/usr/bin/env python3
"""How far is every channel from the test block — as a training set, and as a val?

For each (dataset, channel) in the local data, measures two distances to one
fixed test block:

    train -> test    the 0:8 blocks of that channel, the corpus a run would train on
    val   -> test    its 8:9 block, the corpus a run would validate on

That is 2N distances for N channels, **not** the N^2 of a full study
(`source_gap.py`), because nothing here is paired: a corpus's distance to test
does not depend on which val it is run with. So the whole catalogue — 15,730
channels — is minutes rather than the month a cross product would take, and it
is the right thing to look at *before* choosing which channels to put in a study.

What it is for
--------------
Picking the axes. A study wants corpora that SPREAD along train->test, and vals
that spread along val->test; this ranks every candidate on both so the choice is
made from the numbers instead of from which datasets came to mind. It also shows,
for free, whether the two axes are correlated across the catalogue — if a channel
that is close to test as a corpus is also close as a val, the two axes are not
independent and a study built on them cannot separate their effects.

Cost and accuracy
-----------------
Windows are subsampled to `--pool` evenly spaced starts per channel before any
distance is computed, so cost is O(N * pool^2) and not O(N * series_length). The
default (`--pool 300 --repeats 3`) is deliberately coarser than `source_gap.py`'s,
because this is a scan over thousands of channels used for *ranking*, not the
measurement that goes on a figure's x-axis. Re-measure the chosen handful with
`source_gap.py` before plotting anything against them.

One bandwidth is fixed for the whole scan, from a pooled sample across datasets,
for the same reason `source_gap.py` fixes it: these numbers are ranked against
each other, and a per-pair bandwidth would rescale every comparison by its own
spread.

Usage
-----
    python scan_gap.py --test ETTh1:2:9:10 --out scan.csv
    python scan_gap.py --test ETTh1:2:9:10 --datasets ETTh1 ETTh2 electricity
    python scan_gap.py --test ETTh1:2:9:10 --max_channels 40   # per dataset, for a quick look
"""

import os
import sys
import time
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from measure_split_distance import REPS, mmd2, energy_distance, sliced_wasserstein
from source_data import block_geometry, parse_sel, resolve_span


# ---------------------------------------------------------------------------
# Windows, cheaply
# ---------------------------------------------------------------------------

def windows(values, spans, seq_len, pred_len, pool, rng):
    """[k, T] of `pool` windows drawn evenly from `spans`, without building them all.

    `SpanDataset` materialises every window; at 15,730 channels that is the whole
    cost of the scan and none of it is needed, since everything downstream
    subsamples anyway. Starts are evenly spaced rather than random so the sample
    describes the whole span rather than a random clump of it, and so the scan is
    reproducible without a seed.
    """
    T = seq_len + pred_len
    starts = []
    for a, b in spans:
        if b - a < T:
            continue
        starts.append(np.arange(a, b - T + 1))
    if not starts:
        return None
    starts = np.concatenate(starts)
    if len(starts) > pool:
        starts = starts[(np.arange(pool) * len(starts) // pool).astype(int)]
    return np.stack([values[s:s + T] for s in starts])


def distances(A, B, gamma, metrics, n_proj, rng):
    out = {}
    if 'mmd2' in metrics:
        out['mmd2'] = mmd2(A, B, gamma=gamma)
    if 'energy' in metrics:
        out['energy'] = energy_distance(A, B)
    if 'swd' in metrics:
        out['swd'] = sliced_wasserstein(A, B, n_proj, rng)
    return out


# ---------------------------------------------------------------------------
# The scan
# ---------------------------------------------------------------------------

def series_files(data_dir, datasets):
    out = []
    for f in sorted(os.listdir(data_dir)):
        if not f.endswith('.csv'):
            continue
        name = f[:-4]
        if '_test' in name or 'label' in name:
            continue
        if datasets and name not in datasets:
            continue
        out.append((name, os.path.join(data_dir, f)))
    return out


def channel_reps(df, date_col, cols, args, rng, fn):
    """Yield (channel_index, column, train rep, val rep) for one dataset.

    The scaler is fit on the blocks that are neither the val block nor the test
    block, matching `source_data.load_series`, so a distance measured here is on
    the same units a run would train in. It is applied per channel, since that is
    what the study does — one channel is one univariate series.
    """
    T = args.seq_len + args.pred_len
    for ci, col in enumerate(cols):
        raw = df[col].to_numpy(dtype=np.float64)
        n = len(raw)
        blocks = block_geometry(n, args.n_blocks)
        if blocks[0][1] - blocks[0][0] < T:
            return
        tr_a, tr_b = resolve_span(args._train_sel, args.n_blocks, 'train')
        va_a, va_b = resolve_span(args._val_sel, args.n_blocks, 'val')
        fit_idx = [i for i in range(len(blocks))
                   if i not in set(range(va_a, va_b)) | {args.n_blocks - 1}]
        fit = np.concatenate([raw[blocks[i][0]:blocks[i][1]] for i in fit_idx])
        mu, sd = fit.mean(), fit.std()
        v = (raw - mu) / (sd if sd > 1e-12 else 1.0)

        Wt = windows(v, [blocks[i] for i in range(tr_a, tr_b)],
                     args.seq_len, args.pred_len, args.pool, rng)
        Wv = windows(v, [blocks[i] for i in range(va_a, va_b)],
                     args.seq_len, args.pred_len, args.pool, rng)
        if Wt is None or Wv is None:
            continue
        yield ci, col, fn(Wt[:, :, None]), fn(Wv[:, :, None])


def build_args():
    p = argparse.ArgumentParser(
        description='train->test and val->test distance for every channel')
    p.add_argument('--test', type=str, default='ETTh1:2:9:10',
                   metavar='DATASET:CHANNEL:START:END')
    p.add_argument('--train_blocks', type=str, default='0:8')
    p.add_argument('--val_blocks', type=str, default='8:9')
    p.add_argument('--dataset_path', type=str, default='../local_data')
    p.add_argument('--datasets', type=str, nargs='+', default=None)
    p.add_argument('--max_channels', type=int, default=None,
                   help='Cap per dataset, evenly spaced over its channels. Use it '
                        'for a first look; leave it off for the full catalogue.')
    p.add_argument('--out', type=str, default='scan.csv')
    p.add_argument('--repr', type=str, default='revin', choices=list(REPS))
    p.add_argument('--metrics', type=str, nargs='+', default=['mmd2', 'energy'],
                   choices=['mmd2', 'energy', 'swd'])
    p.add_argument('--pool', type=int, default=300,
                   help='Windows per channel. Cost is O(N * pool^2).')
    p.add_argument('--n_proj', type=int, default=128)
    p.add_argument('--n_blocks', type=int, default=10)
    p.add_argument('--seq_len', type=int, default=96)
    p.add_argument('--pred_len', type=int, default=96)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def main():
    args = build_args()
    args._train_sel = parse_sel(f'x:0:{args.train_blocks}', 'train')
    args._val_sel = parse_sel(f'x:0:{args.val_blocks}', 'val')
    rng = np.random.default_rng(args.seed)
    fn = REPS[args.repr]

    # --- the test block, once ------------------------------------------------
    tsel = parse_sel(args.test, 'test')
    tpath = os.path.join(args.dataset_path, f'{tsel.data}.csv')
    if not os.path.exists(tpath):
        raise SystemExit(f'{tpath} not found')
    tdf = pd.read_csv(tpath)
    tdate = 'date' if 'date' in tdf.columns else tdf.columns[0]
    tcols = [c for c in tdf.columns if c != tdate]
    tcol = tcols[int(tsel.channel)] if str(tsel.channel).lstrip('-').isdigit() \
        else tsel.channel
    traw = tdf[tcol].to_numpy(dtype=np.float64)
    tblocks = block_geometry(len(traw), args.n_blocks)
    ta, tb = resolve_span(tsel, args.n_blocks, 'test')
    va_a, va_b = resolve_span(args._val_sel, args.n_blocks, 'val')
    fit_idx = [i for i in range(len(tblocks))
               if i not in set(range(ta, tb)) | set(range(va_a, va_b))]
    fit = np.concatenate([traw[tblocks[i][0]:tblocks[i][1]] for i in fit_idx])
    tv = (traw - fit.mean()) / (fit.std() if fit.std() > 1e-12 else 1.0)
    Wtest = windows(tv, [tblocks[i] for i in range(ta, tb)],
                    args.seq_len, args.pred_len, args.pool, rng)
    if Wtest is None:
        raise SystemExit('the test range yields no windows')
    R_test = fn(Wtest[:, :, None])
    print(f'test  {tsel.data}:{tsel.channel}({tcol})  blocks {ta}:{tb}  '
          f'{len(Wtest)} windows', flush=True)

    files = series_files(args.dataset_path, args.datasets)
    if not files:
        raise SystemExit(f'no series in {args.dataset_path}')

    # --- one bandwidth for the whole scan ------------------------------------
    # Sampled from a few channels of every dataset rather than from all of them,
    # because gamma only has to set the scale; drawing it from the full
    # catalogue would double the cost of the scan to move it by a few percent.
    probe = [R_test]
    for name, path in files:
        df = pd.read_csv(path, nrows=None)
        date = 'date' if 'date' in df.columns else df.columns[0]
        cols = [c for c in df.columns if c != date][:3]
        for _, _, Rt, _ in channel_reps(df, date, cols, args, rng, fn):
            probe.append(Rt[:50])
        del df
    P = np.concatenate(probe)
    P = P[rng.choice(len(P), min(len(P), 2000), replace=False)]
    from measure_split_distance import _pd2
    med = np.median(_pd2(P, P))
    gamma = 1.0 / max(med, 1e-12)
    print(f'shared gamma {gamma:.6g}  (median heuristic over {len(P)} windows)',
          flush=True)

    # --- the scan ------------------------------------------------------------
    rows, t0 = [], time.time()
    for name, path in files:
        df = pd.read_csv(path)
        date = 'date' if 'date' in df.columns else df.columns[0]
        cols = [c for c in df.columns if c != date]
        if args.max_channels and len(cols) > args.max_channels:
            idx = (np.arange(args.max_channels) * len(cols)
                   // args.max_channels).astype(int)
            cols = [cols[i] for i in idx]
        else:
            idx = range(len(cols))
        n0 = len(rows)
        for ci, col, Rt, Rv in channel_reps(df, date, cols, args, rng, fn):
            row = dict(dataset=name, channel=int(list(idx)[ci]), column=str(col))
            for k, v in distances(Rt, R_test, gamma, args.metrics,
                                  args.n_proj, rng).items():
                row[f'train_{k}'] = v
            for k, v in distances(Rv, R_test, gamma, args.metrics,
                                  args.n_proj, rng).items():
                row[f'val_{k}'] = v
            rows.append(row)
        print(f'  {name:<16} {len(rows) - n0:>6} channels   '
              f'[{time.time() - t0:6.1f}s]', flush=True)
        del df

    if not rows:
        raise SystemExit('no channel produced a window — check --n_blocks')
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(f'\nwrote {args.out}: {len(out)} channels x '
          f'{len(args.metrics)} metrics x 2 roles', flush=True)
    report(out, args)
    figure(out, args, os.path.splitext(args.out)[0] + '.png')


def report(out, args):
    m = args.metrics[0]
    tr, va = f'train_{m}', f'val_{m}'
    print(f'\n=== {m} to test {args.test} ({args.repr}) ===')
    print(f'{"":<18}{"min":>10}{"p25":>10}{"median":>10}{"p75":>10}{"max":>10}')
    for lab, col in ((f'train {args.train_blocks}', tr), (f'val {args.val_blocks}', va)):
        q = out[col].quantile([0, .25, .5, .75, 1]).to_numpy()
        print(f'{lab:<18}' + ''.join(f'{x:>10.5f}' for x in q))
    r = out[[tr, va]].corr(method='spearman').iloc[0, 1]
    print(f'\nSpearman(train→test, val→test) across channels = {r:.3f}')
    print('  Near 1 means a channel that is close to test as a corpus is also '
          'close as a val,\n  so the two study axes would be confounded — pick '
          'the val set from channels that\n  break the pattern, not from the '
          'same ranking.')
    print(f'\nclosest 10 as a TRAINING corpus:')
    for _, r_ in out.nsmallest(10, tr).iterrows():
        print(f'  {r_.dataset}:{r_.channel:<6} {r_[tr]:.5f}   (as val {r_[va]:.5f})')
    print(f'furthest 10 as a TRAINING corpus:')
    for _, r_ in out.nlargest(10, tr).iterrows():
        print(f'  {r_.dataset}:{r_.channel:<6} {r_[tr]:.5f}   (as val {r_[va]:.5f})')
    print(f'\nclosest 10 as a VAL block:')
    for _, r_ in out.nsmallest(10, va).iterrows():
        print(f'  {r_.dataset}:{r_.channel:<6} {r_[va]:.5f}   (as train {r_[tr]:.5f})')


def figure(out, args, path):
    m = args.metrics[0]
    tr, va = f'train_{m}', f'val_{m}'
    ds = sorted(out.dataset.unique())
    cmap = plt.get_cmap('tab20')
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout='constrained')

    ax = axes[0]
    for i, d in enumerate(ds):
        s = out[out.dataset == d]
        ax.scatter(s[tr], s[va], s=14, alpha=0.65, color=cmap(i % 20), label=d)
    lim = [min(out[tr].min(), out[va].min()), max(out[tr].max(), out[va].max())]
    ax.plot(lim, lim, ls='--', lw=1.0, color='#333333')
    ax.set_xlabel(f'train {args.train_blocks} → test  ({m})')
    ax.set_ylabel(f'val {args.val_blocks} → test  ({m})')
    ax.set_title('every channel in both roles\n(dashed = equal; below it = better '
                 'as a val than as a corpus)', fontsize=9)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6, ncol=2, loc='best')

    for ax, col, lab in ((axes[1], tr, f'train {args.train_blocks} → test'),
                         (axes[2], va, f'val {args.val_blocks} → test')):
        for i, d in enumerate(ds):
            s = out[out.dataset == d][col]
            ax.scatter(np.full(len(s), i), s, s=12, alpha=0.6, color=cmap(i % 20))
        ax.set_xticks(range(len(ds)))
        ax.set_xticklabels(ds, rotation=45, ha='right', fontsize=7)
        ax.set_title(lab, fontsize=10)
        ax.grid(axis='y', alpha=0.25)
    axes[1].set_ylabel(m)

    fig.suptitle(f'distance to test {args.test}   |   {len(out)} channels, '
                 f'{args.repr} windows', fontsize=11)
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}', flush=True)


if __name__ == '__main__':
    main()
