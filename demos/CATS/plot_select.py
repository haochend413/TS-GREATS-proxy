#!/usr/bin/env python3
"""Step 3 of the selection-corpus study: what each selector kept, and how far it is.

Reads `results.json` (run_select.py) and `select_gap.json` (select_gap.py) from
one output directory and writes four figures.

    01_corpus.png   the corpora themselves — every selected window laid end to
                    end, one row per method, with val and test on the same axis.
                    The plain look at what a selector's dataset *is*.
    02_gap.png      MMD^2(revin) from each corpus to val and to test, per epoch,
                    against the full-pool and val->test anchors. The result.
    03_plane.png    the same numbers as one point per (method, epoch) in the
                    (gap to val, gap to test) plane, which is where the question
                    "did moving toward val also move toward test?" is answered.
    04_loss.png     val and test MSE per epoch. Whether any of the above bought
                    a better model.

Reading 02_gap.png
------------------
The unbiased MMD^2 estimator goes *below zero* when two samples are genuinely
indistinguishable at this sample size — that is not a plotting bug, it is the
answer, so the zero line is always drawn. `baseline` is a uniform resampling of
the pool and should therefore sit on the full-pool anchor within its error bars;
where it does not, the gap between them is the sample-size effect, and no other
curve should be read as meaningful until it is larger than that.
"""

import os
import sys
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from select_data import load_corpus, corpus_path
from select_gap import study_from_results
from measure_split_distance import REPS

VAL_COLOR = '#4C72B0'
TEST_COLOR = '#55A868'
POOL_COLOR = '#999999'
NULL_COLOR = '#C44E52'

# Fixed per method so a method keeps its colour across all four figures and
# across studies — the curves are compared by eye between directories.
COLORS = {'baseline': '#8C8C8C', 'greats': '#DD8452', 'saga': '#4C72B0',
          'saga_negative': '#937860', 'saba_greats': '#C44E52',
          'full': '#333333'}


def color(method, i=0):
    return COLORS.get(method, plt.get_cmap('tab10')(i % 10))


def _stat(d, metric):
    return d[metric]['mean'], d[metric]['std']


# ---------------------------------------------------------------------------
# 01 — the corpora
# ---------------------------------------------------------------------------

def plot_corpus(res, gap, out_dir, bundle, args, path):
    """Every selected window laid end to end: the dataset as a signal.

    One row per (method, seed), plus val and test on the same y-axis for scale.
    Windows are drawn in the order they were recorded and separated by a faint
    rule, so the row reads as "sample, sample, sample" rather than as a series —
    which is what these corpora are. Time within a window is real; the order
    *between* windows is not, and the rules are there to say so.

    The y-axis is the study's own scaled units (`--corpus_repr raw`, the
    default), because that is the data. `revin` instead shows what the backbone
    sees, with each window's level and scale divided out — the space every
    distance in 02_gap.png is measured in.
    """
    seq_len = res['config']['seq_len']
    fn = REPS[args.corpus_repr] if args.corpus_repr != 'raw' else None

    rows = []
    for r in res['runs']:
        p = os.path.join(out_dir, r['corpus'])
        if not os.path.exists(p):
            continue
        c = load_corpus(p)
        eps = sorted(c['windows'])
        if not eps:
            continue
        ep = eps[-1] if args.corpus_epoch in (None, 'last') else \
            (eps[0] if args.corpus_epoch == 'first' else int(args.corpus_epoch))
        if ep not in c['windows']:
            continue
        lab = f'{r["method"]}  seed {r["seed"]}  epoch {ep}'
        rows.append((lab, c['windows'][ep], color(r['method'], len(rows)),
                     c['counts'].get(ep, len(c['windows'][ep]))))

    W_val = bundle.val_ds.window_array(on='xy', pool=args.n_windows)
    W_test = bundle.test_ds.window_array(on='xy', pool=args.n_windows)
    rows.append((f'val  {res["val"]["label"]}', W_val, VAL_COLOR, len(bundle.val_ds)))
    rows.append((f'test {res["test"]["label"]}', W_test, TEST_COLOR, len(bundle.test_ds)))

    T = rows[0][1].shape[1]
    n = args.n_windows
    fig, axes = plt.subplots(len(rows), 1, figsize=(16, 1.35 * len(rows)),
                             squeeze=False, sharex=True, sharey=True,
                             layout='constrained')
    for (lab, W, c, total), ax in zip(rows, axes[:, 0]):
        W = np.asarray(W, dtype=np.float64)
        if fn is not None:
            W = fn(W).reshape(len(W), T, -1)
        take = W[:n, :, 0]
        y = take.reshape(-1)
        ax.plot(np.arange(len(y)), y, lw=0.5, color=c)
        for k in range(1, len(take)):
            ax.axvline(k * T, color='#FFFFFF', lw=0.9, zorder=3)
            ax.axvline(k * T, color='#DDDDDD', lw=0.4, zorder=2)
        ax.set_ylabel(lab, fontsize=7, rotation=0, ha='right', va='center')
        ax.tick_params(labelsize=7)
        ax.margins(x=0)
        ax.text(0.002, 0.93, f'{total:,} windows in this corpus; '
                             f'first {len(take)} drawn',
                transform=ax.transAxes, ha='left', va='top', fontsize=6.5,
                color='#666666')
    axes[-1, 0].set_xlabel(f'concatenated windows  ({T} steps each: '
                           f'{seq_len} input + {T - seq_len} horizon)')
    v, t = res['val'], res['test']
    fig.suptitle(f'the selected corpora, window by window   [{args.corpus_repr}]   '
                 f'|   pool {res["arm"]} {res["budget"]:,}w   '
                 f'val {v["data"]}:{v["column"]} {v["label"]}   '
                 f'test {t["data"]}:{t["column"]} {t["label"]}', fontsize=10)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f'  -> {path}', flush=True)


# ---------------------------------------------------------------------------
# 02 — the gap
# ---------------------------------------------------------------------------

def plot_gap(gap, args, path):
    """Distance from each epoch's corpus to val and to test, with the anchors."""
    d = gap['distances'][args.gap_repr]
    metric = args.gap_metric
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=args.share_y,
                             layout='constrained')

    for ax, target in zip(axes, ('to_val', 'to_test')):
        for i, run in enumerate(d['runs']):
            pe = run['per_epoch']
            if not pe:
                continue
            x = [p['epoch'] for p in pe]
            m = np.array([_stat(p[target], metric)[0] for p in pe])
            e = np.array([_stat(p[target], metric)[1] for p in pe])
            c = color(run['method'], i)
            lab = run['method'] + (f' s{run["seed"]}' if len(gap['seeds']) > 1 else '')
            ax.plot(x, m, '-o', ms=3.5, lw=1.4, color=c, label=lab)
            ax.fill_between(x, m - e, m + e, color=c, alpha=0.18, lw=0)

        anchor = 'pool_to_val' if target == 'to_val' else 'pool_to_test'
        am, ae = _stat(d['anchors'][anchor], metric)
        ax.axhline(am, ls='--', lw=1.3, color=POOL_COLOR)
        ax.axhspan(am - ae, am + ae, color=POOL_COLOR, alpha=0.15, lw=0)
        ax.text(0.995, am, ' full pool (no selection)', transform=ax.get_yaxis_transform(),
                ha='right', va='bottom', fontsize=7.5, color='#555555')

        nm, ne = _stat(d['anchors']['val_to_test'], metric)
        ax.axhline(nm, ls=':', lw=1.3, color=NULL_COLOR)
        ax.text(0.995, nm, ' val → test', transform=ax.get_yaxis_transform(),
                ha='right', va='bottom', fontsize=7.5, color=NULL_COLOR)

        # The unbiased estimator is negative for indistinguishable samples, so
        # the zero line has to be visible or a dip below it reads as an error.
        ax.axhline(0, color='#333333', lw=0.8, alpha=0.6)
        ax.set_xlabel('epoch')
        ax.set_title(f'selected corpus → {"val" if target == "to_val" else "test"}',
                     fontsize=11)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(f'{metric}  [{args.gap_repr}]')
    axes[0].legend(fontsize=8, title='method')
    v, t = gap['val'], gap['test']
    fig.suptitle(f'does selection move the training distribution toward the target?'
                 f'   |   val {v["data"]}:{v["column"]} {v["label"]}   '
                 f'test {t["data"]}:{t["column"]} {t["label"]}   '
                 f'(lower = closer)', fontsize=11)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f'  -> {path}', flush=True)


# ---------------------------------------------------------------------------
# 03 — the plane
# ---------------------------------------------------------------------------

def plot_plane(gap, args, path):
    """(gap to val, gap to test) per epoch — where the real question is settled.

    A selector optimises against val, so a corpus moving left is expected and
    proves nothing on its own. The claim worth making is that it also moves
    *down*. The diagonal is drawn because a point on it moved equally toward
    both, and the full-pool anchor is drawn as the origin every trajectory
    starts from.
    """
    d = gap['distances'][args.gap_repr]
    metric = args.gap_metric
    fig, ax = plt.subplots(figsize=(7.2, 6.4), layout='constrained')

    for i, run in enumerate(d['runs']):
        pe = run['per_epoch']
        if not pe:
            continue
        xs = [_stat(p['to_val'], metric)[0] for p in pe]
        ys = [_stat(p['to_test'], metric)[0] for p in pe]
        c = color(run['method'], i)
        lab = run['method'] + (f' s{run["seed"]}' if len(gap['seeds']) > 1 else '')
        ax.plot(xs, ys, '-', lw=1.0, color=c, alpha=0.55)
        # Size encodes the epoch, so a trajectory's direction in time is legible
        # without a second axis or a colourbar.
        ax.scatter(xs, ys, s=np.linspace(14, 70, len(xs)), color=c,
                   edgecolor='white', linewidth=0.5, label=lab, zorder=3)
        if run.get('union'):
            ax.scatter([_stat(run['union']['to_val'], metric)[0]],
                       [_stat(run['union']['to_test'], metric)[0]],
                       marker='*', s=230, color=c, edgecolor='#333333',
                       linewidth=0.7, zorder=4)

    pv = _stat(d['anchors']['pool_to_val'], metric)[0]
    pt = _stat(d['anchors']['pool_to_test'], metric)[0]
    ax.scatter([pv], [pt], marker='X', s=150, color=POOL_COLOR,
               edgecolor='#333333', linewidth=0.7, zorder=5, label='full pool')
    ax.axvline(pv, ls='--', lw=0.9, color=POOL_COLOR, alpha=0.7)
    ax.axhline(pt, ls='--', lw=0.9, color=POOL_COLOR, alpha=0.7)

    lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([lo, hi], [lo, hi], ls=':', lw=1.0, color='#999999')
    ax.set_xlabel(f'{metric} to val  [{args.gap_repr}]   (what selection optimises)')
    ax.set_ylabel(f'{metric} to test  [{args.gap_repr}]   (what it is judged on)')
    ax.set_title('point size = epoch;  star = the run\'s whole corpus;\n'
                 'below-and-left of X = selection moved the corpus toward the target',
                 fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f'  -> {path}', flush=True)


# ---------------------------------------------------------------------------
# 04 — the losses
# ---------------------------------------------------------------------------

def plot_loss(res, args, path):
    """val and test MSE per epoch — did any of it produce a better model?"""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), layout='constrained')
    for ax, tag in zip(axes, ('val', 'test')):
        for i, r in enumerate(res['runs']):
            rows = [e for e in r['epochs'] if f'{tag}_{args.metric}' in e]
            if not rows:
                continue
            c = color(r['method'], i)
            lab = r['method'] + (f' s{r["seed"]}'
                                 if len({x['seed'] for x in res['runs']}) > 1 else '')
            ax.plot([e['epoch'] for e in rows],
                    [e[f'{tag}_{args.metric}'] for e in rows],
                    '-o', ms=3, lw=1.3, color=c, label=lab)
            sel = r['summary'].get('selected_epoch')
            if tag == 'test' and sel is not None:
                y = next((e[f'test_{args.metric}'] for e in rows
                          if e['epoch'] == sel), None)
                if y is not None:
                    ax.scatter([sel], [y], marker='v', s=60, color=c,
                               edgecolor='#333333', linewidth=0.6, zorder=4)
        ax.set_xlabel('epoch')
        ax.set_title(f'{tag} {args.metric}'
                     + ('   (▼ = epoch val selected)' if tag == 'test' else ''),
                     fontsize=11)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel(args.metric)
    axes[0].legend(fontsize=8)
    fig.suptitle('model quality per epoch', fontsize=11)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f'  -> {path}', flush=True)


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------

def table(res, gap, args):
    d = gap['distances'][args.gap_repr]
    metric = args.gap_metric
    by = {(r['method'], r['seed']): r for r in d['runs']}

    pv = _stat(d['anchors']['pool_to_val'], metric)[0]
    pt = _stat(d['anchors']['pool_to_test'], metric)[0]
    nv = _stat(d['anchors']['val_to_test'], metric)[0]
    print(f'\n{args.gap_metric} [{args.gap_repr}]   anchors:  full pool→val '
          f'{pv:+.5f}   full pool→test {pt:+.5f}   val→test {nv:+.5f}')
    print(f'{"method":<12} {"seed":>4} {"kept/ep":>9} {"corpus→val":>12} '
          f'{"Δ vs pool":>10} {"corpus→test":>13} {"Δ vs pool":>10} '
          f'{"test " + args.metric:>11} {"@ep":>4}')
    print('-' * 92)
    for r in res['runs']:
        g = by.get((r['method'], r['seed']))
        if g is None or not g.get('union'):
            continue
        uv = _stat(g['union']['to_val'], metric)[0]
        ut = _stat(g['union']['to_test'], metric)[0]
        kept = r['selection']['selected_per_epoch']
        mean_kept = int(np.mean(list(kept.values()))) if kept else 0
        s = r['summary']
        print(f'{r["method"]:<12} {r["seed"]:>4} {mean_kept:>9,} '
              f'{uv:>+12.5f} {uv - pv:>+10.5f} {ut:>+13.5f} {ut - pt:>+10.5f} '
              f'{s.get("selected_test_" + args.metric, float("nan")):>11.5f} '
              f'{s.get("selected_epoch", 0):>4}')
    print('\nΔ vs pool < 0 means the selected corpus is closer to that block than '
          'the unselected pool is.\nRead `baseline` first: it is a uniform '
          'resampling, so its Δ is the sample-size floor.')


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(description='Figures for the selection-corpus study')
    p.add_argument('--dir', type=str, required=True)
    p.add_argument('--dataset_path', type=str, default=None,
                   help='Override only if the data has moved since the sweep.')
    p.add_argument('--gap_repr', type=str, default='revin',
                   help='Which representation 02/03 read. Must be one measured.')
    p.add_argument('--gap_metric', type=str, default='mmd2',
                   choices=['mmd2', 'energy', 'swd', 'auc'])
    p.add_argument('--metric', type=str, default='mse', choices=['mse', 'mae'])
    p.add_argument('--corpus_repr', type=str, default='raw', choices=list(REPS),
                   help='01_corpus.png in the data\'s scaled units (`raw`) or in '
                        'the space the distances are measured in (`revin`).')
    p.add_argument('--corpus_epoch', type=str, default='last',
                   help='Which epoch 01_corpus.png draws: last | first | N.')
    p.add_argument('--n_windows', type=int, default=120,
                   help='Windows drawn per row in 01_corpus.png.')
    p.add_argument('--share_y', action='store_true',
                   help='One y-axis for both panels of 02_gap.png. Off by default: '
                        'the val and test distances usually differ in scale and '
                        'sharing flattens whichever is smaller.')
    p.add_argument('--no_corpus', action='store_true',
                   help='Skip 01_corpus.png, which is the one that needs the data.')
    return p.parse_args()


def main():
    args = build_args()
    res_path = os.path.join(args.dir, 'results.json')
    gap_path = os.path.join(args.dir, 'select_gap.json')
    for p in (res_path, gap_path):
        if not os.path.exists(p):
            raise SystemExit(f'{p} not found — run '
                             f'{"run_select.py" if p == res_path else "select_gap.py"}'
                             ' first')
    with open(res_path) as f:
        res = json.load(f)
    with open(gap_path) as f:
        gap = json.load(f)

    if args.gap_repr not in gap['distances']:
        raise SystemExit(f'--gap_repr {args.gap_repr} was not measured; '
                         f'select_gap.json has {list(gap["distances"])}')

    if not args.no_corpus:
        bundle = study_from_results(res, args.dataset_path)
        plot_corpus(res, gap, args.dir, bundle, args,
                    os.path.join(args.dir, '01_corpus.png'))
    plot_gap(gap, args, os.path.join(args.dir, '02_gap.png'))
    plot_plane(gap, args, os.path.join(args.dir, '03_plane.png'))
    plot_loss(res, args, os.path.join(args.dir, '04_loss.png'))
    table(res, gap, args)


if __name__ == '__main__':
    main()
