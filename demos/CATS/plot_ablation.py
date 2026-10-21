#!/usr/bin/env python3
"""Step 3 of the guiding-set ablation: does the gap predict the test loss?

Reads `gap.json` (block-to-test distribution distance, from `ablation_gap.py`)
and `results.json` (test loss per guiding block, from `run_ablation.py`) out of
one directory and puts them on the same axes.

Three figures
-------------
    03_ablation.png     One row per method. Left: test metric against guiding
                        block k, with the measured gap drawn behind it — if
                        guidance quality is what matters, the two lines move
                        together. Middle: the same data as a scatter of gap
                        against test metric, with the fit and its rank
                        correlation, which is the actual claim. Right: the
                        per-epoch test curve of every split, coloured by gap,
                        so a block that is merely slower to converge does not
                        get read as a block that trains a worse model.

    04_correlation.png  Every (representation, distance) pair against the test
                        metric, as a Spearman heatmap per method. `ablation_gap`
                        measures twelve variants of "distance"; this is the
                        panel that says which of them, if any, is worth using as
                        a proxy for downstream performance.

    05_summary.png      selected / final / oracle side by side per block.
                        `selected` and `oracle` diverging means the guiding
                        block failed as an early-stopping signal rather than as
                        a selection signal — a different problem with a
                        different fix.

Rank correlation, not Pearson, is the headline: the hypothesis is monotone
("further from test is worse"), the gap's units are arbitrary, and nine points
make a linear fit easy to bend with one outlier. Pearson is printed alongside.

Usage
-----
    python plot_ablation.py --dir ./ablation/ETTh1_ch6
    python plot_ablation.py --dir ./ablation/ETTh1_ch6 --metric mae \
        --summary oracle --gap_repr stats --gap_metric energy
"""

import sys
import os
import json
import argparse
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODEL_DIR)

METHOD_COLOR = {'baseline': '#8C8C8C', 'greats': '#4C72B0', 'saba_greats': '#C44E52'}
GAP_COLOR = '#DD8452'
TRAIN_GAP_COLOR = '#8172B3'
BLOCK_CMAP = plt.get_cmap('viridis')


# ---------------------------------------------------------------------------
# Loading and reshaping
# ---------------------------------------------------------------------------

def load(dirpath):
    gap_path = os.path.join(dirpath, 'gap.json')
    res_path = os.path.join(dirpath, 'results.json')
    for p in (gap_path, res_path):
        if not os.path.exists(p):
            raise SystemExit(f'{p} not found — run ablation_gap.py and '
                             'run_ablation.py into the same --out_dir first.')
    with open(gap_path) as f:
        gap = json.load(f)
    with open(res_path) as f:
        res = json.load(f)
    # The two files must describe the same windows or the x and y axes of every
    # plot below are about different things — a mismatch that produces a
    # perfectly plausible-looking figure, so it is an error, not a warning.
    problems = []
    if gap['blocks'] != res['blocks'] or gap['test'] != res['test']:
        problems.append(f'block borders: gap has {len(gap["blocks"])} blocks ending '
                        f'{gap["test"]}, results has {len(res["blocks"])} ending '
                        f'{res["test"]}')
    for key in ('seq_len', 'pred_len', 'context'):
        a, b = gap['config'].get(key), res['config'].get(key)
        if a != b:
            problems.append(f'{key}: gap={a}  results={b}')
    if problems:
        raise SystemExit(
            'gap.json and results.json were built on different geometry:\n  '
            + '\n  '.join(problems)
            + '\nRe-run both with the same --channel/--n_splits/--seq_len/--pred_len'
              '/--context.')
    return gap, res


def _chan(res):
    cols = res['columns']
    return cols[0] if len(cols) == 1 else f'{len(cols)} channels'


def gap_null(gap, repr_name, metric):
    """The adjacent-block null: the distance two neighbouring blocks show without
    crossing any regime boundary. The floor any gap should be judged against."""
    return float(gap['distances'][repr_name]['null_adjacent'][metric]['mean'])


def gap_train_series(gap, repr_name, metric):
    """Distance to test of the TRAINING set used when block k is held out.

    Holding out block k changes two things at once, and this is the second one:
    the other eight blocks become the training data, so a run that gives up a
    test-like block trains on a less test-like corpus. The effect runs opposite
    to the guidance effect, which is why it has to be on the same axes rather
    than argued about.

    Returns None for a gap.json written before this was measured, or with
    --no_train_gap. Pooling eight blocks makes a much broader distribution than
    one block, and breadth alone shrinks MMD, so these are comparable across k
    but not against the single-block gaps.
    """
    d = gap['distances'].get(repr_name, {})
    rows = d.get('train_blocks')
    if not rows:
        return None
    if metric not in rows[0]:
        return None
    return np.array([r[metric]['mean'] for r in rows])


def gap_series(gap, repr_name, metric):
    """The per-block distance to test, as a plain array."""
    if repr_name not in gap['distances']:
        raise SystemExit(f'gap.json has no `{repr_name}` representation; '
                         f'have {list(gap["distances"])}')
    blocks = gap['distances'][repr_name]['blocks']
    if metric not in blocks[0]:
        raise SystemExit(f'gap.json has no `{metric}` distance; have {list(blocks[0])}')
    return np.array([b[metric]['mean'] for b in blocks])


def result_table(res, key):
    """{method: {split: [value per seed]}} for one summary key."""
    out = defaultdict(lambda: defaultdict(list))
    for r in res['runs']:
        v = r['summary'].get(key)
        if v is not None:
            out[r['method']][r['split']].append(v)
    return {m: dict(sorted(d.items())) for m, d in out.items()}


def mean_std(table, method, ks):
    """Per-split mean and std over seeds; NaN where a run is missing.

    `table.get` rather than `table[...]`: a method can have runs in results.json
    and still be absent here, because a run that died before writing a
    checkpoint has an empty `summary`. Missing has to arrive as NaN and flow
    through to a blank on the plot — an incomplete sweep must not be able to
    read as a complete one, and must not crash the whole figure either.
    """
    d = table.get(method, {})
    m = np.array([np.mean(d[k]) if k in d else np.nan for k in ks])
    s = np.array([np.std(d[k]) if k in d else np.nan for k in ks])
    return m, s


def epoch_curves(res, method, metric):
    """{split: (epochs, test metric per epoch averaged over seeds)}."""
    acc = defaultdict(list)
    for r in res['runs']:
        if r['method'] != method:
            continue
        e = [row['epoch'] for row in r['epochs']]
        v = [row.get(f'test_{metric}') for row in r['epochs']]
        if e and all(x is not None for x in v):
            acc[r['split']].append((np.array(e), np.array(v, dtype=float)))
    out = {}
    for k, runs in acc.items():
        n = min(len(e) for e, _ in runs)
        out[k] = (runs[0][0][:n], np.mean([v[:n] for _, v in runs], axis=0))
    return dict(sorted(out.items()))


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------

def report_gaps(res, table, ks, key):
    """Say out loud what is missing, before any number gets interpreted.

    A sweep that half-finished still produces a full-looking figure: the blocks
    that trained are plotted, the ones that did not are simply absent, and
    nothing on the page says so. Worse, a run killed at epoch 3 of 15 gets
    summarised over its 3 epochs and silently compared against 15-epoch runs.
    Both are printed here rather than left to be noticed.
    """
    ran = sorted({r['method'] for r in res['runs']})
    problems = []
    for m in ran:
        have = set(table.get(m, {}))
        missing = [k for k in ks if k not in have]
        if missing:
            problems.append(f'  {m:<12} no `{key}` for splits {missing}'
                            + ('  (no method has any — check the --summary/--metric '
                               'you asked for)' if not have else ''))
    counts = {}
    for r in res['runs']:
        n = r.get('summary', {}).get('epochs')
        if n:
            counts.setdefault(n, []).append(f"{r['method']}:{r['split']}:{r['seed']}")
    if len(counts) > 1:
        worst = min(counts)
        problems.append(
            f'  runs did not all train the same number of epochs: '
            + ', '.join(f'{n} epochs x{len(v)}' for n, v in sorted(counts.items()))
            + f'\n               the {len(counts[worst])} short run(s) '
              f'({", ".join(counts[worst][:4])}{"..." if len(counts[worst]) > 4 else ""}) '
              'are not comparable to the rest')
    if problems:
        print('\nINCOMPLETE — the figures below are drawn on what exists:')
        print('\n'.join(problems))
    return not problems


def correlations(x, y):
    """(spearman, pearson), NaN-safe and quiet about degenerate input."""
    from scipy import stats
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return float('nan'), float('nan'), float('nan')
    rho, p = stats.spearmanr(x[ok], y[ok])
    r = stats.pearsonr(x[ok], y[ok])[0]
    return float(rho), float(p), float(r)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_ablation(gap, res, args, path):
    methods = [m for m in ('baseline', 'greats', 'saba_greats')
               if m in {r['method'] for r in res['runs']}]
    key = f'{args.summary}_test_{args.metric}'
    table = result_table(res, key)
    methods = [m for m in methods if m in table] or list(table)
    ks = list(range(len(gap['blocks'])))
    g = gap_series(gap, args.gap_repr, args.gap_metric)
    gt = gap_train_series(gap, args.gap_repr, args.gap_metric)
    gnorm = plt.Normalize(g.min(), g.max())

    fig, axes = plt.subplots(len(methods), 3, figsize=(15, 3.6 * len(methods)),
                             squeeze=False, layout='constrained')

    for row, method in enumerate(methods):
        c = METHOD_COLOR.get(method, '#333333')
        m, s = mean_std(table, method, ks)

        # --- left: test metric and gap against block index ------------------
        ax = axes[row][0]
        ax.errorbar(ks, m, yerr=s, marker='o', ms=6, lw=1.8, color=c, capsize=3,
                    zorder=3, label=f'test {args.metric} ({args.summary})')
        ax.set_ylabel(f'test {args.metric}', color=c)
        ax.tick_params(axis='y', labelcolor=c)
        ax.set_xlabel('guiding block k')
        ax.set_xticks(ks)
        ax.grid(alpha=0.25)
        axg = ax.twinx()
        axg.plot(ks, g, marker='s', ms=5, lw=1.4, ls='--', color=GAP_COLOR, zorder=2)
        if gt is not None:
            axg.plot(ks, gt, marker='^', ms=5, lw=1.4, ls=':', color=TRAIN_GAP_COLOR,
                     zorder=2)
        axg.set_ylabel(f'{args.gap_metric} to test ({args.gap_repr})', color=GAP_COLOR)
        axg.tick_params(axis='y', labelcolor=GAP_COLOR)
        axg.plot([], [], marker='s', ms=5, lw=1.4, ls='--', color=GAP_COLOR,
                 label='gap: guiding block -> test')
        if gt is not None:
            axg.plot([], [], marker='^', ms=5, lw=1.4, ls=':', color=TRAIN_GAP_COLOR,
                     label='gap: training set (8 blocks) -> test')
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = axg.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc='best', framealpha=0.9)
        ax.set_title(f'{method}: performance vs guiding block')

        # --- middle: the claim, as a scatter --------------------------------
        ax = axes[row][1]
        ax.scatter(g, m, c=[BLOCK_CMAP(gnorm(v)) for v in g], s=90,
                   edgecolor='#222222', lw=0.8, zorder=3)
        for k, (gx, my) in enumerate(zip(g, m)):
            if np.isfinite(my):
                ax.annotate(f'P{k}', (gx, my), textcoords='offset points',
                            xytext=(7, 5), fontsize=8)
        rho, p, r = correlations(g, m)
        ok = np.isfinite(g) & np.isfinite(m)
        if ok.sum() >= 2 and np.ptp(g[ok]) > 0:
            b = np.polyfit(g[ok], m[ok], 1)
            xs = np.linspace(g[ok].min(), g[ok].max(), 50)
            ax.plot(xs, np.polyval(b, xs), lw=1.2, ls='--', color='#666666', zorder=2)
        ax.set_xlabel(f'{args.gap_metric} to test ({args.gap_repr})')
        ax.set_ylabel(f'test {args.metric}')
        ax.set_title(f'Spearman rho={rho:.2f} (p={p:.3f})   Pearson r={r:.2f}')
        ax.ticklabel_format(axis='x', style='sci', scilimits=(-2, 3))
        ax.grid(alpha=0.25)

        # --- right: per-epoch curves, coloured by gap -----------------------
        ax = axes[row][2]
        curves = epoch_curves(res, method, args.metric)
        for k, (e, v) in curves.items():
            ax.plot(e, v, lw=1.5, color=BLOCK_CMAP(gnorm(g[k])), label=f'P{k}')
        ax.set_xlabel('epoch')
        ax.set_ylabel(f'test {args.metric}')
        ax.set_title('per-epoch test curve, coloured by gap')
        ax.grid(alpha=0.25)
        if curves:
            ax.legend(fontsize=7, ncol=2, title='guiding block')

    fig.suptitle(
        f'{res["dataset"]}  ch={_chan(res)}  —  leave-one-block-out guiding-set '
        f'ablation   ({args.summary} test {args.metric}, '
        f'{len(res["runs"]) // max(1, len(methods) * len(ks))} seed(s))',
        fontsize=13)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f'  -> {path}', flush=True)


def fig_correlation(gap, res, args, path):
    """Which distance actually predicts the test loss?"""
    key = f'{args.summary}_test_{args.metric}'
    table = result_table(res, key)
    methods = list(table)
    ks = list(range(len(gap['blocks'])))
    reps = list(gap['distances'])
    metrics = [m for m in ('mmd2', 'energy', 'swd', 'auc')
               if m in gap['distances'][reps[0]]['blocks'][0]]

    fig, axes = plt.subplots(1, len(methods), figsize=(4.0 * len(methods), 3.4),
                             squeeze=False, layout='constrained')
    for ax, method in zip(axes[0], methods):
        m, _ = mean_std(table, method, ks)
        M = np.full((len(reps), len(metrics)), np.nan)
        for i, rep in enumerate(reps):
            for j, met in enumerate(metrics):
                M[i, j] = correlations(gap_series(gap, rep, met), m)[0]
        im = ax.imshow(M, cmap='RdBu_r', vmin=-1, vmax=1)
        ax.set_xticks(range(len(metrics)), metrics, rotation=30, ha='right')
        ax.set_yticks(range(len(reps)), reps)
        for i in range(len(reps)):
            for j in range(len(metrics)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center',
                            fontsize=9,
                            color='white' if abs(M[i, j]) > 0.6 else '#222222')
        ax.set_title(method)
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.03,
                 label='Spearman rho (gap vs test loss)')
    fig.suptitle(f'{res["dataset"]}  ch={_chan(res)}  —  does the distance predict '
                 f'the {args.summary} test {args.metric}?  (+1 = further is worse)',
                 fontsize=12)
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}', flush=True)


def _paired_delta(table, base, method, ks):
    """method minus baseline, per split. **Negative = the guided arm won**, the
    same direction as every loss in this project — lower is better.

    Paired by seed index rather than differenced from the two means: both arms
    ran the same --seeds in the same order, so seed s of one lines up with seed s
    of the other, and pairing cancels the seed-to-seed variance that would
    otherwise swamp a difference this small.
    """
    m, sd = [], []
    for k in ks:
        a = table.get(base, {}).get(k)
        b = table.get(method, {}).get(k)
        if not a or not b:
            m.append(np.nan); sd.append(np.nan); continue
        n = min(len(a), len(b))
        d = np.array(b[:n]) - np.array(a[:n])
        m.append(float(d.mean())); sd.append(float(d.std()))
    return np.array(m), np.array(sd)


def fig_vs_baseline(gap, res, args, path):
    """Did guidance beat no guidance, and does the gap explain when?

    Four views of the same comparison, because each answers a different question
    and they are easy to confuse for one another:

      top-left      absolute test metric, one bar group per block, one bar per
                    strategy. The raw comparison, nothing derived.
      top-right     guided minus baseline, blocks ordered by gap. **Below zero is
                    a win** — same direction as the loss itself. Ordering by gap
                    means the bars should march upward if drift is what hurts.
      bottom-left   the two curves, blocks in time order: gap on one axis, the
                    guided-minus-baseline delta on the other. The claim reduced
                    to the shape of two lines — where the gap rises the delta
                    should rise with it.
      bottom-right  the same two quantities as a scatter, so the relationship
                    becomes a number and the zero crossing becomes a usable
                    rule: guide with a block only if its gap is below this.
    """
    key = f'{args.summary}_test_{args.metric}'
    table = result_table(res, key)
    known = [m for m in ('baseline', 'greats', 'saba_greats') if m in table]
    methods = known + [m for m in sorted(table) if m not in known]
    if not methods:
        raise SystemExit(f'results.json holds no runs with a `{key}` summary.')
    ks = list(range(len(gap['blocks'])))
    g = gap_series(gap, args.gap_repr, args.gap_metric)
    gt = gap_train_series(gap, args.gap_repr, args.gap_metric)
    null = gap_null(gap, args.gap_repr, args.gap_metric)
    order = list(np.argsort(g))
    xs = np.arange(len(ks))

    has_base = 'baseline' in table
    guided = [m for m in methods if m != 'baseline']
    full = has_base and bool(guided)

    if full:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout='constrained')
        ax_abs, ax_bar = axes[0]
        ax_line, ax_sc = axes[1]
    else:
        fig, ax_abs = plt.subplots(1, 1, figsize=(9, 5), layout='constrained')

    # --- top-left: absolute test metric, grouped by block -------------------
    w = 0.8 / len(methods)
    for j, m in enumerate(methods):
        mu, sd = mean_std(table, m, ks)
        ax_abs.bar(xs + (j - (len(methods) - 1) / 2) * w, mu[order], w,
                   yerr=sd[order], capsize=2, label=m,
                   color=METHOD_COLOR.get(m, f'C{j}'), edgecolor='#333333', lw=0.5)
    # Bars start at zero by default, which flattens differences of a few 1e-3
    # into invisibility. Clip to the data's own range instead.
    allmu = [mean_std(table, m, ks)[0] for m in methods]
    lo, hi = np.nanmin(allmu), np.nanmax(allmu)
    pad = 0.12 * (hi - lo) if hi > lo else 0.1 * abs(hi)
    ax_abs.set_ylim(max(0, lo - pad), hi + pad)
    ax_abs.set_xticks(xs, [f'P{k}' for k in order])
    ax_abs.set_xlabel('guiding block, ordered by gap  (closest to test -> furthest)')
    ax_abs.set_ylabel(f'{args.summary} test {args.metric}')
    ax_abs.set_title('every strategy, per guiding block')
    ax_abs.grid(alpha=0.25, axis='y')
    ax_abs.legend(fontsize=9)

    if not full:
        print('  (no `baseline` arm in results.json — drawing the absolute panel '
              'only; run `./ablation.sh train baseline` for the comparison)')
        fig.suptitle(f'{res["dataset"]}  ch={_chan(res)}', fontsize=12)
        fig.savefig(path, dpi=140)
        plt.close(fig)
        print(f'  -> {path}', flush=True)
        return

    deltas = {m: _paired_delta(table, 'baseline', m, ks) for m in guided}

    # --- top-right: guided - baseline, ordered by gap ----------------------
    w = 0.8 / len(guided)
    for j, m in enumerate(guided):
        d, sd = deltas[m]
        wins = int(np.nansum(d < 0))
        n_ok = int(np.sum(np.isfinite(d)))
        ax_bar.bar(xs + (j - (len(guided) - 1) / 2) * w, d[order], w,
                   yerr=sd[order], capsize=2,
                   label=f'{m}   wins {wins}/{n_ok}   mean {np.nanmean(d):+.5f}',
                   color=METHOD_COLOR.get(m, f'C{j}'), edgecolor='#333333', lw=0.5)
    ax_bar.axhline(0, color='#222222', lw=1.4)
    ax_bar.set_xticks(xs, [f'P{k}' for k in order])
    ax_bar.set_xlabel('guiding block, ordered by gap  (closest to test -> furthest)')
    ax_bar.set_ylabel(f'guided {args.metric}  -  baseline {args.metric}')
    ax_bar.set_title('below zero = this block was worth guiding with')
    ax_bar.grid(alpha=0.25, axis='y')
    ax_bar.legend(fontsize=9)

    # --- bottom-left: the two curves, blocks in time order -----------------
    ax_line.plot(xs, g, marker='s', ms=6, lw=1.6, ls='--', color=GAP_COLOR,
                 label='gap: guiding block -> test', zorder=3)
    if gt is not None:
        ax_line.plot(xs, gt, marker='^', ms=6, lw=1.6, ls=':', color=TRAIN_GAP_COLOR,
                     label='gap: training set (8 blocks) -> test', zorder=3)
    ax_line.axhline(null, lw=1.0, ls=':', color=GAP_COLOR, alpha=0.5)
    ax_line.set_ylabel(f'{args.gap_metric} to test ({args.gap_repr})', color=GAP_COLOR)
    ax_line.tick_params(axis='y', labelcolor=GAP_COLOR)
    ax_line.set_xticks(xs, [f'P{k}' for k in ks])
    ax_line.set_xlabel('guiding block')
    ax_line.grid(alpha=0.25)
    axd = ax_line.twinx()
    for j, m in enumerate(guided):
        d, sd = deltas[m]
        c = METHOD_COLOR.get(m, f'C{j}')
        lab = f'{m} - baseline   (rho vs guiding gap {correlations(g, d)[0]:+.2f}'
        lab += f', vs training gap {correlations(gt, d)[0]:+.2f})' if gt is not None else ')'
        axd.errorbar(xs, d, yerr=sd, marker='o', ms=6, lw=1.8, capsize=3, color=c,
                     zorder=4, label=lab)
    axd.axhline(0, color='#222222', lw=1.2, zorder=2)
    axd.set_ylabel(f'guided {args.metric}  -  baseline {args.metric}',
                   color=METHOD_COLOR.get(guided[0], 'C0'))
    axd.tick_params(axis='y', labelcolor=METHOD_COLOR.get(guided[0], 'C0'))
    h1, l1 = ax_line.get_legend_handles_labels()
    h2, l2 = axd.get_legend_handles_labels()
    ax_line.legend(h1 + h2, l1 + l2, fontsize=8, loc='best', framealpha=0.9)
    ax_line.set_title('gap and gain, block by block\n'
                      '(both lines rising together = guidance hurt by drift)')

    # --- bottom-right: the same, as a scatter ------------------------------
    for j, m in enumerate(guided):
        d, sd = deltas[m]
        c = METHOD_COLOR.get(m, f'C{j}')
        ok = np.isfinite(d) & np.isfinite(g)
        ax_sc.errorbar(g[ok], d[ok], yerr=sd[ok], ls='none', marker='o', ms=8,
                       capsize=3, color=c, mec='#222222', mew=0.8, zorder=3)
        rho, p, _ = correlations(g, d)
        lab = f'{m}   rho={rho:+.2f} (p={p:.3f})'
        if ok.sum() >= 2 and np.ptp(g[ok]) > 0:
            b_ = np.polyfit(g[ok], d[ok], 1)
            xf = np.linspace(g[ok].min(), g[ok].max(), 50)
            ax_sc.plot(xf, np.polyval(b_, xf), lw=1.4, ls='--', color=c, zorder=2)
            if abs(b_[0]) > 1e-12:
                x0 = -b_[1] / b_[0]
                inside = g[ok].min() <= x0 <= g[ok].max()
                lab += f'\n   break-even gap {x0:.4g}'
                lab += '' if inside else ' (extrapolated)'
                if inside:
                    ax_sc.axvline(x0, color=c, lw=1.0, alpha=0.5, zorder=1)
        ax_sc.plot([], [], marker='o', ls='--', color=c, label=lab)
    d0 = deltas[guided[0]][0]
    for k in ks:
        if np.isfinite(g[k]) and np.isfinite(d0[k]):
            ax_sc.annotate(f'P{k}', (g[k], d0[k]), textcoords='offset points',
                           xytext=(7, 5), fontsize=8)
    ax_sc.axhline(0, color='#222222', lw=1.4, zorder=2)
    ax_sc.axvline(null, color='#888888', lw=1.2, ls=':', zorder=1)
    ax_sc.annotate('adjacent-block null', (null, ax_sc.get_ylim()[1]),
                   textcoords='offset points', xytext=(4, -12), fontsize=8,
                   color='#666666', rotation=90, va='top')
    ax_sc.set_xlabel(f'{args.gap_metric} to test ({args.gap_repr})')
    ax_sc.set_ylabel(f'guided {args.metric}  -  baseline {args.metric}')
    ax_sc.set_title('gain vs gap — where does guidance stop paying?')
    ax_sc.ticklabel_format(axis='x', style='sci', scilimits=(-2, 3))
    ax_sc.grid(alpha=0.25)
    ax_sc.legend(fontsize=8, loc='best')

    fig.suptitle(f'{res["dataset"]}  ch={_chan(res)}  —  does guidance beat random '
                 f'selection, block by block?  ({args.summary} test {args.metric})',
                 fontsize=13)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f'  -> {path}', flush=True)


def fig_summary(gap, res, args, path):
    """selected vs final vs oracle, per block."""
    keys = [('selected', f'selected_test_{args.metric}'),
            ('final', f'final_test_{args.metric}'),
            ('oracle', f'oracle_test_{args.metric}')]
    tables = {name: result_table(res, k) for name, k in keys}
    methods = sorted({m for t in tables.values() for m in t})
    ks = list(range(len(gap['blocks'])))
    g = gap_series(gap, args.gap_repr, args.gap_metric)

    fig, axes = plt.subplots(1, len(methods), figsize=(4.6 * len(methods), 3.8),
                             squeeze=False, sharey=True, layout='constrained')
    styles = {'selected': ('-', 'o'), 'final': ('--', 's'), 'oracle': (':', '^')}
    order = np.argsort(g)
    for ax, method in zip(axes[0], methods):
        for name, _ in keys:
            if method not in tables[name]:
                continue
            m, s = mean_std(tables[name], method, ks)
            ls, mk = styles[name]
            rho = correlations(g, m)[0]
            ax.errorbar(np.arange(len(ks)), m[order], yerr=s[order], ls=ls, marker=mk,
                        ms=5, lw=1.5, capsize=3, label=f'{name}  (rho={rho:.2f})')
        ax.set_xticks(range(len(ks)), [f'P{k}' for k in order], fontsize=8)
        ax.set_xlabel('guiding block, ordered by gap  (closest to test -> furthest)')
        ax.set_title(method)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[0][0].set_ylabel(f'test {args.metric}')
    fig.suptitle(f'{res["dataset"]}  ch={_chan(res)}  —  model selection vs the '
                 f'oracle, blocks ordered by {args.gap_metric} ({args.gap_repr})',
                 fontsize=12)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f'  -> {path}', flush=True)


# ---------------------------------------------------------------------------
# Text summary
# ---------------------------------------------------------------------------

def print_table(gap, res, args):
    ks = list(range(len(gap['blocks'])))
    g = gap_series(gap, args.gap_repr, args.gap_metric)
    key = f'{args.summary}_test_{args.metric}'
    table = result_table(res, key)
    ran = sorted({r['method'] for r in res['runs']})
    methods = [m for m in ran if m in table]
    report_gaps(res, table, ks, key)
    if not methods:
        raise SystemExit(
            f'no run in results.json has a `{key}` summary. Every run either '
            'failed before its first checkpoint, or --summary/--metric names '
            'something that was never recorded.')

    head = (f'{"block":<7}{"span":<18}{args.gap_metric + "(" + args.gap_repr + ")":<20}'
            + ''.join(f'{m:<22}' for m in methods))
    print('\n' + head)
    print('-' * len(head))
    for k in ks:
        a, b = gap['blocks'][k]
        line = f'P{k:<6}[{a:>6},{b:>6})   {g[k]:<20.4f}'
        for m in methods:
            vals = table.get(m, {}).get(k)
            line += (f'{np.mean(vals):.5f} ±{np.std(vals):.5f}   ' if vals
                     else f'{"-":<22}')
        print(line)
    print('-' * len(head))
    print(f'{"corr":<7}{"":<18}{"Spearman rho / p":<20}', end='')
    for m in methods:
        rho, p, _ = correlations(g, mean_std(table, m, ks)[0])
        print(f'{rho:>+.2f} / {p:<14.3f}', end='')
    print(f'\n\n{args.summary} test {args.metric}; +rho = a guiding block further '
          'from test gives a worse model.')

    if 'baseline' in table and len(methods) > 1:
        print('\nvs baseline (negative = guidance beat random selection):')
        for m in methods:
            if m == 'baseline':
                continue
            d, _ = _paired_delta(table, 'baseline', m, ks)
            ok = np.isfinite(d)
            if not ok.any():
                continue
            wins = [f'P{k}' for k in ks if np.isfinite(d[k]) and d[k] < 0]
            print(f'  {m:<12} wins {len(wins)}/{ok.sum()} splits '
                  f'({", ".join(wins) if wins else "none"})   '
                  f'mean delta {np.nanmean(d):+.5f}')


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(
        description='Plot the guiding-set ablation: gap vs downstream test loss')
    p.add_argument('--dir', type=str, required=True,
                   help='Directory holding gap.json and results.json.')
    p.add_argument('--metric', type=str, default='mse', choices=['mse', 'mae'])
    p.add_argument('--summary', type=str, default='selected',
                   choices=['selected', 'final', 'oracle'],
                   help='Which test number per run: the epoch chosen by the guiding '
                        'loss, the last epoch, or the best epoch on test.')
    p.add_argument('--gap_repr', type=str, default='revin',
                   help='Representation the headline gap is read from.')
    p.add_argument('--gap_metric', type=str, default='mmd2',
                   help='Distance the headline gap is read from.')
    p.add_argument('--out_prefix', type=str, default=None,
                   help='Default: --dir. Figures are 03/04/05_*.png.')
    return p.parse_args()


def main():
    args = build_args()
    gap, res = load(args.dir)
    out = args.out_prefix or args.dir
    os.makedirs(out, exist_ok=True)
    print_table(gap, res, args)
    print()
    fig_ablation(gap, res, args, os.path.join(out, '03_ablation.png'))
    fig_correlation(gap, res, args, os.path.join(out, '04_correlation.png'))
    fig_summary(gap, res, args, os.path.join(out, '05_summary.png'))
    fig_vs_baseline(gap, res, args, os.path.join(out, '06_vs_baseline.png'))


if __name__ == '__main__':
    main()
