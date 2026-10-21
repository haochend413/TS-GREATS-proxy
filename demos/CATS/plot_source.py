#!/usr/bin/env python3
"""Step 3 of the training-source ablation: figures and the table.

Reads `gap.json` (source_gap.py) and `results.json` (run_source.py) from one
directory and puts the two on the same axes: distribution distance from a
training source to the target on x, test loss on the target on y. The target is
one fixed (dataset, channel, block) for test; val is a *set* of them, and the
sweep is training sources x vals.

Every figure below is about one val, so with several of them the whole set is
drawn once per val into `val_<name>/`, and one further figure at the top level
compares the vals against each other:

    07_val_choice.png  test loss per validation block, one line per source, with
                       each val's measured distance to test above it. The figure
                       a one-corpus/many-vals study exists to produce: does the
                       val that *looks* closest to test also *behave* closest —
                       i.e. pick the epoch that is actually best on test?

    03_ablation.png    test metric per arm, arms ordered by their distance to
                       test, with the in-domain arm and the val→test null marked.
                       The headline figure: read left to right, it is "how much
                       does the loss grow as the training corpus moves away".
    04_correlation.png the same numbers as a scatter, one panel per method, with
                       Spearman and Pearson. Spearman is the one to quote — the
                       claim is monotone, not linear.
    05_curves.png      test loss per epoch, one line per arm. Separates "this
                       source trains to a worse place" from "this source trains
                       more slowly".
    06_vs_indomain.png every source's test metric as a delta from the in-domain
                       source — the test series' own other blocks — per method.
                       The transfer question stated plainly: how much do you lose
                       by training elsewhere, and how much of that does selection
                       give back.

How the val axis is handled
---------------------------
`view(gap, res, val)` narrows both files to one val — its runs, its `to_val`
distances, its `null_val_test` — and hands back a pair that looks exactly like a
single-val study. Every figure function below then stays as it was, and there is
one place, rather than six, where a val filter could be forgotten.

Which summary to read
---------------------
`--summary selected` (the default) is the honest number: the test metric at the
epoch the fixed val block chose. `final` drops model selection, `oracle` is the
unachievable best epoch — quote `selected`, and use the other two to explain a
surprise.

Usage
-----
    python plot_source.py --dir ./ablation/src_ETTh1_chOT_val7_test9
    python plot_source.py --dir ./ablation/... --metric mae --summary final
    python plot_source.py --dir ./ablation/... --val ETTh1:OT:5:6   # just one
"""

import os
import re
import sys
import json
import argparse
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODEL_DIR)

from plot_ablation import correlations

PALETTE = {'baseline': '#4C72B0', 'greats': '#C44E52', 'saba_greats': '#55A868',
           'saga': '#8172B2', 'full': '#937860'}
NULL_COLOR = '#C44E52'


# Plot order for the arms, matching run_ablation.METHODS: the controls first,
# then the guided ones. Spelled out rather than imported so this stays a
# torch-free script; anything not listed is appended instead of dropped, which is
# what the old hardcoded triple did to `saga` the moment it became runnable here.
METHOD_ORDER = ('baseline', 'full', 'greats', 'saga', 'saba_greats')


def order_methods(present):
    """The methods in `present`, in plot order, keeping any unknown name."""
    present = set(present)
    known = [m for m in METHOD_ORDER if m in present]
    return known + sorted(present - set(known))


def color(method, i=0):
    return PALETTE.get(method, plt.get_cmap('tab10')(i % 10))


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load(dirpath):
    gap_path = os.path.join(dirpath, 'gap.json')
    res_path = os.path.join(dirpath, 'results.json')
    for p in (gap_path, res_path):
        if not os.path.exists(p):
            raise SystemExit(f'{p} not found — run source_gap.py and run_source.py '
                             'into the same --out_dir first.')
    with open(gap_path) as f:
        gap = json.load(f)
    with open(res_path) as f:
        res = json.load(f)
    # The two files must describe the same corpora and the same target blocks, or
    # the x and y axes of every figure below are about different things — a
    # mismatch that produces a perfectly plausible-looking plot, so it is an
    # error, not a warning.
    problems = []
    for tag in ('val', 'test'):
        a, b = gap[tag], res[tag]
        for key in ('data', 'channel', 'start', 'end', 'span'):
            if a.get(key) != b.get(key):
                problems.append(
                    f"{tag} selector: gap={a['data']}:{a['channel']} {a['label']}"
                    f"{tuple(a['span'])}  results={b['data']}:{b['channel']} "
                    f"{b['label']}{tuple(b['span'])}")
                break
    if gap['budget'] != res['budget']:
        problems.append(f"budget: gap={gap['budget']}  results={res['budget']}")
    for key in ('seq_len', 'pred_len', 'context', 'overlap', 'budget_mode',
                'n_blocks'):
        a, b = gap['config'].get(key), res['config'].get(key)
        if a != b:
            problems.append(f'{key}: gap={a}  results={b}')
    only_res = [a for a in res['arms'] if a not in gap['arms']]
    if only_res:
        problems.append(f'arms trained but never measured: {only_res}')
    # The val axis has to match too, and by name: a run recorded under a val the
    # gap file never measured has no x coordinate, and two files that merely
    # happen to have the same *number* of vals would silently pair them up in
    # study order and mislabel every point.
    gv, rv = gap.get('vals') or [gap['val'].get('name')], \
        res.get('vals') or [res['val'].get('name')]
    only_res = [v for v in rv if v not in gv]
    if only_res:
        problems.append(f'vals trained but never measured: {only_res}')
    for v in [v for v in rv if v in gv and v in (res.get('val_info') or {})
              and v in (gap.get('val_info') or {})]:
        a, b = gap['val_info'][v], res['val_info'][v]
        if [a.get(k) for k in ('data', 'channel', 'start', 'end')] != \
                [b.get(k) for k in ('data', 'channel', 'start', 'end')]:
            problems.append(
                f"val {v!r}: gap={a['data']}:{a['channel']} {a['label']}  "
                f"results={b['data']}:{b['channel']} {b['label']}")
    if problems:
        raise SystemExit(
            'gap.json and results.json were built on different studies:\n  '
            + '\n  '.join(problems)
            + '\nRe-run both from the same --train/--train_config and geometry.')
    return gap, res


def val_names(res):
    """The vals a results.json covers, in study order.

    An older file has no val axis at all; everything in it was run against the
    one val it names, so that is the single val it reports.
    """
    return res.get('vals') or [res['val'].get('name') or 'val']


def val_label(res, val):
    """How a val is named on an axis: its block label, or its own name."""
    info = (res.get('val_info') or {}).get(val)
    if not info:
        return val
    return info['label'] if info['data'] == res['test']['data'] else \
        f'{info["data"]}:{info["column"]} {info["label"]}'


def view(gap, res, val):
    """(gap, res) narrowed to one val — a single-val study, as far as anything
    downstream can tell.

    Shallow copies: the per-arm `to_test` distances and `arm_info` are shared
    with the originals and never mutated, only the val-dependent entries are
    swapped. That is what lets every figure below stay val-agnostic.
    """
    names = val_names(res)
    if val not in names:
        raise SystemExit(f'no val {val!r} in {res.get("vals", "this study")}')
    if len(names) == 1:
        return gap, res

    r = dict(res)
    r['runs'] = [x for x in res['runs'] if x.get('val') == val]
    r['val'] = (res.get('val_info') or {}).get(val, res['val'])

    g = dict(gap)
    g['val'] = (gap.get('val_info') or {}).get(val, gap['val'])
    g['distances'] = {}
    for rep, d in gap['distances'].items():
        d2 = dict(d)
        if 'to_vals' in d:
            d2['to_val'] = d['to_vals'][val]
        if 'null_val_test_by_val' in d:
            d2['null_val_test'] = d['null_val_test_by_val'][val]
        g['distances'][rep] = d2
    return g, r


def arm_order(gap, arms, repr_name, metric):
    """Sources sorted by distance to test — the x-axis of every figure here."""
    x = gap_series(gap, arms, repr_name, metric)
    return [arms[i] for i in np.argsort(x)]


def gap_series(gap, arms, repr_name, metric, to='test'):
    """Distance to test (or val) per arm, in the order `arms` gives."""
    if repr_name not in gap['distances']:
        raise SystemExit(f'gap.json has no `{repr_name}` representation; '
                         f'have {list(gap["distances"])}')
    d = gap['distances'][repr_name][f'to_{to}']
    if metric not in d[0]:
        raise SystemExit(f'gap.json has no `{metric}` distance; have {list(d[0])}')
    idx = {a: i for i, a in enumerate(gap['arms'])}
    return np.array([d[idx[a]][metric]['mean'] if a in idx else np.nan
                     for a in arms])


def gap_null(gap, repr_name, metric):
    """val -> test: the distance one series shows across two adjacent blocks.

    No change of dataset at all, so it is the floor any cross-source distance is
    read against. An arm near it is, distributionally, in-domain data.
    """
    return float(gap['distances'][repr_name]['null_val_test'][metric]['mean'])


def indomain_arm(res):
    """The source that *is* the test series — the reference, or None.

    Its pool is the test series' other blocks, which is what the guiding-set
    ablation trains on, so it is directly comparable to that study as well as
    being the number every foreign source has to beat.
    """
    key = (res['test']['data'], res['test']['channel'])
    for info in res['arm_info']:
        if all((s['data'], s['channel']) == key for s in info['sources']):
            return info['name']
    return None


def result_table(res, key):
    """{method: {arm: [value per seed]}} for one summary key."""
    out = defaultdict(lambda: defaultdict(list))
    for r in res['runs']:
        v = r['summary'].get(key)
        if v is not None:
            out[r['method']][r['arm']].append(v)
    return {m: dict(d) for m, d in out.items()}


def mean_std(table, method, arms):
    """Per-arm mean and std over seeds; NaN where a run is missing.

    Missing has to arrive as NaN and flow through to a blank on the plot — an
    incomplete sweep must not be able to read as a complete one, and must not
    crash the whole figure either.
    """
    d = table.get(method, {})
    m = np.array([np.mean(d[a]) if a in d else np.nan for a in arms])
    s = np.array([np.std(d[a]) if a in d else np.nan for a in arms])
    return m, s


def epoch_curves(res, method, metric, tag='test'):
    """{arm: (epochs, metric per epoch averaged over seeds)}."""
    acc = defaultdict(list)
    for r in res['runs']:
        if r['method'] != method:
            continue
        e = [row['epoch'] for row in r['epochs']]
        v = [row.get(f'{tag}_{metric}') for row in r['epochs']]
        if e and all(x is not None for x in v):
            acc[r['arm']].append((np.array(e), np.array(v, dtype=float)))
    out = {}
    for a, runs in acc.items():
        n = min(len(e) for e, _ in runs)
        out[a] = (runs[0][0][:n], np.mean([v[:n] for _, v in runs], axis=0))
    return out


def report_gaps(res, table, arms, key):
    """Say out loud what is missing, before any number gets interpreted."""
    problems = []
    for m in sorted({r['method'] for r in res['runs']}):
        have = set(table.get(m, {}))
        missing = [a for a in arms if a not in have]
        if missing:
            problems.append(f'  {m:<12} no `{key}` for arms {missing}'
                            + ('  (no method has any — check the --summary/--metric '
                               'you asked for)' if not have else ''))
    counts = {}
    for r in res['runs']:
        n = r.get('summary', {}).get('epochs')
        if n:
            counts.setdefault(n, []).append(f"{r['method']}:{r['arm']}:{r['seed']}")
    if len(counts) > 1:
        worst = min(counts)
        problems.append(
            '  runs did not all train the same number of epochs: '
            + ', '.join(f'{n} epochs x{len(v)}' for n, v in sorted(counts.items()))
            + f'\n               the {len(counts[worst])} short run(s) '
              f'({", ".join(counts[worst][:4])}{"..." if len(counts[worst]) > 4 else ""}) '
              'are not comparable to the rest')
    if problems:
        print('\nINCOMPLETE — the figures below are drawn on what exists:')
        print('\n'.join(problems))
    return not problems


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _label(res, arm):
    """A source label carrying what it is made of, for the tick marks."""
    for info in res['arm_info']:
        if info['name'] == arm:
            if len(info['sources']) == 1 and arm.startswith(info['sources'][0]['data']):
                return arm
            return arm + '  (' + '+'.join(f'{s["data"]}:{s["column"]}'
                                          for s in info['sources']) + ')'
    return arm


def fig_ablation(gap, res, args, path):
    """Test metric per source, ordered by distance to test.

    Two stacked panels on one x axis: the measured distance on top, the loss it
    is supposed to predict underneath. Ordered by distance rather than by name,
    so a monotone relationship is visible as a slope rather than having to be
    computed.
    """
    arms = arm_order(gap, res['arms'], args.gap_repr, args.gap_metric)
    x = np.arange(len(arms))
    g = gap_series(gap, arms, args.gap_repr, args.gap_metric)
    null = gap_null(gap, args.gap_repr, args.gap_metric)
    dom = indomain_arm(res)
    key = f'{args.summary}_test_{args.metric}'
    table = result_table(res, key)
    methods = order_methods(table)

    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(max(8, 1.1 * len(arms) + 3), 7.2), sharex=True,
        height_ratios=[1, 1.6], layout='constrained')

    ax0.plot(x, g, marker='o', ms=6, lw=1.6, color='#1a1a1a')
    ax0.axhline(null, ls='--', lw=1.3, color=NULL_COLOR,
                label=f'val→test null = {null:.4f}')
    ax0.set_ylabel(f'{args.gap_metric} to test\n({args.gap_repr})')
    ax0.legend(fontsize=8, loc='upper left')
    ax0.grid(alpha=0.25)

    for i, m in enumerate(methods):
        mu, sd = mean_std(table, m, arms)
        ax1.errorbar(x, mu, yerr=sd, marker='o', ms=6, lw=1.7, capsize=3,
                     color=color(m, i), label=m)
    if dom in arms:
        for ax in (ax0, ax1):
            ax.axvline(arms.index(dom), color='#888888', lw=1.2, ls=':', zorder=0)
        ax1.text(arms.index(dom), ax1.get_ylim()[1], ' in-domain', fontsize=8,
                 va='top', color='#555555')
        for i, m in enumerate(methods):
            mu, _ = mean_std(table, m, arms)
            ref = mu[arms.index(dom)]
            if np.isfinite(ref):
                ax1.axhline(ref, ls=':', lw=1.0, color=color(m, i), alpha=0.6)
    ax1.set_ylabel(f'{args.summary} test {args.metric}')
    ax1.set_xticks(x)
    ax1.set_xticklabels([_label(res, a) for a in arms], rotation=30,
                        ha='right', fontsize=8)
    ax1.legend(fontsize=9, title='dotted = in-domain level')
    ax1.grid(alpha=0.25)
    v, t = res['val'], res['test']
    fig.suptitle(f'training source ablation — test {t["data"]}:{t["column"]} '
                 f'{t["label"]}, val {v["data"]}:{v["column"]} {v["label"]}'
                 f'   |   {res["budget"]:,} windows per source\n'
                 f'sources ordered by distance to test', fontsize=11)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f'  -> {path}', flush=True)


def fig_correlation(gap, res, args, path):
    """Does the distance predict the loss? One panel per method."""
    arms = res['arms']
    g = gap_series(gap, arms, args.gap_repr, args.gap_metric)
    key = f'{args.summary}_test_{args.metric}'
    table = result_table(res, key)
    methods = order_methods(table)
    dom = indomain_arm(res)

    # Constrained layout, not tight_layout(): with a suptitle pushed outside the
    # figure and bbox_inches='tight', tight_layout() can resolve an axes height of
    # NaN when the y data is near-degenerate — every epoch the same loss to five
    # decimals, which is exactly what a converged run looks like — and the save
    # then dies with "cannot convert float NaN to integer".
    fig, axes = plt.subplots(1, len(methods), figsize=(4.4 * len(methods), 4.0),
                             squeeze=False, layout='constrained')
    for i, (ax, m) in enumerate(zip(axes[0], methods)):
        mu, sd = mean_std(table, m, arms)
        ax.errorbar(g, mu, yerr=sd, fmt='o', ms=7, capsize=3, color=color(m, i))
        for a, xx, yy in zip(arms, g, mu):
            if np.isfinite(xx) and np.isfinite(yy):
                ax.annotate(a, (xx, yy), fontsize=7, xytext=(4, 4),
                            textcoords='offset points',
                            fontweight='bold' if a == dom else 'normal')
        ok = np.isfinite(g) & np.isfinite(mu)
        if ok.sum() >= 2:
            b = np.polyfit(g[ok], mu[ok], 1)
            xs = np.linspace(np.nanmin(g), np.nanmax(g), 50)
            ax.plot(xs, np.polyval(b, xs), lw=1.2, ls='--', color='#888888')
        rho, p, r = correlations(g, mu)
        ax.set_title(f'{m}\nSpearman ρ={rho:.2f} (p={p:.3f})   Pearson r={r:.2f}',
                     fontsize=10)
        ax.set_xlabel(f'{args.gap_metric} to test ({args.gap_repr})')
        ax.grid(alpha=0.25)
    axes[0][0].set_ylabel(f'{args.summary} test {args.metric}')
    fig.suptitle('training-corpus distance vs test loss  '
                 '(up-and-to-the-right = distance predicts the loss)')
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}', flush=True)


def fig_curves(gap, res, args, path):
    """Test loss per epoch, one line per source, one panel per method.

    Separates "this source trains to a worse place" from "this source trains more
    slowly" — the second is a schedule problem, not a data problem, and only the
    curves tell them apart. The marker is the epoch val selected.
    """
    arms = arm_order(gap, res['arms'], args.gap_repr, args.gap_metric)
    methods = sorted({r['method'] for r in res['runs']})
    sel = {(r['method'], r['arm']): r['summary'].get('selected_epoch')
           for r in res['runs']}
    cmap = plt.get_cmap('viridis')
    # Constrained layout, not tight_layout(): with a suptitle pushed outside the
    # figure and bbox_inches='tight', tight_layout() can resolve an axes height of
    # NaN when the y data is near-degenerate — every epoch the same loss to five
    # decimals, which is exactly what a converged run looks like — and the save
    # then dies with "cannot convert float NaN to integer".
    fig, axes = plt.subplots(1, len(methods), figsize=(5.0 * len(methods), 4.2),
                             squeeze=False, sharey=True, layout='constrained')
    for ax, m in zip(axes[0], methods):
        curves = epoch_curves(res, m, args.metric)
        for j, a in enumerate(arms):
            if a not in curves:
                continue
            e, v = curves[a]
            c = cmap(j / max(1, len(arms) - 1))
            ax.plot(e, v, lw=1.6, color=c, label=a)
            ep = sel.get((m, a))
            if ep and ep in set(e.tolist()):
                ax.plot([ep], [v[list(e).index(ep)]], marker='o', ms=6, color=c)
        ax.set_title(m)
        ax.set_xlabel('epoch')
        ax.grid(alpha=0.25)
    axes[0][0].set_ylabel(f'test {args.metric}')
    axes[0][-1].legend(fontsize=7, title='source (dark = closest to test)',
                       loc='upper right')
    fig.suptitle('test loss per epoch  (marker = the epoch val selected)')
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}', flush=True)


def fig_vs_indomain(gap, res, args, path):
    """Every source as a delta from the in-domain source: the transfer cost.

    Positive = worse than training on the target's own history. The bar is what
    you pay for using foreign data; the difference between the methods on one
    arm is how much of that selection gives back.
    """
    dom = indomain_arm(res)
    if dom is None:
        print('  (skipping 06_vs_indomain.png: no source is the test series)')
        return
    arms = [a for a in arm_order(gap, res['arms'], args.gap_repr, args.gap_metric)
            if a != dom]
    if not arms:
        print('  (skipping 06_vs_indomain.png: only the in-domain source was run)')
        return
    key = f'{args.summary}_test_{args.metric}'
    table = result_table(res, key)
    methods = order_methods(table)

    fig, ax = plt.subplots(figsize=(max(7, 1.0 * len(arms) + 3), 4.6),
                           layout='constrained')
    x = np.arange(len(arms))
    w = 0.8 / max(1, len(methods))
    for i, m in enumerate(methods):
        mu, sd = mean_std(table, m, arms)
        ref = np.mean(table.get(m, {}).get(dom, [np.nan]))
        d = 100.0 * (mu - ref) / ref if np.isfinite(ref) and ref else mu * np.nan
        ax.bar(x + (i - (len(methods) - 1) / 2) * w, d, width=w * 0.9,
               yerr=100.0 * sd / ref if np.isfinite(ref) and ref else None,
               color=color(m, i), alpha=0.9, label=m, error_kw=dict(lw=0.8))
    ax.axhline(0, color='#333333', lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([_label(res, a) for a in arms], rotation=30, ha='right',
                       fontsize=8)
    ax.set_ylabel(f'{args.summary} test {args.metric}\n% worse than in-domain')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.25)
    ax.set_title(f'cost of training elsewhere  (in-domain source = {dom}, 0%)')
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f'  -> {path}', flush=True)


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------

def print_table(gap, res, args):
    arms = arm_order(gap, res['arms'], args.gap_repr, args.gap_metric)
    g = gap_series(gap, arms, args.gap_repr, args.gap_metric)
    gv = gap_series(gap, arms, args.gap_repr, args.gap_metric, to='val')
    null = gap_null(gap, args.gap_repr, args.gap_metric)
    dom = indomain_arm(res)
    key = f'{args.summary}_test_{args.metric}'
    table = result_table(res, key)
    methods = order_methods(table)
    report_gaps(res, table, arms, key)

    v, t = res['val'], res['test']
    print(f'\nval  {v["data"]}:{v["column"]} {v["label"]} of {res["n_blocks"]} blocks'
          f'  span{tuple(v["span"])}  {v["n_windows"]:,}w')
    print(f'test {t["data"]}:{t["column"]} {t["label"]} of {res["n_blocks"]} blocks'
          f'  span{tuple(t["span"])}  {t["n_windows"]:,}w'
          f'   |   {res["budget"]:,} training windows per source')
    print(f'gap = {args.gap_metric} on `{args.gap_repr}` windows   y = {key}')
    closest = np.nanmin(g)
    print(f'val→test gap = {null:.4f}   '
          + ('(below every training source — model selection is not the '
             'bottleneck)' if null <= closest else
             f'(ABOVE the closest source, {closest:.4f} — val is a worse proxy for '
             'test than the training data is, so `selected` is noisy for a reason '
             'unrelated to the corpus)') + '\n')
    head = f'{"train source":<28}{"gap→test":>10}{"gap→val":>9}'
    for m in methods:
        head += f'{m:>16}'
    print(head)
    print('-' * len(head))
    for i, a in enumerate(arms):
        row = f'{a + (" *" if a == dom else ""):<28}{g[i]:>10.4f}{gv[i]:>9.4f}'
        for m in methods:
            mu, sd = mean_std(table, m, [a])
            row += (f'{mu[0]:>11.5f}±{sd[0]:.3f}' if np.isfinite(mu[0])
                    else f'{"—":>16}')
        print(row)
    print('-' * len(head))
    for m in methods:
        mu, _ = mean_std(table, m, arms)
        rho, p, r = correlations(g, mu)
        line = f'{m:<28}Spearman ρ={rho:>6.3f} (p={p:.3f})   Pearson r={r:>6.3f}'
        if dom in arms:
            ref = mu[arms.index(dom)]
            best = np.nanmin(np.where(np.array(arms) == dom, np.nan, mu)) \
                if len(arms) > 1 else np.nan
            if np.isfinite(ref) and np.isfinite(best):
                line += ('   best foreign source is '
                         f'{100 * (best - ref) / ref:+.2f}% vs in-domain')
        print(line)
    if dom:
        print(f'\n* {dom} is the in-domain source — the test series itself, with '
              f'val {v["label"]} and test {t["label"]} held out of its pool.')


def val_gap_series(gap, vals, repr_name, metric):
    """Each val's own distance to test, in the order `vals` gives."""
    d = gap['distances'][repr_name]
    by_val = d.get('null_val_test_by_val')
    if by_val is None:
        by_val = {(gap['val'].get('name') or 'val'): d['null_val_test']}
    return np.array([by_val[v][metric]['mean'] if v in by_val else np.nan
                     for v in vals], dtype=float)


def shared_model_methods(res):
    """Methods whose runs across the vals came from one model per source.

    `baseline` and `full` never read a val block while training, so the sweep
    trains them once per source and lets every val score those checkpoints. Their
    variation down the val axis is therefore *epoch selection alone* — a strictly
    smaller effect than the guided arms', which retrained per val. Saying so is
    what stops the two being read as the same measurement.
    """
    out = {}
    for r in res['runs']:
        out.setdefault(r['method'], set()).add(r.get('val_mode', 'retrain'))
    return {m for m, modes in out.items() if modes == {'score'}}


def val_table(res, key):
    """{(method, arm): {val: [value per seed]}} for one summary key."""
    out = defaultdict(lambda: defaultdict(list))
    for r in res['runs']:
        v = r['summary'].get(key)
        if v is not None:
            out[(r['method'], r['arm'])][r.get('val')].append(v)
    return out


def fig_val_choice(gap, res, args, path):
    """Test loss per validation block — the figure a many-val study exists for.

    Top: how far each candidate val is from test, distributionally. Bottom, one
    panel per method: the test metric the sweep actually got when that val was
    the one picking the epoch, one line per training source.

    The two rows answer different halves of the same question and are worth
    reading against each other. The top row is available *before* any training —
    it is a distance between two blocks of data — so if its minimum is also the
    bottom row's minimum, the cheap measurement is enough to choose a validation
    set. Where they disagree, the distance is not capturing what makes a val a
    good epoch-picker, and only the sweep can tell you which block to use.
    """
    vals = val_names(res)
    x = np.arange(len(vals))
    g = val_gap_series(gap, vals, args.gap_repr, args.gap_metric)
    key = f'{args.summary}_test_{args.metric}'
    table = val_table(res, key)
    methods = order_methods({k[0] for k in table})
    shared = shared_model_methods(res)
    if not methods:
        print(f'  (no `{key}` in any run — skipping {os.path.basename(path)})')
        return

    # The gap row is redrawn in every column rather than spanning them, so each
    # method's losses sit directly under the distances they are read against. A
    # single spanning panel would put the two rows on different x scales the
    # moment there is more than one method, which is exactly when the comparison
    # matters.
    fig, axes = plt.subplots(
        2, len(methods), sharex='col', squeeze=False,
        figsize=(max(6.5, 0.75 * len(vals) + 3.4) * len(methods), 7.0),
        height_ratios=[1, 1.7], layout='constrained')

    for i, m in enumerate(methods):
        ax0, ax = axes[0, i], axes[1, i]
        ax0.plot(x, g, marker='o', ms=6, lw=1.6, color='#1a1a1a')
        if np.isfinite(g).any():
            k = int(np.nanargmin(g))
            ax0.plot([x[k]], [g[k]], marker='*', ms=16, color=NULL_COLOR, zorder=5,
                     label=f'closest to test: {val_label(res, vals[k])}')
            if i == 0:
                ax0.legend(fontsize=8, loc='upper left')
        ax0.grid(alpha=0.25)

        arms = [k[1] for k in table if k[0] == m]
        for j, arm in enumerate(arms):
            d = table[(m, arm)]
            mu = np.array([np.mean(d[v]) if d.get(v) else np.nan for v in vals])
            sd = np.array([np.std(d[v]) if d.get(v) else np.nan for v in vals])
            c = color(m, i) if len(arms) == 1 else plt.get_cmap('tab10')(j % 10)
            ax.errorbar(x, mu, yerr=sd, marker='o', ms=5, lw=1.6, capsize=3,
                        color=c, label=_label(res, arm))
            if np.isfinite(mu).any():
                b = int(np.nanargmin(mu))
                ax.plot([x[b]], [mu[b]], marker='*', ms=14, color=c, zorder=5)
        ax0.set_title(f'{m}   (star = best val)'
                      + ('\none model per source — spread is epoch choice only'
                         if m in shared else
                         '\nretrained per val — spread is corpus + epoch choice'),
                      fontsize=9)
        ax.set_xticks(x)
        ax.set_xlim(-0.5, len(vals) - 0.5)
        ax.set_xticklabels([val_label(res, v) for v in vals], rotation=45,
                           ha='right', fontsize=8)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[0, 0].set_ylabel(f'val→test {args.gap_metric}\n({args.gap_repr})')
    axes[1, 0].set_ylabel(f'{args.summary} test {args.metric}')

    t = res['test']
    fig.suptitle(f'which validation block should pick the epoch?   test '
                 f'{t["data"]}:{t["column"]} {t["label"]}   |   '
                 f'{res["budget"]:,} windows per source\n'
                 f'top: distance from each val to test   bottom: the test '
                 f'{args.metric} that val actually produced', fontsize=10)
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}', flush=True)


def print_val_table(gap, res, args):
    """Per source: which val the distance picks, which val the sweep picks, and
    whether the two agree across the whole set."""
    vals = val_names(res)
    g = val_gap_series(gap, vals, args.gap_repr, args.gap_metric)
    key = f'{args.summary}_test_{args.metric}'
    table = val_table(res, key)
    t = res['test']

    print(f'\n=== validation-block comparison — {len(vals)} vals, test '
          f'{t["data"]}:{t["column"]} {t["label"]} ===')
    print(f'gap = {args.gap_metric} on `{args.gap_repr}` windows   y = {key}')
    head = f'{"val":<22}{"gap→test":>10}'
    keys = sorted(table)
    for m, arm in keys:
        head += f'  {m + ":" + arm:>24}'
    print(head)
    print('-' * len(head))
    cols = {}
    for m, arm in keys:
        d = table[(m, arm)]
        cols[(m, arm)] = np.array([np.mean(d[v]) if d.get(v) else np.nan
                                   for v in vals])
    for i, v in enumerate(vals):
        row = f'{val_label(res, v):<22}{g[i]:>10.4f}'
        for k in keys:
            row += (f'  {cols[k][i]:>24.5f}' if np.isfinite(cols[k][i])
                    else f'  {"—":>24}')
        print(row)
    print('-' * len(head))
    if np.isfinite(g).any():
        print(f'closest val by distance : {val_label(res, vals[int(np.nanargmin(g))])}')
    shared = shared_model_methods(res)
    if shared:
        print(f'note: {sorted(shared)} trained one model per source and scored it '
              'with every val, so their spread down this column is the epoch '
              'choice only — the guided arms retrained per val and theirs is '
              'epoch choice plus a different selected corpus.')
    for k in keys:
        mu = cols[k]
        if not np.isfinite(mu).any():
            continue
        best = val_label(res, vals[int(np.nanargmin(mu))])
        rho, pv, r = correlations(g, mu)
        # Does the cheap measurement predict the expensive one? A positive rho
        # means a val further from test really did pick a worse epoch, which is
        # the claim that would let anyone skip this sweep next time.
        print(f'{k[0] + ":" + k[1]:<28} best val = {best:<16} '
              f'gap vs loss across vals: Spearman ρ={rho:>6.3f} (p={pv:.3f})'
              f'   Pearson r={r:>6.3f}')
    spread = {k: (np.nanmax(v) - np.nanmin(v)) for k, v in cols.items()
              if np.isfinite(v).any()}
    if spread:
        worst = max(spread, key=spread.get)
        print(f'\nchoosing the val is worth up to {spread[worst]:.5f} '
              f'{args.metric} ({worst[0]}:{worst[1]}) — the spread between the '
              'best and worst validation block, on the same training corpus.')


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(description='Plot the training-source ablation')
    p.add_argument('--dir', type=str, required=True,
                   help='Directory holding gap.json and results.json.')
    p.add_argument('--metric', type=str, default='mse', choices=['mse', 'mae'])
    p.add_argument('--summary', type=str, default='selected',
                   choices=['selected', 'final', 'oracle'],
                   help='selected = test at the epoch val chose (the honest '
                        'number); final = last epoch; oracle = best epoch.')
    p.add_argument('--gap_repr', type=str, default='revin')
    p.add_argument('--gap_metric', type=str, default='mmd2')
    p.add_argument('--val', type=str, nargs='+', default=None,
                   help='Which vals to draw the per-val figures for, by name. '
                        'Default: all of them. 07_val_choice.png always compares '
                        'the whole set, since that is the figure it is.')
    return p.parse_args()


def _val_dir(base, res, val, many):
    """Where one val's figures go: the study directory itself when there is only
    one, a `val_<name>/` subdirectory when there are several."""
    if not many:
        return base
    info = (res.get('val_info') or {}).get(val) or {}
    tag = f'{info["data"]}_ch{info["channel"]}_{info["label"]}' if info else val
    d = os.path.join(base, 'val_' + re.sub(r'[^A-Za-z0-9._-]+', '-', tag).strip('-'))
    os.makedirs(d, exist_ok=True)
    return d


def main():
    args = build_args()
    gap, res = load(args.dir)
    vals = val_names(res)
    many = len(vals) > 1
    want = args.val if args.val is not None else vals
    unknown = [v for v in want if v not in vals]
    if unknown:
        raise SystemExit(f'--val {unknown}: not in this study; have {vals}')

    # The cross-val figure first: in a many-val study it is the answer, and the
    # per-val sets below are the working underneath it.
    if many:
        print_val_table(gap, res, args)
        print()
        fig_val_choice(gap, res, args,
                       os.path.join(args.dir, '07_val_choice.png'))
        print()

    for val in want:
        g, r = view(gap, res, val)
        if not r['runs']:
            print(f'val {val}: no runs recorded — skipping')
            continue
        d = _val_dir(args.dir, res, val, many)
        if many:
            print(f'\n=== val {val_label(res, val)} ({val}) -> {d} ===')
        print_table(g, r, args)
        print()
        fig_ablation(g, r, args, os.path.join(d, '03_ablation.png'))
        fig_correlation(g, r, args, os.path.join(d, '04_correlation.png'))
        fig_curves(g, r, args, os.path.join(d, '05_curves.png'))
        fig_vs_indomain(g, r, args, os.path.join(d, '06_vs_indomain.png'))


if __name__ == '__main__':
    main()
