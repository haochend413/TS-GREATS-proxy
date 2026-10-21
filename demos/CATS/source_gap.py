#!/usr/bin/env python3
"""Step 1 of the training-source ablation: how far is each training pool from test?

For every training source in the study (`source_data.py`), measures the two-sample
distance between the windows that source actually trains on and the windows of
the fixed test block — and, separately, of every val block the study declares.
Those numbers are the x-axis of the whole ablation: `run_source.py` trains one
model per (source, val), and `plot_source.py` asks whether the distance predicts
the test loss.

    val   = [["ETTh1","OT","7:8"],     one selector shape for all three:
             ["ETTh1","OT","8:9"]]     [dataset, channel, "start:end"], a block
    test  = ["ETTh1", "OT", "9:10"]    range with start inclusive and end
    train = [["ETTh2", 3], ...]        exclusive

With several vals the val→test distance becomes a *series* — one number per val
— and that series is the answer to the question a many-val study asks: which
validation block is the best stand-in for test? 02b_val_test.png plots it.

What is compared
----------------
The *windows the training scripts consume*: same seq_len/pred_len, same
per-series scaler, same held-out blocks, same budget subsample. Not the raw
series — a distance on raw timesteps would answer a question no model is ever
asked — and not the full source either, since a source subsampled to the budget
is trained on exactly those windows.

Three representations (imported from `measure_split_distance.py`):

    raw    the scaled window flattened. Across datasets this is mostly a
           statement about each series' own standardisation, so read it last.
    revin  after per-window instance normalisation — what the backbone actually
           sees (`model.py:63-65`). **The one that matters here**: it is the
           shape of the dynamics, with level and scale divided out, which is the
           only thing that can transfer between electricity and ETTh1 at all.
    stats  interpretable per-window summaries (level, spread, trend, ACF,
           spectral bands). Low-dimensional, so the classifier test stays honest.

One bandwidth for all arms
--------------------------
Gamma is fixed once per representation from the pooled windows of every arm plus
val and test, because these numbers are *ranked against each other*; a per-pair
median-heuristic bandwidth would rescale each comparison by its own spread and
the ranking would then partly reflect bandwidth, not distance.

The two references you should compare against
---------------------------------------------
    val -> test    the two evaluated ranges. When they come from one series this
                   is drift produced by time simply passing, with no change of
                   dataset at all: the floor. It gets its own bar in 02_gap.png
                   and its own figure (02b_val_test.png), because it is also the
                   one number a single-val sweep cannot fix — if val is far from
                   test, the epoch val selects is not the epoch that is best on
                   test. A many-val study *can* fix it, which is the point of
                   running one: pick the val whose bar is lowest. 02_gap.png
                   anchors on the study's primary (first) val, since a single
                   reference line is what makes that figure readable.
    in-domain      the source drawn from the test series itself. Marked on every
                   plot: it is the number a foreign source has to beat.

Usage
-----
    python source_gap.py --val ETTh1:OT:7 --test ETTh1:OT:9 \
        --dataset_path ../local_data --train ETTh1:OT ETTh2:3 electricity:5 \
        --out_dir ./ablation/src_ETTh1_chOT_val7_test9

    # one corpus, every block of ETTh1:OT measured as a candidate val
    python source_gap.py --train ETTh2:OT --test ETTh1:OT:9:10 \
        --val ETTh1:OT:0 ETTh1:OT:1 ETTh1:OT:2 ETTh1:OT:3 ETTh1:OT:4 \
              ETTh1:OT:5 ETTh1:OT:6 ETTh1:OT:7 ETTh1:OT:8 \
        --dataset_path ../local_data

    python source_gap.py --train_config study.json --dataset_path ../local_data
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

from source_data import add_study_args, build_bundle, default_out_dir
from measure_split_distance import (
    REPS, mmd2, energy_distance, sliced_wasserstein, c2st_auc, _pd2,
)

VAL_COLOR = '#4C72B0'
TEST_COLOR = '#55A868'
POOL_COLOR = '#DDA15E'
NULL_COLOR = '#C44E52'


# ---------------------------------------------------------------------------
# Distances  (same estimators, same conventions as ablation_gap.py)
# ---------------------------------------------------------------------------

def shared_gamma(reps, seed=0, cap=400):
    """One RBF bandwidth for every comparison: 1 / median pairwise sq distance."""
    rng = np.random.default_rng(seed)
    per = max(2, cap // max(1, len(reps)))
    pooled = np.concatenate([
        R if len(R) <= per else R[rng.choice(len(R), per, replace=False)]
        for R in reps
    ])
    med = float(np.median(_pd2(pooled, pooled)))
    return 1.0 / max(med, 1e-12)


def distances(A, B, args, rng, gamma):
    out = {
        'mmd2': mmd2(A, B, gamma=gamma),
        'energy': energy_distance(A, B),
        'swd': sliced_wasserstein(A, B, args.n_proj, rng),
    }
    if not args.no_c2st:
        out['auc'] = c2st_auc(A, B, args.seed)
    return out


def _sub(X, n, rng):
    return X if len(X) <= n else X[rng.choice(len(X), n, replace=False)]


def bootstrap(A, B, args, gamma, tag=''):
    """Mean and std of every distance over `repeats` independent subsamples."""
    acc = {}
    for r in range(args.repeats):
        rng = np.random.default_rng(args.seed + 1000 * r + len(tag))
        for k, v in distances(_sub(A, args.n_samples, rng),
                              _sub(B, args.n_samples, rng), args, rng, gamma).items():
            acc.setdefault(k, []).append(v)
    return {k: {'mean': float(np.mean(v)), 'std': float(np.std(v))}
            for k, v in acc.items()}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def measure(args, bundle):
    names = bundle.arm_names
    vnames = bundle.val_names
    W = {n: bundle.windows(n, on=args.on, pool=args.pool) for n in names}
    W_vals = {v: bundle.val_ds_by_name[v].window_array(on=args.on, pool=args.pool)
              for v in vnames}
    W_test = bundle.test_ds.window_array(on=args.on, pool=args.pool)
    meta = bundle.meta()

    results = {}
    for rep_name in args.repr:
        fn = REPS[rep_name]
        R = {n: fn(W[n]) for n in names}
        R_vals = {v: fn(W_vals[v]) for v in vnames}
        R_test = fn(W_test)
        # One bandwidth over everything that will be ranked against anything
        # else — every arm, every val, and test. Adding vals to the pool changes
        # gamma slightly, so a multi-val gap.json is not bit-comparable with a
        # single-val one; within a study, which is what the ranking is read on,
        # it is the same number everywhere.
        gamma = None if args.per_pair_gamma else \
            shared_gamma(list(R.values()) + list(R_vals.values()) + [R_test],
                         args.seed)

        to_test = []
        to_vals = {v: [] for v in vnames}
        for n in names:
            to_test.append(bootstrap(R[n], R_test, args, gamma, tag=f'{rep_name}t{n}'))
            for v in vnames:
                to_vals[v].append(
                    bootstrap(R[n], R_vals[v], args, gamma, tag=f'{rep_name}v{v}{n}'))
            print(f'  [{rep_name}] {n:<24} -> test  '
                  + '  '.join(f'{k}={v["mean"]:.4f}±{v["std"]:.3f}'
                              for k, v in to_test[-1].items())
                  + f'   | -> val[{vnames[0]}]  '
                  + '  '.join(f'{k}={v["mean"]:.4f}'
                              for k, v in to_vals[vnames[0]][-1].items()),
                  flush=True)

        # NULL: val vs test — one series, two blocks of it, no change of dataset.
        # Everything above is measured against this. One per val: with several,
        # the smallest is the best validator the study has to offer.
        nulls = {v: bootstrap(R_vals[v], R_test, args, gamma, tag=f'null{v}')
                 for v in vnames}
        for v in vnames:
            print(f'  [{rep_name}] NULL val[{v}]->test  '
                  + '  '.join(f'{k}={x["mean"]:.4f}±{x["std"]:.3f}'
                              for k, x in nulls[v].items()), flush=True)

        results[rep_name] = {
            'gamma': None if gamma is None else float(gamma),
            'to_test': to_test,
            'to_vals': to_vals,
            'null_val_test_by_val': nulls,
            # The primary val's entries under the old names, so a single-val
            # gap.json still reads exactly as it did.
            'to_val': to_vals[vnames[0]],
            'null_val_test': nulls[vnames[0]],
        }

    return {
        'config': {k: v for k, v in vars(args).items()},
        'arms': names,
        'arm_info': bundle.summary(),
        'val': meta['val'], 'vals': vnames, 'val_info': meta['vals'],
        'test': meta['test'], 'n_blocks': meta['n_blocks'],
        'budget': bundle.budget,
        'distances': results,
    }


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _indomain(out):
    """Index of the arm drawn from the test series itself, if the study has one."""
    key = (out['test']['data'], out['test']['channel'])
    for i, info in enumerate(out['arm_info']):
        if all((s['data'], s['channel']) == key for s in info['sources']):
            return i
    return None


def plot_sources(out, bundle, path):
    """Every source series on its own row, with the blocks it draws from.

    The evaluated series comes first, with its val and test blocks marked,
    because every other row is a candidate for the same job as its other blocks.
    Blocks a source is *not* allowed to train on are left unshaded — that is the
    leakage rule made visible.
    """
    seen, rows = set(), []
    for info in out['arm_info']:
        for s in info['sources']:
            key = (s['data'], s['channel'])
            if key not in seen:
                seen.add(key)
                rows.append((key, s))
    ev = (out['test']['data'], out['test']['channel'])
    rows.sort(key=lambda r: (r[0] != ev, r[0]))

    fig, axes = plt.subplots(len(rows), 1, figsize=(15, 1.9 * len(rows)),
                             squeeze=False, layout='constrained')
    for (key, s), ax in zip(rows, axes[:, 0]):
        ser = bundle._series[key]
        n, blocks = ser['n'], ser['blocks']
        ax.plot(np.arange(n), ser['values'][:, 0], lw=0.35, color='#222222')
        for i in s['blocks']:
            ax.axvspan(*blocks[i], color=POOL_COLOR, alpha=0.20, lw=0)
        for a, b in blocks:
            ax.axvline(a, color='white', lw=0.8, zorder=2)
        for i, (a, b) in enumerate(blocks):
            ax.text((a + b) / 2, 0.03, f'P{i}', transform=ax.get_xaxis_transform(),
                    ha='center', va='bottom', fontsize=6, color='#666666')
        marks = [(out['val_info'][v], VAL_COLOR, v) for v in out['vals']] \
            if 'val_info' in out else [(out['val'], VAL_COLOR, 'VAL')]
        marks.append((out['test'], TEST_COLOR, 'TEST'))
        many = len(marks) > 2
        for m, c, lab in marks:
            if (m['data'], m['channel']) != key:
                continue
            for j, bs in enumerate(m['block_spans']):
                # With many vals every block of the series is marked, so the
                # label is the block's own name — 'VAL' nine times over says
                # nothing about which one is which.
                _mark_block(ax, bs, c,
                            (m['label'] if many and c is VAL_COLOR else lab)
                            if j == 0 else '')
        ax.set_ylabel(f'{s["data"]}\n{s["column"]}', fontsize=8)
        ax.set_xlim(0, n)
        ax.tick_params(labelsize=7)
        ax.text(0.004, 0.94, f'train pool {s["n_used"]:,}/{s["n_available"]:,} windows'
                + (f'   (P{",P".join(map(str, s["dropped_blocks"]))} held out)'
                   if s['dropped_blocks'] else ''),
                transform=ax.transAxes, ha='left', va='top', fontsize=7,
                color='#7A5C2E')
    axes[-1, 0].set_xlabel('timestep')
    v, t = out['val'], out['test']
    vtxt = (f'val {v["data"]}:{v["column"]} {v["label"]}'
            if len(out.get('vals', [1])) == 1 else
            f'{len(out["vals"])} vals on '
            f'{v["data"]}:{v["column"]} (blue)')
    fig.suptitle(f'training sources (tan = drawn from)   |   {vtxt}   '
                 f'test {t["data"]}:{t["column"]} {t["label"]}   |   '
                 f'budget {out["budget"]:,} windows/source', fontsize=10)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f'  -> {path}', flush=True)


def _mark_block(ax, span, c, lab):
    ax.axvspan(*span, color=c, alpha=0.32, lw=0)
    if lab:
        ax.text(sum(span) / 2, 0.98, lab, transform=ax.get_xaxis_transform(),
                ha='center', va='top', fontsize=7, fontweight='bold', color=c)


def _nulls(out, rep):
    """{val name: its own → test distances} — every val, not just the primary."""
    d = out['distances'][rep]
    by_val = d.get('null_val_test_by_val')
    if by_val is None:                    # a single-val gap.json from before
        by_val = {(out['val'].get('name') or 'val'): d['null_val_test']}
    return by_val


def _val_row(out, name, vnames):
    """A y-axis label for one val → test bar.

    A single-val study keeps the label it has always had. With several, the
    block alone ('val P8 → test') identifies it when they are cut from one
    series, and the series has to be named when they are not — the case a grid
    study hits, where every val is a different dataset.
    """
    if len(vnames) == 1:
        return 'val → test'
    info = (out.get('val_info') or {}).get(name)
    if info is None:
        return f'{name} → test'
    one_series = len({(out['val_info'][v]['data'], out['val_info'][v]['channel'])
                      for v in vnames}) == 1
    return (f'val {info["label"]}' if one_series else
            f'val {info["data"]}:{info["column"]} {info["label"]}') + ' → test'


def plot_gap(out, args, path):
    """One panel per distance: every source's gap to test, plus every val's.

    val→test is drawn as its own bar rather than only as a reference line,
    because it is the same kind of quantity as the others — a distance between
    two window distributions — and reading it off the same axis is the only way
    to say "this foreign source is no further from test than val itself is".
    Every val in the study gets one, not just the primary: a many-val study is
    asking which val to believe, and that question is only answerable against
    the source bars, on this axis. 02b_val_test.png is the same numbers on their
    own, with the blocks they are cut from.

    The two groups are ranked independently — sources by train→test, vals by
    val→test, each smallest first, with a rule between them. They are different
    quantities measured on different things, so one shared ranking would put a
    val's rank among the corpora and say nothing; sorted apart, each group reads
    as its own league table.

    Scaling (`--gap_norm`). Representations differ by two orders of magnitude —
    `revin` sits at 1e-3 where `stats` sits at 1e-1 — so on a shared axis the
    small one is a flat line at zero and its *shape*, which is the part the
    ablation reads, is invisible. `null` (the default) divides each
    representation by its own val→test distance, which puts every bar in units
    of "how far is this corpus from test, compared with how far val is from
    test": 1.0 is the anchor, and a source below it is closer to test than the
    block used to select the model. `none` shows the raw numbers; gap.json always
    stores those either way.
    """
    reps = list(out['distances'])
    metrics = [m for m in ('mmd2', 'energy', 'swd', 'auc')
               if m in out['distances'][reps[0]]['to_test'][0]]
    names = out['arms']
    dom = _indomain(out)
    nulls = _nulls(out, reps[0])
    vnames = [v for v in (out.get('vals') or list(nulls)) if v in nulls]
    # The anchor is still the primary val, because it is the denominator under
    # `--gap_norm null` and the dashed reference line \u2014 so it is the one named
    # in the panel titles. The others are bars, not lines.
    # The block label alone identifies the anchor only when the vals differ by
    # block. A study whose vals are the same block of different series — every
    # one of them 'P8' — needs the series named, or the dashed line claims to be
    # 'val P8' while nine other bars are equally P8.
    anchor = _val_row(out, vnames[0], vnames).replace(' → test', '') \
        if len(vnames) > 1 else 'val'

    # One rank per group, both smallest first. NaN sorts last either way, which
    # is where an unmeasurable source belongs.
    order = np.argsort([out['distances'][reps[0]]['to_test'][i][metrics[0]]['mean']
                        for i in range(len(names))])
    vorder = [vnames[i] for i in np.argsort(
        [nulls[v][metrics[0]]['mean'] for v in vnames])]
    rows = [names[i] for i in order] + [_val_row(out, v, vnames) for v in vorder]
    # Constrained layout, not tight_layout(): with a suptitle pushed outside the
    # figure and bbox_inches='tight', tight_layout() can resolve an axes height of
    # NaN when the y data is near-degenerate — every epoch the same loss to five
    # decimals, which is exactly what a converged run looks like — and the save
    # then dies with "cannot convert float NaN to integer".
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.6 * len(metrics),
                                                      0.42 * len(rows) + 3.0),
                             squeeze=False, sharey=True, layout='constrained')
    y = np.arange(len(rows))
    for ax, metric in zip(axes[0], metrics):
        h = 0.8 / len(reps)
        # AUC is already on a fixed, interpretable scale ([0.5, 1]) and does not
        # collide across representations, so it is never rescaled.
        mode = 'none' if metric == 'auc' else args.gap_norm
        for j, rep in enumerate(reps):
            d = out['distances'][rep]
            nl = _nulls(out, rep)
            null = d['null_val_test'][metric]
            m = np.array([d['to_test'][i][metric]['mean'] for i in order]
                         + [nl[v][metric]['mean'] for v in vorder], dtype=float)
            e = np.array([d['to_test'][i][metric]['std'] for i in order]
                         + [nl[v][metric]['std'] for v in vorder], dtype=float)
            av = null['mean']
            if mode == 'null':
                den = abs(null['mean'])
                if not np.isfinite(den) or den < 1e-12:
                    den = max(np.nanmax(np.abs(m)), 1e-12)
                m, e, av = m / den, e / den, av / den
            c = plt.get_cmap('tab10')(j)
            bars = ax.barh(y + (j - (len(reps) - 1) / 2) * h, m, height=h * 0.9,
                           xerr=e, color=c, alpha=0.85, label=rep,
                           error_kw=dict(lw=0.8))
            # The val->test bars are references, so they are hatched rather than
            # coloured like a source: they are not something you could train on.
            for b in bars[len(order):]:
                b.set_hatch('///')
                b.set_edgecolor('#333333')
            # The dashed line is the *anchor* val, not the largest bar drawn.
            if mode != 'null':
                ax.axvline(av, ls='--', lw=1.2, color=c, alpha=0.7)
        if mode == 'null':
            # Under `null` every representation's anchor lands on 1.0 by
            # construction, so N overlapping coloured lines would just be one
            # line wearing the last colour drawn. One grey line says it.
            ax.axvline(1.0, ls='--', lw=1.3, color='#555555', alpha=0.9)
        ax.axhline(len(order) - 0.5, color='#333333', lw=0.9)
        ax.set_title(f'{metric}  to test' + ('' if mode == 'none' else f'   [{mode}]')
                     + f'\n(dashed = {anchor}\u2192test)', fontsize=10)
        ax.grid(axis='x', alpha=0.25)
        ax.invert_yaxis()
    axes[0][0].set_yticks(y)
    axes[0][0].set_yticklabels(
        [(f'{r}  \u2190in-domain' if dom is not None and r == names[dom] else r)
         for r in rows], fontsize=8)
    for lbl in axes[0][0].get_yticklabels()[len(order):]:
        lbl.set_fontweight('bold')
    axes[0][-1].legend(fontsize=8, title='repr')
    unit = (f'  \u00f7 {anchor}\u2192test' if args.gap_norm == 'null' else '')
    fig.suptitle(f'training pool \u2192 test distance{unit}   |   test '
                 f'{out["test"]["data"]}:{out["test"]["column"]} {out["test"]["label"]}'
                 f'   (higher = further from the target)')
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}', flush=True)


def _val_series(out, rep, metric):
    """The val -> test distance for every val, in study order: (means, stds)."""
    by_val = _nulls(out, rep)
    names = out.get('vals') or list(by_val)
    m = np.array([by_val[v][metric]['mean'] for v in names], dtype=float)
    e = np.array([by_val[v][metric]['std'] for v in names], dtype=float)
    return names, m, e


def _source_refs(out, rep, metric):
    """(closest, median) training-source distance to test — the scale bar."""
    g = np.array([b[metric]['mean'] for b in out['distances'][rep]['to_test']])
    return float(np.nanmin(g)), float(np.nanmedian(g))


def plot_val_test(out, bundle, args, path):
    """The val \u2192 test gap: how good a proxy is each val for test?

    Everything else in this study is read *against* this number. With one val it
    is the quantity the sweep cannot fix: if val and test are far apart, the
    epoch val selects is not the epoch that is best on test, and every
    `selected` column downstream is noisy for a reason that has nothing to do
    with which corpus was trained on. Worth looking at before believing the rest.

    With several vals it stops being a fixed cost and becomes the result: one
    distance per candidate validation block, and the lowest is the block that
    should be picking your epochs. Read it next to the loss the sweep actually
    measured (`plot_source.py`'s 07_val_choice.png) — this figure says which val
    *looks* closest to test, that one says which val *behaved* closest.

    Left: the distance per metric — a line over the vals when there are several,
    bars when there is one — against the *closest* and *median* training source,
    so the number has a scale. A negative value is not a bug: the unbiased MMD^2
    estimator goes below zero when two samples are indistinguishable at this
    sample size, which is itself the answer. Right: the ranges on the series they
    are cut from, which is what the distance is measuring.
    """
    reps = list(out['distances'])
    metrics = [m for m in ('mmd2', 'energy', 'swd', 'auc')
               if m in out['distances'][reps[0]]['to_test'][0]]
    v, t = out['val'], out['test']
    vinfo = out.get('val_info') or {v.get('name') or 'val': v}
    vnames = out.get('vals') or list(vinfo)
    many = len(vnames) > 1

    fig = plt.figure(figsize=((5.4 + 3.2 * len(metrics)) if many
                             else (5.0 + 2.6 * len(metrics)), 4.6),
                     layout='constrained')
    gs = fig.add_gridspec(1, len(metrics) + 2)
    axes = [fig.add_subplot(gs[0, i]) for i in range(len(metrics))]
    ax_ts = fig.add_subplot(gs[0, len(metrics):])

    labels = [vinfo[x]['label'] for x in vnames]
    for ax, metric in zip(axes, metrics):
        lo = []
        if many:
            # One line per representation over the vals. Lines rather than bars
            # because the vals are usually consecutive blocks of one series, so
            # the *shape* — drift growing with distance from test — is the thing
            # being read, and a bar chart hides it.
            x = np.arange(len(vnames))
            for j, rep in enumerate(reps):
                _, m, e = _val_series(out, rep, metric)
                c = plt.get_cmap('tab10')(j)
                ax.errorbar(x, m, yerr=e, marker='o', ms=4, lw=1.4, color=c,
                            capsize=2, label=rep)
                best, med = _source_refs(out, rep, metric)
                ax.axhline(best, ls='--', lw=1.0, color=c, alpha=0.55)
                ax.axhline(med, ls=':', lw=1.0, color=c, alpha=0.45)
                # Mark the winner: the val that is distributionally closest to
                # test is the one this study is looking for.
                k = int(np.nanargmin(m))
                ax.plot([x[k]], [m[k]], marker='*', ms=13, color=c, zorder=5)
                lo += [np.nanmin(m), best, med]
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=7, rotation=45, ha='right')
        else:
            x = np.arange(len(reps))
            w = 0.27
            null, nerr = [], []
            for rep in reps:
                _, m, e = _val_series(out, rep, metric)
                null.append(m[0])
                nerr.append(e[0])
            best = [_source_refs(out, r, metric)[0] for r in reps]
            med = [_source_refs(out, r, metric)[1] for r in reps]
            ax.bar(x - w, null, w, yerr=nerr, color=NULL_COLOR, alpha=0.9,
                   label='val \u2192 test', error_kw=dict(lw=0.8))
            ax.bar(x, best, w, color='#4C72B0', alpha=0.9, label='closest source')
            ax.bar(x + w, med, w, color='#BBBBBB', alpha=0.9, label='median source')
            ax.set_xticks(x)
            ax.set_xticklabels(reps, fontsize=8)
            lo = null + best + med
        ax.set_title(metric, fontsize=10)
        ax.grid(axis='y', alpha=0.25)
        # The unbiased MMD^2 estimator goes negative when two samples are
        # genuinely indistinguishable at this sample size, so the zero line has
        # to be drawn or a negative value reads as a plotting bug.
        if min(lo) < 0:
            ax.axhline(0, color='#333333', lw=0.9)
    axes[0].set_ylabel('distance to test')
    axes[-1].legend(fontsize=8, title='repr' if many else None)
    if many:
        axes[0].set_xlabel('validation block   (dashed = closest source, '
                           'dotted = median)', fontsize=7)

    ser = bundle._series[(t['data'], str(t['channel']))]
    ax_ts.plot(np.arange(ser['n']), ser['values'][:, 0], lw=0.35, color='#222222')
    for bs in t['block_spans']:
        _mark_block(ax_ts, bs, TEST_COLOR, '')
    same = [x for x in vnames
            if (vinfo[x]['data'], vinfo[x]['channel']) == (t['data'], t['channel'])]
    for x in same:
        for j, bs in enumerate(vinfo[x]['block_spans']):
            _mark_block(ax_ts, bs, VAL_COLOR,
                        vinfo[x]['label'] if j == 0 and many else '')
    if len(same) == len(vnames) and same:
        ax_ts.set_title(f'{t["data"]}:{t["column"]}   '
                        + (f'{len(vnames)} vals (blue)' if many
                           else f'val {v["label"]} (blue)')
                        + f'  vs  test {t["label"]} (green)', fontsize=10)
    else:
        ax_ts.set_title(f'test {t["data"]}:{t["column"]} {t["label"]} (green); '
                        + (f'{len(vnames) - len(same)} of {len(vnames)} vals are '
                           'on other series' if many else
                           f'val is {v["data"]}:{v["column"]} {v["label"]}, '
                           'another series'), fontsize=10)
    ax_ts.set_xlim(0, ser['n'])
    ax_ts.tick_params(labelsize=7)
    ax_ts.set_xlabel('timestep')

    fig.suptitle('how good a proxy is val for test?   '
                 + ('(star = the closest val — the one that should be picking '
                    'your epochs)' if many else
                    '(val\u2192test at or below the closest source = model '
                    'selection is not the bottleneck)'), fontsize=10)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f'  -> {path}', flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(
        description='Distance from each training pool to the fixed val/test blocks')
    add_study_args(p)
    p.add_argument('--on', type=str, default='xy', choices=['x', 'y', 'xy'],
                   help='Compare input windows, target windows, or both concatenated.')
    p.add_argument('--repr', type=str, nargs='+', default=['revin'],
                   choices=list(REPS),
                   help='Window representations. Default `revin` alone — the only '
                        'one that describes what the model sees, since model.py '
                        'instance-normalises every window before the backbone. '
                        'Across datasets `raw` largely restates each source\'s own '
                        'standardisation.')
    p.add_argument('--pool', type=int, default=2000,
                   help='Windows kept per source before subsampling (evenly spread).')
    p.add_argument('--n_samples', type=int, default=500,
                   help='Windows per distance evaluation.')
    p.add_argument('--repeats', type=int, default=8,
                   help='Independent subsamples; the spread becomes the error bar.')
    p.add_argument('--n_proj', type=int, default=256, help='Slices for SWD.')
    p.add_argument('--no_c2st', action='store_true',
                   help='Skip the classifier two-sample test (the slow one).')
    p.add_argument('--per_pair_gamma', action='store_true',
                   help='Median-heuristic RBF bandwidth per pair instead of one '
                        'shared bandwidth. Makes the sources less comparable.')
    p.add_argument('--gap_norm', type=str, default='null',
                   choices=['null', 'none'],
                   help='How 02_gap.png puts the representations on one axis. They '
                        'differ by orders of magnitude — revin sits at 1e-3 where '
                        'stats sits at 1e-1 — so unscaled, the small one is a flat '
                        'line at zero. `null` divides each by its own val→test '
                        'distance, so 1.0 means "as far from test as val is"; '
                        '`none` is the absolute view. gap.json always stores the '
                        'absolute numbers either way.')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out_dir', type=str, default=None,
                   help='Default: ./ablation/src_<eval data>_ch<channel> — the same '
                        'place run_source.py writes results.json.')
    return p.parse_args()


def main():
    args = build_args()
    bundle = build_bundle(args)
    if args.out_dir is None:
        args.out_dir = default_out_dir(args, bundle)
    os.makedirs(args.out_dir, exist_ok=True)
    bundle.print_summary()

    out = measure(args, bundle)
    gap_path = os.path.join(args.out_dir, 'gap.json')
    with open(gap_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\nGap saved -> {gap_path}', flush=True)

    plot_sources(out, bundle, os.path.join(args.out_dir, '01_sources.png'))
    plot_gap(out, args, os.path.join(args.out_dir, '02_gap.png'))
    plot_val_test(out, bundle, args,
                  os.path.join(args.out_dir, '02b_val_test.png'))


if __name__ == '__main__':
    main()
