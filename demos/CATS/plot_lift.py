#!/usr/bin/env python3
"""Step 4: does the distribution-gap signal predict whether guidance beats baseline?

`plot_source.py` plots absolute test loss against distance. That answers "which
corpus is better", but it cannot answer the question this study is actually for,
because a distant corpus trains a worse model under *every* method and the
absolute number is dominated by that. The quantity of interest is the **lift**:
how much better guided training did than plain training, on the same corpus, with
the same val block picking the epoch.

    delta = guided - baseline        negative = guidance helped   (metric units)
    ratio = guided / baseline        < 1      = guidance helped   (scale-free)

Both, because they disagree in a way that matters: a delta of -0.002 is a rounding
error on a corpus sitting at 0.35 and a large win on one sitting at 0.02. Delta
says how much loss was removed, ratio says what fraction — quote ratio when
comparing across corpora, delta when asking whether the win is worth anything.

The three distances, and what each one is for
---------------------------------------------
Every cell of the sweep is a (training corpus, val block) pair, and the gap file
measures all three sides of the triangle they form with test:

    g_tt   train -> test   how far the corpus is from the target
    g_tv   train -> val    how far the corpus is from the block guiding it
    g_vt   val   -> test   how good a proxy the guide is for the target

and three combinations that are what the hypotheses are actually about:

    align  = g_tv - g_tt   is the val *nearer* the corpus than test is? A
                           selector guided by a val that sits between the corpus
                           and test has somewhere useful to pull.
    vt_rel = g_vt / g_tt   how much closer to test the guide is than the corpus
                           is. Large = the guide carries information the corpus
                           does not, which is the precondition for guidance to
                           add anything at all.
    detour = g_tv + g_vt - g_tt
                           triangle slack: how much longer the train->val->test
                           path is than going straight. Near zero means val lies
                           on the way from the corpus to test, which is the
                           geometric statement of "this is a good guide for this
                           corpus".

The figures
-----------
    08_lift_vs_valgap.png   ONE TRAINING SET, VARY THE VAL. Lift against
                            val->test distance, one line per corpus. If guidance
                            works by pointing the selector at the target, a val
                            closer to test should buy more lift, and this is the
                            plot where that either shows up as a slope or does
                            not.
    09_lift_vs_traingap.png ONE VAL, VARY THE TRAINING SET. Lift against
                            train->test distance, one line per val. The rescue
                            hypothesis: a corpus far from test has more that
                            selection could throw away, so lift should grow with
                            distance — the opposite reading from 08, and the two
                            can both be true.
    10_selection_moves.png  Does selection actually close the gap? Per epoch,
                            the distance from the corpus *actually trained on* to
                            test, against the pool it was drawn from. Needs
                            `run_source.py --record_selection`; the mechanism
                            behind 08 and 09, and the only figure here that looks
                            at what the selector did rather than at what came
                            out.
    11_predictor.png        THE DECISION. Every candidate signal against lift,
                            with the best single threshold on each and how often
                            it calls the sign of the lift correctly. Read as: "if
                            I had only measured distances, could I have decided
                            whether to bother running guided training?"
    12_map.png              The whole sweep as corpus x val heatmaps of lift, one
                            per method, with the gap signals along the margins.
                            Where to look first: it shows whether the effect is a
                            gradient, a corner, or noise.
    13_lift_vs_gap.png      EVERY CELL POOLED. Δ = guided − baseline against
                            train→test (top) and val→test (bottom) as one
                            scatter, with a least-squares line and ρ over all
                            A*V points. 08 and 09 hold one axis fixed and join
                            the cells into lines; this is the same numbers as a
                            single cloud, for the summary question "does a
                            bigger gap go with more lift at all?". Colour is the
                            corpus and marker is the val, so a slope carried by
                            one of them is visible rather than averaged away.

Reading these honestly
----------------------
A sweep of A corpora x V vals has A*V cells, and the correlations below are over
A (in 08, per corpus) or V (in 09, per val) points. Nine points is enough to see
a strong monotone effect and nowhere near enough to see a weak one, so every
panel carries its n and its p, and 11 carries the accuracy a coin flip would get.
Run more than one seed before believing a small effect: with one seed there is no
error bar and a lift of 1% may be the seed.

Usage
-----
    python plot_lift.py --dir ./ablation/src_ETTh1_chOT_valP0-P8x9_testP9
    python plot_lift.py --dir ./ablation/... --metric mae --summary oracle
    python plot_lift.py --dir ./ablation/... --baseline full
"""

import os
import re
import sys
import json
import argparse
import itertools
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODEL_DIR)

from plot_ablation import correlations
from plot_source import (load, val_names, val_label, color, order_methods,
                         shared_model_methods, _label)

HELP_COLOR = '#2E7D32'      # guidance helped
HURT_COLOR = '#C62828'      # guidance hurt
GRID = dict(alpha=0.25)


# ---------------------------------------------------------------------------
# The three distances
# ---------------------------------------------------------------------------

def _dist(entry, metric):
    return float(entry[metric]['mean']) if entry and metric in entry else np.nan


def gap_signals(gap, arms, vals, repr_name, metric):
    """{signal: 2-D array over [arm, val]} — the triangle, per cell.

    `g_tt` and `g_vt` do not vary along one of the axes (a corpus has one
    distance to test; a val has one distance to test), and they are broadcast to
    the full grid anyway so that every signal is indexed the same way and the
    figures below can loop over them without special cases.
    """
    if repr_name not in gap['distances']:
        raise SystemExit(f'gap.json has no `{repr_name}` representation; '
                         f'have {list(gap["distances"])}')
    d = gap['distances'][repr_name]
    ai = {a: i for i, a in enumerate(gap['arms'])}
    A, V = len(arms), len(vals)

    g_tt = np.full((A, V), np.nan)
    g_tv = np.full((A, V), np.nan)
    g_vt = np.full((A, V), np.nan)

    to_vals = d.get('to_vals') or {(gap['val'].get('name') or vals[0]): d['to_val']}
    by_val = d.get('null_val_test_by_val') or \
        {(gap['val'].get('name') or vals[0]): d['null_val_test']}

    for i, a in enumerate(arms):
        for j, v in enumerate(vals):
            if a in ai:
                g_tt[i, j] = _dist(d['to_test'][ai[a]], metric)
                if v in to_vals:
                    g_tv[i, j] = _dist(to_vals[v][ai[a]], metric)
            if v in by_val:
                g_vt[i, j] = _dist(by_val[v], metric)

    with np.errstate(divide='ignore', invalid='ignore'):
        vt_rel = g_vt / g_tt
    return {
        'g_tt': g_tt, 'g_tv': g_tv, 'g_vt': g_vt,
        'align': g_tv - g_tt,
        'vt_rel': vt_rel,
        'detour': g_tv + g_vt - g_tt,
    }


SIGNAL_LABEL = {
    'g_vt': 'val → test',
    'g_tt': 'train → test',
    'g_tv': 'train → val',
    'align': 'align  (train→val − train→test)',
    'vt_rel': 'vt_rel  (val→test / train→test)',
    'detour': 'detour  (train→val + val→test − train→test)',
}


# ---------------------------------------------------------------------------
# Lift
# ---------------------------------------------------------------------------

def cell_table(res, key):
    """{(method, arm, val): [value per seed]} for one summary key."""
    out = defaultdict(list)
    primary = val_names(res)[0]
    for r in res['runs']:
        v = r['summary'].get(key)
        if v is not None:
            out[(r['method'], r['arm'], r.get('val', primary))].append(float(v))
    return out


def lift_grids(res, key, arms, vals, methods, baseline):
    """(delta, ratio) as {method: [arm, val] array}, against `baseline`.

    Both are computed per seed and then averaged, not from the averages: with
    several seeds the paired difference is the estimate with the smaller
    variance, because the seed is common to the two arms of the comparison.
    Where the seeds do not line up (a method run with fewer of them) the pairing
    falls back to the means, which is noisier and is what `--strict_seeds` will
    refuse instead.
    """
    cells = cell_table(res, key)
    seeds = defaultdict(dict)
    for r in res['runs']:
        v = r['summary'].get(key)
        if v is not None:
            seeds[(r['method'], r['arm'], r.get('val', val_names(res)[0]))][r['seed']] = float(v)

    delta, ratio, npairs = {}, {}, {}
    for m in methods:
        D = np.full((len(arms), len(vals)), np.nan)
        R = np.full((len(arms), len(vals)), np.nan)
        N = np.zeros((len(arms), len(vals)), dtype=int)
        for i, a in enumerate(arms):
            for j, v in enumerate(vals):
                g, b = seeds.get((m, a, v), {}), seeds.get((baseline, a, v), {})
                common = sorted(set(g) & set(b))
                if common:
                    dv = [g[s] - b[s] for s in common]
                    rv = [g[s] / b[s] for s in common if b[s] != 0]
                    D[i, j] = np.mean(dv)
                    R[i, j] = np.mean(rv) if rv else np.nan
                    N[i, j] = len(common)
                elif cells.get((m, a, v)) and cells.get((baseline, a, v)):
                    gm, bm = np.mean(cells[(m, a, v)]), np.mean(cells[(baseline, a, v)])
                    D[i, j], R[i, j] = gm - bm, (gm / bm if bm else np.nan)
        delta[m], ratio[m], npairs[m] = D, R, N
    return delta, ratio, npairs


def _rho_line(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return f'n={ok.sum()} (too few)', None
    rho, p, r = correlations(x[ok], y[ok])
    return f'n={ok.sum()}  ρ={rho:.2f} (p={p:.3f})', (rho, p, r)


def shape_note(sig, lift):
    """Where along the signal the best lift sits, in words.

    Spearman tests monotonicity, so it reads a genuine optimum — guidance paying
    most at an *intermediate* distance and less at both ends — as weak-to-no
    correlation, which is the wrong conclusion from the right number. Reporting
    where the minimum falls in the signal's own ordering catches that: an
    interior argmin with a low rho is a hump, not an absence.
    """
    ok = np.isfinite(sig) & np.isfinite(lift)
    if ok.sum() < 4:
        return None
    x, y = sig[ok], lift[ok]
    order = np.argsort(x)
    pos = float(np.argmin(y[order])) / (len(order) - 1)
    if pos <= 0.15:
        return 'best lift at the LOWEST values of this signal'
    if pos >= 0.85:
        return 'best lift at the HIGHEST values of this signal'
    return (f'best lift at an INTERIOR value ({pos:.0%} along the ordering) — '
            'the relation looks like an optimum rather than a trend, which '
            'Spearman understates')


def _zero_line(ax, at, label):
    ax.axhline(at, color='#333333', lw=1.1, ls='--', zorder=0)
    ax.text(0.995, at, f' {label}', transform=ax.get_yaxis_transform(),
            ha='right', va='bottom', fontsize=7, color='#333333')


# ---------------------------------------------------------------------------
# 08 / 09 — lift against one distance, holding the other axis fixed
# ---------------------------------------------------------------------------

def _fig_lift_vs(sig, series_axis, gaps, delta, arms, vals, methods,
                 res, args, path, title, sub, ncol=5):
    """Shared body of 08 and 09, as small multiples: one panel per line.

    `series_axis` is the axis that gets its own panel: 'arm' gives one panel per
    corpus, each showing that corpus across the vals (08); 'val' one panel per
    val, each showing it across the corpora (09).

    One panel per line rather than every line in one axes. A sweep with ten
    corpora over three vals draws ten polylines across three x positions, and
    they cross so heavily that no individual corpus can be followed — the figure
    reports that a relationship exists without letting you read any part of it.
    Faceted, each panel is a three-point trend that can actually be looked at,
    and the comparison between panels is carried by shared axes instead of by
    colour: every delta panel gets one y range and every ratio panel another, so
    a taller line really is a bigger effect. 13_lift_vs_gap.png keeps the pooled
    view for the overall question.

    Within a panel the lines are the methods, and `ncol` wraps the panels so a
    wide study stacks into several rows instead of one row hundreds of inches
    across.
    """
    S = gaps[sig]
    lines = arms if series_axis == 'arm' else vals
    label_of = ((lambda x: _label(res, x)) if series_axis == 'arm'
                else (lambda x: val_label(res, x)))
    # The panel holds one member fixed, and that member has its own distance to
    # test on the *other* axis — constant inside the panel, so it never appears
    # among the plotted points, yet it is what decides whether the val is a
    # better route to test than the corpus is. 08's panel is a corpus, so its
    # companion is train->test; 09's is a val, so val->test. Drawn as a vertical
    # rule: the horizontal distance from a point to that rule *is* the
    # difference between the two gaps, read straight off the axis.
    comp_sig = 'g_tt' if series_axis == 'arm' else 'g_vt'

    def comp_of(k):
        col = (gaps[comp_sig][k, :] if series_axis == 'arm'
               else gaps[comp_sig][:, k])
        return float(np.nanmean(col)) if np.isfinite(col).any() else np.nan

    panels = []          # (axes, k) for the second pass that draws the rules
    xseen = []
    # Delta alone. Ratio said the same thing in scale-free units and cost a
    # second row of panels for it; with the panels faceted there are already
    # enough of them, and the shared y range makes delta comparable across
    # panels anyway — which was ratio's main job here. It is still computed, and
    # 11/12 and the printed report still use it.
    views = ((delta, f'\u0394 = guided \u2212 {args.baseline}', 0.0),)

    # Panels ordered by the gap they hold fixed, smallest first, so reading
    # left to right *is* the progression: in 09, how the (train->test, lift)
    # relation changes as the val moves from a good proxy for test to a bad one;
    # in 08, how the (val->test, lift) relation changes as the corpus moves from
    # near the target to far from it. Study order carried no meaning here — it is
    # the order the corpora happened to be listed in — so this is the reading the
    # figure is for. NaN sorts last, where an unmeasurable member belongs.
    rank = [int(i) for i in np.argsort(
        np.array([comp_of(k) for k in range(len(lines))], dtype=float),
        kind='stable')]
    ncol = max(1, min(ncol, len(lines)))
    chunks = [rank[i:i + ncol] for i in range(0, len(rank), ncol)]
    nrow = len(views) * len(chunks)
    fig, axes = plt.subplots(nrow, ncol, squeeze=False,
                             figsize=(3.25 * ncol, 2.95 * nrow),
                             layout='constrained')
    cmap = plt.get_cmap('tab10')
    any_pt = False
    # Collected per view so every panel of one view ends on the same y range:
    # that is what makes panel-to-panel height comparable, which is the whole
    # point of splitting them up.
    by_view = {v: [] for v in range(len(views))}
    for ci, chunk in enumerate(chunks):
        for v, (grids, ylab, base) in enumerate(views):
            row = ci * len(views) + v
            for slot in range(ncol):
                ax = axes[row, slot]
                if slot >= len(chunk):
                    ax.set_visible(False)
                    continue
                k = chunk[slot]
                panels.append((ax, k))
                for mi, m in enumerate(methods):
                    grid = grids[m]
                    x, y = ((S[k, :], grid[k, :]) if series_axis == 'arm'
                            else (S[:, k], grid[:, k]))
                    ok = np.isfinite(x) & np.isfinite(y)
                    if not ok.any():
                        continue
                    any_pt = True
                    order = np.argsort(x[ok])
                    ax.plot(x[ok][order], y[ok][order], marker='o', ms=5, lw=1.5,
                            color=cmap(mi), label=m)
                    by_view[v] += list(y[ok])
                    xseen += list(x[ok])
                _zero_line(ax, base, '')
                ax.grid(**GRID)
                ax.tick_params(labelsize=7)
                if v == 0:
                    cv = comp_of(k)
                    ax.set_title(f'#{rank.index(k) + 1}  {label_of(lines[k])}\n'
                                 f'{SIGNAL_LABEL[comp_sig]} = '
                                 + ('n/a' if not np.isfinite(cv) else f'{cv:.4g}'),
                                 fontsize=8.5)
                if slot == 0:
                    ax.set_ylabel(ylab, fontsize=8)
                if v == len(views) - 1:
                    ax.set_xlabel(SIGNAL_LABEL[sig]
                                  + f'   ({args.gap_metric}, {args.gap_repr})',
                                  fontsize=8)
    if not any_pt:
        plt.close(fig)
        print(f'  (nothing to draw for {os.path.basename(path)} — no guided arm '
              f'has a {args.baseline} to compare against)')
        return
    for v in range(len(views)):
        vals_v = np.array(by_view[v], dtype=float)
        if not len(vals_v):
            continue
        lo, hi = float(np.nanmin(vals_v)), float(np.nanmax(vals_v))
        pad = 0.08 * max(hi - lo, 1e-12)
        base = views[v][2]
        # The reference line has to stay in frame: a panel whose points are all
        # below zero still has to show where zero is, or "guidance helped" is
        # not readable off it.
        lo, hi = min(lo - pad, base), max(hi + pad, base)
        for ci in range(len(chunks)):
            for slot in range(ncol):
                ax = axes[ci * len(views) + v, slot]
                if ax.get_visible():
                    ax.set_ylim(lo, hi)
    # One x range for every panel, taken from the plotted points alone, and set
    # before the rules are drawn: a companion gap can sit far outside the range
    # the points occupy (train->test reaches 0.22 where val->test tops out near
    # 0.07), and letting it autoscale would squash the three points it is meant
    # to be compared against into a corner. Locking the limits first means an
    # out-of-range rule is simply not drawn — the number stays in the title, so
    # nothing is lost, and an arrow at the edge says which way it lies.
    if xseen:
        xlo, xhi = float(np.nanmin(xseen)), float(np.nanmax(xseen))
        pad = 0.06 * max(xhi - xlo, 1e-12)
        xlo, xhi = xlo - pad, xhi + pad
        for ax, k in panels:
            ax.set_xlim(xlo, xhi)
        for ax, k in panels:
            cv = comp_of(k)
            if not np.isfinite(cv):
                continue
            if xlo <= cv <= xhi:
                ax.axvline(cv, ls=':', lw=1.4, color='#8E44AD', alpha=0.9,
                           zorder=1)
            else:
                # Off scale: mark the edge it lies beyond, so a panel whose
                # corpus is much further from test than any val still says so.
                at, arrow = ((xlo, '\u25c0') if cv < xlo else (xhi, '\u25b6'))
                ax.annotate(arrow, xy=(at, 0.5), xycoords=('data', 'axes fraction'),
                            ha='center', va='center', fontsize=11,
                            color='#8E44AD', annotation_clip=False)

    notes = '   |   '.join(
        f'{m}: {_rho_line(S.ravel(), delta[m].ravel())[0]}' for m in methods)
    handles = [plt.Line2D([], [], marker='o', color=cmap(mi), lw=1.5, label=m)
               for mi, m in enumerate(methods)]
    axes[0, -1].legend(handles=handles, fontsize=7, title='method',
                       loc='upper left', bbox_to_anchor=(1.02, 1.0),
                       borderaxespad=0)
    fig.suptitle(f'{title}\n{sub}\n'
                 f'panels ordered by their own {SIGNAL_LABEL[comp_sig]} gap, '
                 f'nearest test first (#1 \u2192 #{len(lines)});  dotted rule = '
                 f'that gap (an arrow means it is off scale)'
                 f'\nall cells — {notes}', fontsize=10)
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}', flush=True)


def fig_lift_vs_valgap(gaps, delta, arms, vals, methods, res, args, path):
    _fig_lift_vs('g_vt', 'arm', gaps, delta, arms, vals, methods, res, args,
                 path,
                 'one training set, vary the validation block',
                 'does a val closer to test buy more lift over the baseline?   '
                 '(below the dashed line = guidance helped)')


def fig_lift_vs_traingap(gaps, delta, arms, vals, methods, res, args, path):
    _fig_lift_vs('g_tt', 'val', gaps, delta, arms, vals, methods, res, args,
                 path,
                 'one validation block, vary the training set',
                 'does a corpus further from test have more for selection to '
                 'rescue?   (below the dashed line = guidance helped)')


# ---------------------------------------------------------------------------
# 13 — lift against distance, every cell pooled into one cloud
# ---------------------------------------------------------------------------

POOLED_SIGS = ('g_tt', 'g_vt')
MARKERS = ('o', 's', '^', 'D', 'v', 'P', 'X', '*', '<', '>')


def fig_lift_vs_gap(gaps, delta, arms, vals, methods, res, args, path):
    """Δ = guided − baseline against the distance, one point per (corpus, val).

    08 and 09 plot the same two quantities, but they join the cells into one
    line per corpus (08) or per val (09), which is what separates the two axes
    and is the right way to read either hypothesis on its own. Neither draws the
    pooled relationship: whether, over the sweep as a whole, a larger gap goes
    with more lift. That is the single scatter this figure is — every cell as a
    point, one least-squares line through all of them, and the Spearman ρ that
    08's per-panel title reports for the same set of points.

    Read it as a summary, not as evidence on its own: the cloud mixes the two
    axes, so a slope here can be produced by either, and `fit_lift.py` is what
    separates their contributions with the corpus-held-out cross-validation the
    sample size actually supports. Colour says which corpus a point came from
    and marker says which val, so a slope driven by one corpus or one val is
    visible rather than averaged away.
    """
    fig, axes = plt.subplots(len(POOLED_SIGS), len(methods), squeeze=False,
                             sharey='row',
                             figsize=(5.4 * len(methods),
                                      4.4 * len(POOLED_SIGS)),
                             layout='constrained')
    cmap = plt.get_cmap('viridis')
    any_pt = False
    for r, sig in enumerate(POOLED_SIGS):
        S = gaps[sig]
        for c, m in enumerate(methods):
            ax = axes[r, c]
            grid = delta[m]
            for i in range(len(arms)):
                for j in range(len(vals)):
                    x, y = S[i, j], grid[i, j]
                    if not (np.isfinite(x) and np.isfinite(y)):
                        continue
                    any_pt = True
                    ax.scatter(x, y, s=58, color=cmap(i / max(1, len(arms) - 1)),
                               marker=MARKERS[j % len(MARKERS)],
                               edgecolor='#222222', linewidth=0.5,
                               alpha=0.9, zorder=3)
            xs, ys = S.ravel(), grid.ravel()
            ok = np.isfinite(xs) & np.isfinite(ys)
            # One line through the whole cloud. Least squares needs two distinct
            # x values, which a study with a single corpus or a single val on
            # this axis does not have — the points are still worth drawing.
            if ok.sum() >= 3 and np.ptp(xs[ok]) > 0:
                b, a = np.polyfit(xs[ok], ys[ok], 1)
                xf = np.linspace(xs[ok].min(), xs[ok].max(), 2)
                ax.plot(xf, a + b * xf, lw=1.6, color='#333333', alpha=0.75,
                        zorder=2)
            _zero_line(ax, 0.0, 'no better than baseline')
            ax.grid(**GRID)
            note, _ = _rho_line(xs, ys)
            # The distinct-x count, next to n, because they are not the same
            # number and the difference is the whole caveat: g_tt is a property
            # of the corpus and g_vt of the val, so a 10x3 sweep puts 30 points
            # on this axis but only 10 (top) or 3 (bottom) independent values of
            # x. Reading rho's p as though n were 30 is the mistake
            # fit_lift.py's held-out cross-validation exists to avoid.
            nx = int(len(np.unique(xs[ok]))) if ok.any() else 0
            ax.set_title(f'{m}   vs {SIGNAL_LABEL[sig]}\n{note}'
                         f'   [{nx} distinct x]', fontsize=10)
            ax.set_xlabel(f'{SIGNAL_LABEL[sig]}   ({args.gap_metric}, '
                          f'{args.gap_repr})', fontsize=9)
            if c == 0:
                ax.set_ylabel(f'Δ = guided − {args.baseline}   '
                              f'({args.metric})', fontsize=9)
    if not any_pt:
        plt.close(fig)
        print(f'  (nothing to draw for {os.path.basename(path)} — no guided arm '
              f'has a {args.baseline} to compare against)')
        return
    # Two legends, because the two encodings answer different questions: which
    # corpus, and which val. Proxy artists — the real points are one scatter
    # call per cell, so labelling them directly would repeat every entry.
    corpus = [plt.Line2D([], [], marker='o', ls='', color=cmap(i / max(1, len(arms) - 1)),
                         markeredgecolor='#222222', markeredgewidth=0.5,
                         label=_label(res, a)) for i, a in enumerate(arms)]
    valm = [plt.Line2D([], [], marker=MARKERS[j % len(MARKERS)], ls='',
                       color='#777777', markeredgecolor='#222222',
                       markeredgewidth=0.5, label=val_label(res, v))
            for j, v in enumerate(vals)]
    # Outside the axes, not loc='best': the points sit wherever the study puts
    # them, and a legend inside covers the cloud it is describing — including
    # the zero line, which is the one thing every panel is read against.
    leg = axes[0, -1].legend(handles=corpus, fontsize=7, title='training corpus',
                             loc='upper left', bbox_to_anchor=(1.02, 1.0),
                             borderaxespad=0)
    axes[0, -1].add_artist(leg)
    axes[-1, -1].legend(handles=valm, fontsize=7, title='validation block',
                        loc='upper left', bbox_to_anchor=(1.02, 1.0),
                        borderaxespad=0)
    fig.suptitle('lift against distance, every cell pooled\n'
                 'one point per (corpus, val); below the dashed line = guidance '
                 'helped, line = least squares over all cells', fontsize=11)
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}', flush=True)


# ---------------------------------------------------------------------------
# 10 — what the selector actually did
# ---------------------------------------------------------------------------

def selection_records(res):
    """[(method, arm, val, seed, selection dict)] for runs that recorded one."""
    out = []
    primary = val_names(res)[0]
    for r in res['runs']:
        if r.get('selection'):
            out.append((r['method'], r['arm'], r.get('val', primary), r['seed'],
                        r['selection']))
    return out


def _load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def fig_gap_per_epoch(res, arms, vals, args, dirpath):
    """One panel per (corpus, val): the three selections against the epoch axis.

    Writes two figures, one per target, because mixing them was unreadable:

        14a_gap_to_test.png   every line is a distance to TEST — the thing that
                              decides whether the model is any good
        14b_gap_to_val.png    every line is a distance to VAL — what two of the
                              three were aiming at, so it separates "missed the
                              target" from "hit the wrong target"

    A panel is a single cell of the sweep, and holds at most four things:

        grey solid      the full pool — no selection, the starting point
        green dashed    subset chosen vs TEST, offline, once (the oracle floor)
        blue dashed     subset chosen vs this VAL, offline, once
        black line+dots gradient selection, re-chosen every epoch

    The two dashed lines are flat by construction — they are picked before
    training and never revised. So the panel reads as one question: does the
    moving line come down to them? Rows share a y axis, because corpora sit at
    wildly different distances and only within a corpus is a height meaningful.

    14b has no green line: `subset.json` records its subsets' distance to test
    only, which is the quantity it was chosen to minimise. Measuring the
    test-chosen subset against each val would be a different stage.
    """
    recs = [r for r in selection_records(res) if r[4].get('epochs')]
    if not recs:
        print('  (skipping 14a/14b: no run recorded its selections — '
              're-run with RECORD=1)')
        return
    opt_t = (_load_json(os.path.join(args.dir, 'subset.json')) or {}).get('subsets') or {}
    opt_v = (_load_json(os.path.join(args.dir, 'subset_val.json'))
             or {}).get('subsets_by_val') or {}
    metric = recs[0][4].get('metric', args.gap_metric)
    methods = order_methods({r[0] for r in recs})
    live_a = [a for a in arms if any(r[1] == a for r in recs)]
    live_v = [v for v in vals if any(r[2] == v for r in recs)]
    if not live_a or not live_v:
        return
    styles = ['-', '--', ':', '-.']

    for tag, key, pkey, target in (('14a_gap_to_test', 'to_test', 'pool_to_test', 'TEST'),
                                   ('14b_gap_to_val', 'to_val', 'pool_to_val', 'VAL')):
        fig, axes = plt.subplots(
            len(live_a), len(live_v), squeeze=False, sharex=True, sharey='row',
            figsize=(2.7 * len(live_v), 2.35 * len(live_a)), layout='constrained')
        for ri, arm in enumerate(live_a):
            for ci, val in enumerate(live_v):
                ax = axes[ri, ci]
                cell = [r for r in recs if r[1] == arm and r[2] == val]
                if not cell:
                    ax.set_visible(False)
                    continue
                ax.axhline(cell[0][4][pkey]['mean'], color='#999999', lw=1.6,
                           zorder=1)
                if key == 'to_test':
                    try:
                        ax.axhline(opt_t[arm]['subset'][metric]['mean'],
                                   color='#2E7D32', lw=1.7, ls='--', zorder=2)
                    except (KeyError, TypeError):
                        pass
                got = ((opt_v.get(val) or {}).get(arm) or {}).get(
                    'subset_to_test' if key == 'to_test' else 'subset_to_val')
                if got:
                    ax.axhline(got[metric]['mean'], color='#4C72B0', lw=1.7,
                               ls='--', zorder=2)
                for r in cell:
                    ep = sorted(r[4]['epochs'], key=int)
                    ax.plot([int(e) for e in ep],
                            [r[4]['epochs'][e][key]['mean'] for e in ep],
                            marker='o', ms=3.4, lw=1.5, color='#111111',
                            ls=styles[methods.index(r[0]) % len(styles)], zorder=3)
                ax.grid(**GRID)
                ax.tick_params(labelsize=6.5)
                if ri == 0:
                    ax.set_title(val_label(res, val), fontsize=8)
                if ci == 0:
                    ax.set_ylabel(f'{arm}\n{metric} to {target}', fontsize=7)
                if ri == len(live_a) - 1:
                    ax.set_xlabel('epoch', fontsize=7.5)
        handles = [plt.Line2D([], [], color='#999999', lw=1.6, label='full pool'),
                   plt.Line2D([], [], color='#4C72B0', lw=1.7, ls='--',
                              label='subset vs val — picked once')]
        if key == 'to_test':
            handles.insert(1, plt.Line2D([], [], color='#2E7D32', lw=1.7, ls='--',
                                         label='subset vs test — picked once'))
        handles.append(plt.Line2D([], [], color='#111111', lw=1.5, marker='o',
                                  ms=3.4, label='gradient selection — each epoch'))
        if len(methods) > 1:
            handles += [plt.Line2D([], [], color='#111111', lw=1.5,
                                   ls=styles[i % len(styles)], label=m)
                        for i, m in enumerate(methods)]
        axes[0, -1].legend(handles=handles, fontsize=6.5, loc='upper left',
                           bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
        fig.suptitle(f'distance to {target}, per (corpus, val)   |   '
                     'rows = corpus, columns = val\n'
                     'flat = chosen once before training;  moving = re-chosen '
                     'every epoch from gradients', fontsize=11)
        path = os.path.join(dirpath, tag + '.png')
        fig.savefig(path, dpi=140, bbox_inches='tight')
        plt.close(fig)
        print(f'  -> {path}', flush=True)


def oracle_moves(args, metric):
    """{arm: subset→test − full→test} from subset.json, in 10's own units.

    How far the MMD optimum moved the corpus, expressed the same way the panel
    expresses how far the *selector* moved it — so the two are read off one
    axis. Both are now measured with gap.json's bandwidth (`measure_selection`
    reuses it), without which they would be distances under different kernels
    and not comparable at all.

    Each is differenced against its own pool→test rather than a shared one: the
    two stages subsample the pool differently, and the movement is what is being
    compared, not the absolute distance.
    """
    path = os.path.join(args.dir, 'subset.json')
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as f:
            doc = json.load(f)
    except ValueError:
        return {}
    out = {}
    for arm, v in (doc.get('subsets') or {}).items():
        try:
            full = v['full'][metric]['mean']
            sub = v['subset'][metric]['mean']
        except (KeyError, TypeError):
            continue
        if np.isfinite(full) and np.isfinite(sub):
            out[arm] = float(sub - full)
    return out


def fig_selection_moves(res, delta, arms, vals, methods, args, path):
    """Per epoch: how far the selector moved the corpus, relative to its pool.

    Plotted as `selected→test − pool→test` rather than the raw distance, because
    the corpora sit at wildly different distances from test — electricity at
    0.040, ETTm1 at 0.008 — and on one raw axis the near ones are a flat line at
    the bottom and their movement, which is the entire subject of the figure, is
    invisible. Zero is the pool the windows were drawn from; **below zero is
    selection moving the training distribution toward test**, above is away from
    it.

    Colour is the training corpus and is consistent across panels, so a corpus
    that behaves differently under two selectors can be followed between them.

    The right panel pairs the two halves: how much gap a run closed by its last
    epoch, against the lift it actually produced. That scatter is the mechanism
    claim in one place — if guidance works *by* closing the distributional gap,
    it slopes down. If it does not, guidance is helping for some other reason,
    and the gap signals in 11 are proxies for something rather than the cause.
    """
    oracles = oracle_moves(args, args.gap_metric)
    recs = selection_records(res)
    if not recs:
        print('  (skipping 10_selection_moves.png: no run recorded its '
              'selections — re-run with `run_source.py --record_selection`)')
        return
    guided = [r for r in recs if r[0] in methods]
    if not guided:
        print('  (skipping 10_selection_moves.png: only unguided arms recorded)')
        return

    ms = order_methods({r[0] for r in guided})
    fig, axes = plt.subplots(1, len(ms) + 1, squeeze=False,
                             figsize=(4.7 * (len(ms) + 1), 4.6),
                             layout='constrained')
    cmap = plt.get_cmap('tab10')
    ai = {a: i for i, a in enumerate(arms)}
    vi = {v: i for i, v in enumerate(vals)}
    closed_x, lift_y, lift_c = [], [], []

    def _ep(sel, e):
        d = sel['epochs']
        return d[str(e)] if str(e) in d else d[e]

    for c, m in enumerate(ms):
        ax = axes[0, c]
        for (_, a, v, seed, sel) in [r for r in guided if r[0] == m]:
            eps = sorted(int(e) for e in sel['epochs'])
            if not eps:
                continue
            pool = sel['pool_to_test']['mean']
            y = [_ep(sel, e)['to_test']['mean'] - pool for e in eps]
            col = cmap(ai.get(a, 0) % 10)
            # One line style per val, so a corpus's four runs stay one colour and
            # are still separable.
            ls = ['-', '--', ':', '-.'][vi.get(v, 0) % 4]
            ax.plot(eps, y, marker='o', ms=3.5, lw=1.3, color=col, ls=ls)
            if a in ai and v in vi and m in delta:
                d = delta[m][ai[a], vi[v]]
                if np.isfinite(d):
                    closed_x.append(-y[-1])      # > 0 = ended closer to test
                    lift_y.append(d)
                    lift_c.append(m)
        ax.axhline(0, color='#333333', lw=1.2, ls='--')
        # The MMD optimum for the same corpus and the same keep-fraction: the
        # floor a selector could reach if distribution matching to test were the
        # whole objective and it could see test. A selector's curve sitting well
        # above its corpus's line is selecting on something other than
        # distributional closeness — which is not by itself wrong, but it is the
        # thing this figure can say.
        for a, dv in oracles.items():
            if a in ai:
                ax.axhline(dv, color=cmap(ai[a] % 10), lw=1.1, ls=(0, (1, 2)),
                           alpha=0.9)
        ax.set_title(f'{m}', fontsize=11)
        ax.set_xlabel('epoch')
        ax.grid(**GRID)
        if c == 0:
            ax.set_ylabel('selected→test  −  pool→test\n'
                          f'({args.gap_metric};  below 0 = moved toward test)',
                          fontsize=9)
    handles = [plt.Line2D([], [], color=cmap(ai[a] % 10), lw=2, label=a)
               for a in arms if a in ai]
    handles += [plt.Line2D([], [], color='#777777', lw=1.2,
                           ls=['-', '--', ':', '-.'][vi[v] % 4],
                           label=val_label(res, v)) for v in vals]
    if oracles:
        handles += [plt.Line2D([], [], color='#333333', lw=1.1, ls=(0, (1, 2)),
                               label='MMD optimum (subset.json)')]
    axes[0, 0].legend(handles=handles, fontsize=6.5, ncol=2, loc='best',
                      title='corpus / val')

    ax = axes[0, -1]
    for m in ms:
        xs = [x for x, k in zip(closed_x, lift_c) if k == m]
        ys = [y for y, k in zip(lift_y, lift_c) if k == m]
        if xs:
            ax.scatter(xs, ys, s=46, alpha=0.85, label=m,
                       color=color(m, ms.index(m)))
    ax.axhline(0, color='#333333', lw=1.1, ls='--')
    ax.axvline(0, color='#888888', lw=1.0, ls=':')
    note, st = _rho_line(np.array(closed_x), np.array(lift_y))
    verdict = ('the gap the selector closed does not explain the lift'
               if st is None or st[1] > 0.05 else
               'closing the gap goes with more lift' if st[0] < 0 else
               'closing the gap goes with LESS lift')
    ax.set_xlabel('gap closed by the last epoch\n'
                  '(pool→test − selected→test;  > 0 = ended closer to test)')
    ax.set_ylabel(f'Δ vs {args.baseline}')
    ax.set_title(f'does closing the gap pay?\n{note}\n{verdict}', fontsize=9)
    ax.grid(**GRID)
    if closed_x:
        ax.legend(fontsize=8)

    fig.suptitle('what the selector did to the training distribution   '
                 '(left: movement per epoch;  right: did that movement pay?)',
                 fontsize=11)
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}', flush=True)


# ---------------------------------------------------------------------------
# 11 — can a distance decide it for us?
# ---------------------------------------------------------------------------

def best_threshold(sig, lift):
    """The single split on `sig` that best predicts sign(lift), and its accuracy.

    A stump, deliberately: the claim being tested is "a practitioner could look
    at one distance and decide whether to bother", and a stump is that claim
    exactly. `base` is the majority-class rate — the accuracy of ignoring the
    signal and always giving the same answer — which is what any accuracy here
    has to beat to mean anything.
    """
    ok = np.isfinite(sig) & np.isfinite(lift)
    x, y = sig[ok], (lift[ok] < 0)          # True = guidance helped
    if len(x) < 4 or y.all() or (~y).all():
        return None
    base = max(y.mean(), 1 - y.mean())
    best = None
    for t in np.unique(x):
        for direction in (+1, -1):
            pred = (x < t) if direction > 0 else (x > t)
            acc = (pred == y).mean()
            if best is None or acc > best[0]:
                best = (acc, float(t), direction)
    acc, t, direction = best
    return dict(acc=float(acc), threshold=t, direction=int(direction),
                base=float(base), n=int(len(x)), helped=int(y.sum()))


def fig_predictor(gaps, delta, ratio, methods, args, path):
    """Every signal against lift, with the best stump on each.

    One panel per signal, points are cells pooled over the guided methods (shape
    by method). The title carries what the stump achieved and what guessing would
    have achieved; a signal whose accuracy does not clear its own base rate by a
    visible margin has not predicted anything, and saying so is most of the value
    of this figure.
    """
    sigs = ['g_vt', 'g_tt', 'g_tv', 'align', 'vt_rel', 'detour']
    ncol = 3
    nrow = int(np.ceil(len(sigs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, squeeze=False,
                             figsize=(5.0 * ncol, 4.0 * nrow),
                             layout='constrained')
    markers = ['o', 's', '^', 'D', 'v']
    summary = {}
    for k, sig in enumerate(sigs):
        ax = axes[k // ncol, k % ncol]
        xs, ys = [], []
        for mi, m in enumerate(methods):
            X, Y = gaps[sig].ravel(), delta[m].ravel()
            ok = np.isfinite(X) & np.isfinite(Y)
            if not ok.any():
                continue
            xs.append(X[ok]); ys.append(Y[ok])
            cols = [HELP_COLOR if v < 0 else HURT_COLOR for v in Y[ok]]
            ax.scatter(X[ok], Y[ok], s=46, c=cols, marker=markers[mi % len(markers)],
                       alpha=0.85, edgecolors='none', label=m)
        if not xs:
            ax.set_axis_off()
            continue
        X, Y = np.concatenate(xs), np.concatenate(ys)
        st = best_threshold(X, Y)
        summary[sig] = st
        ax.axhline(0, color='#333333', lw=1.1, ls='--')
        head = SIGNAL_LABEL[sig]
        if st:
            ax.axvline(st['threshold'], color='#1a1a1a', lw=1.2, ls=':')
            side = '<' if st['direction'] > 0 else '>'
            head += (f'\nrule: helps when signal {side} {st["threshold"]:.4g}'
                     f'   acc {st["acc"]:.0%} vs {st["base"]:.0%} guessing'
                     f'   (n={st["n"]})')
        else:
            note, _ = _rho_line(X, Y)
            head += f'\n{note} — no split (one class, or too few cells)'
        ax.set_title(head, fontsize=9)
        ax.set_xlabel(f'{args.gap_metric} on `{args.gap_repr}` windows', fontsize=8)
        ax.grid(**GRID)
        if k % ncol == 0:
            ax.set_ylabel(f'Δ = guided − {args.baseline}')
    for k in range(len(sigs), nrow * ncol):
        axes[k // ncol, k % ncol].set_axis_off()

    handles = [plt.Line2D([], [], marker='o', ls='', color=HELP_COLOR,
                          label='guidance helped (Δ < 0)'),
               plt.Line2D([], [], marker='o', ls='', color=HURT_COLOR,
                          label='guidance hurt (Δ > 0)')]
    handles += [plt.Line2D([], [], marker=markers[i % len(markers)], ls='',
                           color='#666666', label=m)
                for i, m in enumerate(methods)]
    axes[0, -1].legend(handles=handles, fontsize=7, loc='best')
    fig.suptitle('can a distance decide whether to bother with guided training?\n'
                 'each point is one (corpus, val) cell;  the dotted line is the '
                 'best single threshold on that signal', fontsize=11)
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}', flush=True)
    return summary


# ---------------------------------------------------------------------------
# 12 — the whole sweep at once
# ---------------------------------------------------------------------------

def fig_map(gaps, delta, arms, vals, methods, res, args, path):
    """corpus x val heatmap of lift, one per method, with the gaps in the margins.

    Diverging around zero so the sign reads at a glance: green cells are where
    guidance beat the baseline. The strips are the two one-dimensional signals —
    each val's distance to test along the top, each corpus's distance to test
    down the side — so a gradient in the heatmap can be checked against them
    without leaving the figure.
    """
    lim = np.nanmax([np.nanmax(np.abs(delta[m])) for m in methods
                     if np.isfinite(delta[m]).any()] or [1.0])
    cmap = plt.get_cmap('RdYlGn_r')
    fig, axes = plt.subplots(
        2, len(methods) + 1, squeeze=False,
        figsize=(max(4.4, 0.62 * len(vals) + 2.6) * len(methods) + 1.6,
                 0.46 * len(arms) + 4.4),
        gridspec_kw=dict(height_ratios=[1, 4],
                         width_ratios=[1] * len(methods) + [0.16]),
        layout='constrained')

    for c, m in enumerate(methods):
        top, ax = axes[0, c], axes[1, c]
        top.plot(np.arange(len(vals)), gaps['g_vt'][0, :], marker='o', ms=4,
                 lw=1.3, color='#1a1a1a')
        top.set_xlim(-0.5, len(vals) - 0.5)
        top.set_xticks([])
        top.grid(**GRID)
        if c == 0:
            top.set_ylabel('val→test', fontsize=8)
        top.set_title(m, fontsize=11)

        im = ax.imshow(delta[m], aspect='auto', cmap=cmap, vmin=-lim, vmax=lim)
        ax.set_xticks(np.arange(len(vals)))
        ax.set_xticklabels([val_label(res, v) for v in vals], rotation=45,
                           ha='right', fontsize=8)
        ax.set_yticks(np.arange(len(arms)))
        ax.set_yticklabels([f'{a}   [{gaps["g_tt"][i, 0]:.4g}]'
                            for i, a in enumerate(arms)] if c == 0 else [],
                           fontsize=8)
        for i, j in itertools.product(range(len(arms)), range(len(vals))):
            v = delta[m][i, j]
            if np.isfinite(v):
                ax.text(j, i, f'{v:+.4f}', ha='center', va='center', fontsize=6.5,
                        color='#111111')
        if c == 0:
            ax.set_ylabel('training corpus   [train→test]', fontsize=9)

    axes[0, -1].set_axis_off()
    fig.colorbar(im, cax=axes[1, -1], label=f'Δ = guided − {args.baseline}'
                                            f'   (green = guidance helped)')
    t = res['test']
    fig.suptitle(f'lift over {args.baseline} across the sweep   test '
                 f'{t["data"]}:{t["column"]} {t["label"]}   |   '
                 f'{args.summary} test {args.metric}', fontsize=11)
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}', flush=True)


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------

def print_report(gaps, delta, ratio, npairs, arms, vals, methods, res, args,
                 stumps):
    t = res['test']
    key = f'{args.summary}_test_{args.metric}'
    print(f'\n=== lift over `{args.baseline}` — test {t["data"]}:{t["column"]} '
          f'{t["label"]}, {len(arms)} corpora x {len(vals)} vals ===')
    print(f'y = {key}   gap = {args.gap_metric} on `{args.gap_repr}` windows')
    seeds = sorted({r['seed'] for r in res['runs']})
    print(f'seeds: {seeds}' + ('   (one seed — no error bar; a small lift here '
                               'is indistinguishable from seed noise)'
                               if len(seeds) < 2 else ''))
    shared = shared_model_methods(res)
    if args.baseline in shared:
        print(f'`{args.baseline}` trained one model per corpus and every val '
              'scored it, so the comparison at each val is guided-vs-unguided '
              'with the epoch-picking signal held identical. That is the paired '
              'comparison you want.')

    for m in methods:
        D, R, N = delta[m], ratio[m], npairs[m]
        ok = np.isfinite(D)
        if not ok.any():
            print(f'\n{m}: no cell has both a {m} and a {args.baseline} run')
            continue
        won = int((D[ok] < 0).sum())
        print(f'\n{m}:  helped in {won}/{ok.sum()} cells '
              f'({won / ok.sum():.0%})   '
              f'median Δ {np.nanmedian(D[ok]):+.5f}   '
              f'median ratio {np.nanmedian(R[np.isfinite(R)]):.4f}   '
              f'best Δ {np.nanmin(D[ok]):+.5f}   worst {np.nanmax(D[ok]):+.5f}')
        for sig in ('g_vt', 'g_tt', 'g_tv', 'align', 'vt_rel', 'detour'):
            note, st = _rho_line(gaps[sig].ravel(), D.ravel())
            flag = ''
            if st and st[1] < 0.05:
                flag = '   <- significant at 0.05'
            print(f'    Δ vs {SIGNAL_LABEL[sig]:<46} {note}{flag}')
            shape = shape_note(gaps[sig].ravel(), D.ravel())
            if shape and 'INTERIOR' in shape:
                print(f'        {shape}')

    if stumps:
        print('\nsingle-threshold rules over all guided cells '
              '(does a distance decide it?):')
        for sig, st in stumps.items():
            if not st:
                print(f'    {SIGNAL_LABEL[sig]:<46} no split possible')
                continue
            side = '<' if st['direction'] > 0 else '>'
            edge = st['acc'] - st['base']
            verdict = ('useful' if edge >= 0.15 else
                       'no better than guessing' if edge <= 0.02 else 'weak')
            print(f'    {SIGNAL_LABEL[sig]:<46} helps when {side} '
                  f'{st["threshold"]:<10.4g} acc {st["acc"]:.0%} vs '
                  f'{st["base"]:.0%}  ({verdict})')
        print('  A rule is only worth anything if its accuracy clears the '
              'guessing column by a margin that survives more seeds. With '
              f'{len(vals) * len(arms)} cells, treat anything under ~15 points '
              'as noise.')


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(
        description='Lift over baseline vs the train/val/test distribution gaps')
    p.add_argument('--dir', type=str, required=True,
                   help='Directory holding gap.json and results.json.')
    p.add_argument('--metric', type=str, default='mse', choices=['mse', 'mae'])
    p.add_argument('--summary', type=str, default='selected',
                   choices=['selected', 'final', 'oracle'],
                   help='selected = test at the epoch val chose (the honest '
                        'number, and the one whose lift means anything); final = '
                        'last epoch; oracle = best epoch.')
    p.add_argument('--baseline', type=str, default='baseline',
                   help='The method every other one is measured against. `full` '
                        '(no selection at all) isolates the effect of selecting; '
                        '`baseline` (random half) isolates the effect of '
                        'selecting *well*, which is usually the question.')
    p.add_argument('--methods', type=str, nargs='+', default=None,
                   help='Which guided methods to plot. Default: every one in the '
                        'file except the baseline.')
    p.add_argument('--gap_repr', type=str, default='revin')
    p.add_argument('--gap_metric', type=str, default='mmd2')
    return p.parse_args()


def main():
    args = build_args()
    gap, res = load(args.dir)
    vals = val_names(res)
    arms = res['arms']
    present = {r['method'] for r in res['runs']}
    # Drawn before the baseline check, because it needs no baseline: it compares
    # three *selections* of the same pool, not three losses, so it is readable
    # from a directory where only the selectors have been trained.
    fig_gap_per_epoch(res, arms, vals, args, args.dir)
    if args.baseline not in present:
        raise SystemExit(
            f'no `{args.baseline}` runs in {args.dir} — there is nothing to '
            f'measure lift against. Present: {sorted(present)}. Train it with '
            f'`run_source.py --methods {args.baseline} ...` into this same '
            'directory, or pass --baseline with one of the above.')
    methods = order_methods(args.methods or (present - {args.baseline}))
    missing = [m for m in methods if m not in present]
    if missing:
        raise SystemExit(f'--methods {missing}: not in {args.dir}; '
                         f'have {sorted(present)}')
    if not methods:
        raise SystemExit(
            f'only `{args.baseline}` was run, so there is no lift to plot. Add a '
            'guided method: `run_source.py --methods greats saga ...`')

    key = f'{args.summary}_test_{args.metric}'
    gaps = gap_signals(gap, arms, vals, args.gap_repr, args.gap_metric)
    delta, ratio, npairs = lift_grids(res, key, arms, vals, methods, args.baseline)

    fig_lift_vs_valgap(gaps, delta, arms, vals, methods, res, args,
                       os.path.join(args.dir, '08_lift_vs_valgap.png'))
    fig_lift_vs_traingap(gaps, delta, arms, vals, methods, res, args,
                         os.path.join(args.dir, '09_lift_vs_traingap.png'))
    fig_selection_moves(res, delta, arms, vals, methods, args,
                        os.path.join(args.dir, '10_selection_moves.png'))
    stumps = fig_predictor(gaps, delta, ratio, methods, args,
                           os.path.join(args.dir, '11_predictor.png'))
    fig_map(gaps, delta, arms, vals, methods, res, args,
            os.path.join(args.dir, '12_map.png'))
    fig_lift_vs_gap(gaps, delta, arms, vals, methods, res, args,
                    os.path.join(args.dir, '13_lift_vs_gap.png'))
    print_report(gaps, delta, ratio, npairs, arms, vals, methods, res, args, stumps)


if __name__ == '__main__':
    main()
