#!/usr/bin/env python3
"""Step 5: fit lift = f(train→test, val→test, ...) and find out if it generalises.

`plot_lift.py` shows the relationships one at a time. This fits them jointly —
a function of the distribution gaps that predicts how much guided training beats
the baseline — and then, which is the whole point, checks whether that function
survives being asked about a corpus or a val block it was not fitted on.

    y = f(g_tt, g_vt, g_tv, ...)      y = guided − baseline   (negative = helped)

The trap this file exists to avoid
----------------------------------
A grid of A corpora x V vals has A*V cells, and it is very tempting to fit A*V
points and quote R². That number is close to meaningless here, because the cells
are not independent in the way OLS assumes:

    g_tt is a property of the CORPUS  — all V cells of one corpus share it
    g_vt is a property of the VAL     — all A cells of one val share it

So a 32-cell grid carries 8 independent values of `g_tt` and 4 of `g_vt`. Fitting
a coefficient on `g_tt` from 32 rows and reporting its standard error as though
n=32 overstates the precision by about sqrt(V). The in-sample R² of a quadratic
on 32 correlated points will look wonderful and mean nothing.

What this file reports instead, and what you should quote:

    R2_in     in-sample. Printed only so you can see how far it overstates.
    R2_corpus leave-ONE-CORPUS-out: refit without one corpus entirely, predict
              its cells. This is the number that answers "given a new corpus I
              have never trained on, can I predict whether guidance will help?"
    R2_val    leave-ONE-VAL-out: the same for a val block. Answers "given a new
              candidate validation set, can I predict it?"

Both CV scores are R² against the mean of the held-out data, so **negative means
the model is worse than having fitted nothing at all** — a completely normal
outcome with 8 corpora, and much more informative than a flattering R2_in.

A model that does well on R2_val and badly on R2_corpus has learned the corpus
axis and is interpolating along the val axis for free; that is the expected
result if the effect really is a corpus effect, and it is worth knowing rather
than hiding.

Candidate functional forms
--------------------------
Deliberately small and ordered by complexity, because with 8 corpora there is
room for about two free parameters before the CV collapses:

    mean            intercept only — the null every other model must beat
    g_tt            distance from the corpus to test, alone
    g_vt            distance from the val to test, alone
    g_tt + g_vt     additive, the form the question is usually posed in
    g_tt * g_vt     ...plus their interaction: does a good val matter more on a
                    distant corpus?
    g_tt + g_tt^2   a hump in the corpus axis — the demo sweep suggested lift
                    peaks at intermediate distance, and a linear term cannot see
                    that at all
    log             the same additive form on log distances. Distances here span
                    an order of magnitude, so log is often the natural scale and
                    costs no extra parameters.
    triangle        all three sides at once, on logs.

Usage
-----
    python fit_lift.py --dir ./ablation/src_ETTh1_chOT_valP4-P8x4_testP9
    python fit_lift.py --dir ./ablation/... --response ratio
    python fit_lift.py --dir ./ablation/... --methods greats
"""

import os
import sys
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MODEL_DIR)

from plot_source import load, val_names, val_label, color, order_methods, _label
from plot_lift import gap_signals, lift_grids, SIGNAL_LABEL, GRID


# ---------------------------------------------------------------------------
# Design matrices
# ---------------------------------------------------------------------------

def _safe_log(x):
    """log of a distance, with the non-positive values MMD^2 legitimately produces.

    The unbiased MMD^2 estimator goes below zero when two samples are
    indistinguishable at the sample size used, so `log` is not defined on the
    whole column. Shifting by the smallest positive value keeps the ordering and
    the scale, and never invents a finite number where the estimate was missing.
    """
    x = np.asarray(x, dtype=float)
    pos = x[np.isfinite(x) & (x > 0)]
    floor = (pos.min() if len(pos) else 1.0) * 0.5
    return np.log(np.maximum(x, floor))


MODELS = {
    'mean':        lambda s: np.zeros((len(s['g_tt']), 0)),
    'g_tt':        lambda s: np.c_[s['g_tt']],
    'g_vt':        lambda s: np.c_[s['g_vt']],
    'g_tt+g_vt':   lambda s: np.c_[s['g_tt'], s['g_vt']],
    'g_tt*g_vt':   lambda s: np.c_[s['g_tt'], s['g_vt'], s['g_tt'] * s['g_vt']],
    'g_tt+g_tt^2': lambda s: np.c_[s['g_tt'], s['g_tt'] ** 2],
    'g_tt+g_tt^2+g_vt':
                   lambda s: np.c_[s['g_tt'], s['g_tt'] ** 2, s['g_vt']],
    'log':         lambda s: np.c_[_safe_log(s['g_tt']), _safe_log(s['g_vt'])],
    'triangle':    lambda s: np.c_[_safe_log(s['g_tt']), _safe_log(s['g_vt']),
                                   _safe_log(s['g_tv'])],
}

TERMS = {
    'mean': [],
    'g_tt': ['g_tt'],
    'g_vt': ['g_vt'],
    'g_tt+g_vt': ['g_tt', 'g_vt'],
    'g_tt*g_vt': ['g_tt', 'g_vt', 'g_tt:g_vt'],
    'g_tt+g_tt^2': ['g_tt', 'g_tt^2'],
    'g_tt+g_tt^2+g_vt': ['g_tt', 'g_tt^2', 'g_vt'],
    'log': ['log g_tt', 'log g_vt'],
    'triangle': ['log g_tt', 'log g_vt', 'log g_tv'],
}


def fit_ols(X, y):
    """(beta, se, resid) with an intercept prepended. None if underdetermined."""
    A = np.c_[np.ones(len(y)), X]
    if A.shape[0] <= A.shape[1]:
        return None
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    dof = A.shape[0] - A.shape[1]
    if dof <= 0:
        return beta, np.full(len(beta), np.nan), resid
    s2 = float(resid @ resid) / dof
    try:
        cov = s2 * np.linalg.pinv(A.T @ A)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(len(beta), np.nan)
    return beta, se, resid


def _r2(y, pred):
    ss_tot = float(((y - y.mean()) ** 2).sum())
    if ss_tot <= 0:
        return np.nan
    return 1.0 - float(((y - pred) ** 2).sum()) / ss_tot


def grouped_cv_r2(build, s, y, groups):
    """Leave-one-group-out R², the group being a whole corpus or a whole val.

    Leave-one-*cell*-out would be the usual thing and would be wrong here: the
    held-out cell's corpus still contributes V-1 other cells to the fit, all of
    them carrying its exact `g_tt`, so the model has already seen the predictor
    it is being tested on. Holding out the entire group is what makes the score
    an answer to "a corpus I have never trained on".
    """
    pred = np.full(len(y), np.nan)
    for g in np.unique(groups):
        tr, te = groups != g, groups == g
        if tr.sum() < 3 or not te.any():
            return np.nan
        Xtr = build({k: v[tr] for k, v in s.items()})
        Xte = build({k: v[te] for k, v in s.items()})
        got = fit_ols(Xtr, y[tr])
        if got is None:
            return np.nan
        beta = got[0]
        pred[te] = np.c_[np.ones(te.sum()), Xte] @ beta
    ok = np.isfinite(pred)
    return _r2(y[ok], pred[ok]) if ok.sum() > 2 else np.nan


def sign_accuracy(pred, y):
    """How often the fit calls 'guidance helps' right, and the majority-rate."""
    ok = np.isfinite(pred) & np.isfinite(y)
    if ok.sum() < 4:
        return None
    helped = y[ok] < 0
    if helped.all() or (~helped).all():
        return None
    acc = float(((pred[ok] < 0) == helped).mean())
    base = float(max(helped.mean(), 1 - helped.mean()))
    return acc, base


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------

def flatten(gaps, grid, arms, vals):
    """The grid as one row per cell, with the group labels the CV needs."""
    A, V = len(arms), len(vals)
    s = {k: v.ravel() for k, v in gaps.items()}
    y = grid.ravel()
    ga = np.repeat(np.arange(A), V)
    gv = np.tile(np.arange(V), A)
    ok = np.isfinite(y) & np.isfinite(s['g_tt']) & np.isfinite(s['g_vt'])
    return ({k: v[ok] for k, v in s.items()}, y[ok], ga[ok], gv[ok])


def fit_all(s, y, ga, gv):
    rows = []
    for name, build in MODELS.items():
        X = build(s)
        got = fit_ols(X, y)
        if got is None:
            continue
        beta, se, resid = got
        pred = np.c_[np.ones(len(y)), X] @ beta
        rows.append(dict(
            name=name, beta=beta, se=se, terms=TERMS[name],
            r2_in=_r2(y, pred),
            r2_corpus=grouped_cv_r2(build, s, y, ga),
            r2_val=grouped_cv_r2(build, s, y, gv),
            acc=sign_accuracy(pred, y),
            n=len(y), n_corpus=len(np.unique(ga)), n_val=len(np.unique(gv)),
        ))
    return rows


def print_fits(method, rows, args):
    if not rows:
        print(f'\n{method}: nothing to fit')
        return
    n, nc, nv = rows[0]['n'], rows[0]['n_corpus'], rows[0]['n_val']
    print(f'\n=== {method} — {n} cells from {nc} corpora x {nv} vals ===')
    print(f'response: {args.response}   (negative/below 1 = guidance beat '
          f'`{args.baseline}`)')
    print(f'{"model":<20}{"R2_in":>8}{"R2_corpus":>11}{"R2_val":>9}'
          f'{"sign acc":>10}{"  vs guess":>11}   terms')
    print('-' * 96)
    for r in sorted(rows, key=lambda r: -(r['r2_corpus'] if np.isfinite(r['r2_corpus'])
                                          else -9)):
        acc = f'{r["acc"][0]:.0%}' if r['acc'] else '—'
        base = f'{r["acc"][1]:.0%}' if r['acc'] else '—'
        terms = ', '.join(f'{t}={b:+.4g}' for t, b in
                          zip(r['terms'], r['beta'][1:])) or '(intercept only)'
        print(f'{r["name"]:<20}{r["r2_in"]:>8.3f}'
              f'{r["r2_corpus"]:>11.3f}{r["r2_val"]:>9.3f}'
              f'{acc:>10}{base:>11}   {terms}')
    print('-' * 96)

    best = max((r for r in rows if np.isfinite(r['r2_corpus'])),
               key=lambda r: r['r2_corpus'], default=None)
    if best is None or best['name'] == 'mean' or best['r2_corpus'] <= 0:
        print('NO model beats the mean on held-out corpora (R2_corpus <= 0).')
        print('  The gaps do not predict the lift for a corpus the fit has not '
              'seen. With ' + f'{nc} corpora that is a weak test, not a verdict — '
              'but it does mean nothing here is ready to be used as a rule.')
    else:
        print(f'BEST on held-out corpora: `{best["name"]}`  '
              f'R2_corpus={best["r2_corpus"]:.3f}')
        for t, b, e in zip(best['terms'], best['beta'][1:], best['se'][1:]):
            z = abs(b / e) if np.isfinite(e) and e > 0 else np.nan
            mark = '  (within noise)' if np.isfinite(z) and z < 2 else ''
            print(f'    {t:<14} {b:+.5g}  ± {e:.3g}{mark}')
        print(f'  Standard errors above treat the {n} cells as independent. They '
              f'are not — `g_tt` takes only {nc} distinct values and `g_vt` only '
              f'{nv} — so read them as optimistic by roughly sqrt of the number '
              'of cells per group, and trust R2_corpus over any of them.')
    top_in = max(rows, key=lambda r: r['r2_in'])
    if np.isfinite(top_in['r2_corpus']) and top_in['r2_in'] - top_in['r2_corpus'] > 0.3:
        print(f'  NB `{top_in["name"]}` fits in-sample at R2={top_in["r2_in"]:.2f} '
              f'but scores {top_in["r2_corpus"]:.2f} on held-out corpora — that '
              'gap is the overfitting this design is prone to, in one line.')


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_surface(gaps, delta, arms, vals, methods, res, args, path, fits):
    """The fitted surface over (train→test, val→test), with the cells on top.

    Contours are the model's prediction; dots are what actually happened, on the
    same colour scale, so a dot whose colour disagrees with the contour under it
    is a cell the model gets wrong. The model drawn is whichever scored best on
    held-out corpora — not the best in-sample fit, which would be the prettiest
    picture and the least honest one.
    """
    fig, axes = plt.subplots(1, len(methods), squeeze=False,
                             figsize=(5.6 * len(methods), 4.8),
                             layout='constrained')
    lim = np.nanmax([np.nanmax(np.abs(delta[m])) for m in methods
                     if np.isfinite(delta[m]).any()] or [1.0])
    cmap = plt.get_cmap('RdYlGn_r')
    for c, m in enumerate(methods):
        ax = axes[0, c]
        s, y, ga, gv = flatten(gaps, delta[m], arms, vals)
        rows = fits.get(m) or []
        best = max((r for r in rows if np.isfinite(r['r2_corpus'])
                    and r['name'] != 'mean'),
                   key=lambda r: r['r2_corpus'], default=None)
        if len(y) and best is not None:
            gx = np.linspace(np.nanmin(s['g_tt']), np.nanmax(s['g_tt']), 60)
            gy = np.linspace(np.nanmin(s['g_vt']), np.nanmax(s['g_vt']), 60)
            GX, GY = np.meshgrid(gx, gy)
            probe = {k: np.full(GX.size, np.nanmean(v)) for k, v in s.items()}
            probe['g_tt'], probe['g_vt'] = GX.ravel(), GY.ravel()
            probe['g_tv'] = GX.ravel()          # unknown off-grid; hold at g_tt
            Z = (np.c_[np.ones(GX.size), MODELS[best['name']](probe)]
                 @ best['beta']).reshape(GX.shape)
            cf = ax.contourf(GX, GY, Z, levels=14, cmap=cmap, vmin=-lim, vmax=lim,
                             alpha=0.75)
            ax.contour(GX, GY, Z, levels=[0], colors='#111111', linewidths=1.6)
            ax.set_title(f'{m}   model `{best["name"]}`\n'
                         f'R2_corpus={best["r2_corpus"]:.2f}   '
                         f'R2_val={best["r2_val"]:.2f}   '
                         f'(black line = predicted break-even)', fontsize=9)
        else:
            ax.set_title(f'{m}   (no model beat the mean)', fontsize=9)
        if len(y):
            ax.scatter(s['g_tt'], s['g_vt'], c=y, cmap=cmap, vmin=-lim, vmax=lim,
                       s=90, edgecolors='#111111', linewidths=0.7, zorder=5)
        ax.set_xlabel(f'train → test   ({args.gap_metric})')
        if c == 0:
            ax.set_ylabel(f'val → test   ({args.gap_metric})')
        ax.grid(**GRID)
    fig.colorbar(plt.cm.ScalarMappable(cmap=cmap,
                                       norm=plt.Normalize(-lim, lim)),
                 ax=axes[0, -1], label=f'{args.response} vs {args.baseline}'
                                       '   (green = guidance helped)')
    fig.suptitle('fitted lift surface over the two distances   '
                 '(contours = model, dots = measured cells)', fontsize=11)
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}', flush=True)


def fig_model_compare(fits, methods, args, path):
    """Held-out R² per model — the figure that says which form to believe.

    Bars below zero are models that would have been beaten by predicting the
    mean of the held-out group. On a grid this size most of them usually are, and
    seeing that as a wall of negative bars is the correct impression to come away
    with.
    """
    names = [n for n in MODELS if n != 'mean']
    fig, axes = plt.subplots(1, len(methods), squeeze=False, sharey=True,
                             figsize=(4.6 * len(methods), 4.6),
                             layout='constrained')
    w = 0.38
    x = np.arange(len(names))
    for c, m in enumerate(methods):
        ax = axes[0, c]
        rows = {r['name']: r for r in (fits.get(m) or [])}
        rc = [rows[n]['r2_corpus'] if n in rows else np.nan for n in names]
        rv = [rows[n]['r2_val'] if n in rows else np.nan for n in names]
        ax.bar(x - w / 2, rc, w, label='held-out corpus', color='#4C72B0')
        ax.bar(x + w / 2, rv, w, label='held-out val', color='#DD8452')
        ax.axhline(0, color='#111111', lw=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
        ax.set_title(m, fontsize=10)
        ax.grid(axis='y', **GRID)
        if c == 0:
            ax.set_ylabel('cross-validated R²\n(below 0 = worse than the mean)')
            ax.legend(fontsize=8)
    fig.suptitle('which functional form survives being asked about data it was '
                 'not fitted on?', fontsize=11)
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}', flush=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(
        description='Fit lift = f(distribution gaps) and cross-validate it')
    p.add_argument('--dir', type=str, required=True)
    p.add_argument('--metric', type=str, default='mse', choices=['mse', 'mae'])
    p.add_argument('--summary', type=str, default='selected',
                   choices=['selected', 'final', 'oracle'])
    p.add_argument('--response', type=str, default='delta',
                   choices=['delta', 'ratio', 'logratio'],
                   help='delta = guided − baseline (metric units); ratio = '
                        'guided / baseline (scale-free, the right one when the '
                        'corpora sit at very different loss levels); logratio = '
                        'log of that, which makes a proportional effect additive '
                        'and is usually the best-behaved response here.')
    p.add_argument('--baseline', type=str, default='baseline')
    p.add_argument('--methods', type=str, nargs='+', default=None)
    p.add_argument('--gap_repr', type=str, default='revin')
    p.add_argument('--gap_metric', type=str, default='mmd2')
    return p.parse_args()


def main():
    args = build_args()
    gap, res = load(args.dir)
    vals, arms = val_names(res), res['arms']
    present = {r['method'] for r in res['runs']}
    if args.baseline not in present:
        raise SystemExit(f'no `{args.baseline}` runs in {args.dir}; '
                         f'have {sorted(present)}')
    methods = order_methods(args.methods or (present - {args.baseline}))
    if not methods:
        raise SystemExit('no guided method to fit — there is no lift without one')
    if len(arms) < 4:
        print(f'WARNING: {len(arms)} training corpora. Leave-one-corpus-out needs '
              'the remaining ones to fit on, so R2_corpus below is nearly '
              'meaningless under about 5. Add corpora before reading it.')
    if len(vals) < 3:
        print(f'WARNING: {len(vals)} val blocks — R2_val will be similarly thin.')

    key = f'{args.summary}_test_{args.metric}'
    gaps = gap_signals(gap, arms, vals, args.gap_repr, args.gap_metric)
    delta, ratio, _ = lift_grids(res, key, arms, vals, methods, args.baseline)
    resp = {'delta': delta, 'ratio': ratio,
            'logratio': {m: np.log(np.where(ratio[m] > 0, ratio[m], np.nan))
                         for m in methods}}[args.response]

    fits = {}
    for m in methods:
        s, y, ga, gv = flatten(gaps, resp[m], arms, vals)
        if len(y) < 6:
            print(f'\n{m}: only {len(y)} usable cells — nothing to fit')
            fits[m] = []
            continue
        fits[m] = fit_all(s, y, ga, gv)
        print_fits(m, fits[m], args)

    fig_surface(gaps, resp, arms, vals, methods, res, args,
                os.path.join(args.dir, '13_surface.png'), fits)
    fig_model_compare(fits, methods, args,
                      os.path.join(args.dir, '14_model_compare.png'))


if __name__ == '__main__':
    main()
