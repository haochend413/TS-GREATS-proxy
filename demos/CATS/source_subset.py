#!/usr/bin/env python3
"""Step 1b of the training-source ablation: the best subset each corpus could offer.

`source_gap.py` measures how far a whole training corpus sits from test. This
asks the next question: if you were allowed to keep only `select_ratio` of that
corpus, how close to test could you possibly get? It solves, per source,

    argmin_{S subset of pool, |S| = k}   MMD^2( S , test )      k = ratio * |pool|

with S drawn without replacement — every window at most once — over the *same*
windows `run_source.py` trains on, in the same `revin` representation and with
the same kernel bandwidth `source_gap.py` used, so the answer is directly
comparable to the bars in 02_gap.png.

Why this is worth a stage of its own
------------------------------------
It is the **oracle** for every guided arm. `greats`, `saga` and `saba_greats`
also keep a fraction of each batch, but they choose it from gradients against a
*val* block, with no sight of test. This stage chooses with full sight of test
and no model at all, so the gap it reaches is a floor: the best any selector
could do if distribution matching were the whole story and the val were a
perfect proxy. Two readings come out of it, both before a GPU is touched:

    how far the bar falls    how much of a corpus's distance to test is
                             *removable* by dropping windows. A corpus whose
                             oracle bar barely moves has no good half — selection
                             cannot rescue it, whatever the method.
    where it lands           against the val->test null. An oracle subset that is
                             still further from test than val is says the corpus
                             is the binding constraint, not model selection.

That makes it a cheap screen: if the oracle cannot close a corpus's gap, no
amount of training a guided arm on it will.

The objective, and why the last term drops out
----------------------------------------------
Unbiased MMD^2 between a candidate subset S (size m) and the test windows T
(size n), RBF kernel k:

    MMD^2(S,T) = 1/(m(m-1)) * sum_{i/=j in S} k(s_i,s_j)
               - 2/(mn)     * sum_{i in S, j in T} k(s_i,t_j)
               + 1/(n(n-1)) * sum_{i/=j in T} k(t_i,t_j)

The third term does not involve S, so minimising over S means minimising

    f(S) = (Q(S) - m) / (m(m-1))  -  2 A(S) / m

with Q(S) = sum_{i,j in S} k(s_i,s_j) (diagonal included, hence the -m, since
k(x,x)=1 for the RBF) and A(S) = sum_{i in S} a_i, where a_i is window i's mean
kernel similarity to the whole test set. `a` is computed once up front.

Choosing S is a cardinality-constrained quadratic assignment — NP-hard — so this
does the standard thing: greedy forward selection, which for exactly this
objective is kernel herding. It starts from the single window closest to test in
mean kernel similarity, then repeatedly adds whichever remaining window lowers
f the most, keeping the incremental sums rather than rescoring from scratch. The
attraction term -2A/m pulls toward test; the repulsion term Q/(m(m-1)) pushes
apart, which is what stops it from filling the subset with near-duplicates of one
good window — the failure mode of just taking the top-k by a_i.

Greedy is not optimal, but it is monotone in the objective by construction, so
the bar it reports is a genuine upper bound on the achievable gap: the true
optimum is at least this good, never worse.

Output
------
    subset.json          per arm: the selected positions (indices into that arm's
                         training set, so a training script can consume them
                         directly), the objective before and after, and the
                         bootstrapped distances that 02c plots
    02c_subset_gap.png   full corpus -> test vs oracle subset -> test, per arm

Usage
-----
    python source_subset.py --train_config grid_study.json \
        --dataset_path ../local_data --select_ratio 0.5 \
        --out_dir ./ablation/src_ETTh1_ch2_testP9_3vals
"""

import os
import sys
import json
import time
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from source_data import (add_study_args, build_bundle, default_out_dir,
                         resolve_window_parts)
from source_gap import shared_gamma, bootstrap
from measure_split_distance import REPS

FULL_COLOR = '#B0B0B0'
OPT_COLOR = '#2E7D32'
NULL_COLOR = '#C44E52'


# ---------------------------------------------------------------------------
# The training windows, with the positions kept
# ---------------------------------------------------------------------------

def arm_windows(bundle, name, on='xy'):
    """(W, parts) for the windows arm `name` actually trains on.

    `bundle.windows()` returns the same array but subsampled to a pool and with
    no way back to *which* windows they were. Selection has to name the windows
    it keeps, so this walks the training Subset itself and returns positions
    into that Subset — 0..len(train_ds)-1, which is exactly what a training
    script would slice with.
    """
    W = []
    for base, idx in resolve_window_parts(bundle.arm_train[name]):
        if len(idx) == 0:
            continue
        got = base.window_array(on=on, indices=idx)
        if got is not None:
            W.append(got)
    if not W:
        return None
    return np.concatenate(W, axis=0)


# ---------------------------------------------------------------------------
# The optimisation
# ---------------------------------------------------------------------------

def _rbf_col(P, pn, j, gamma):
    """k(P, P[j]) for every row of P — one column of the kernel matrix.

    Built on demand from the precomputed squared norms rather than materialising
    the full N x N kernel: at 4,536 windows that matrix is 165 MB per arm and is
    never needed in full, since greedy only ever reads one column per step.
    """
    d2 = np.maximum(pn + pn[j] - 2.0 * (P @ P[j]), 0.0)
    return np.exp(-gamma * d2)


def objective(Q, A, m):
    """f(S) = (Q - m)/(m(m-1)) - 2A/m, the S-dependent part of MMD^2(S, test)."""
    if m < 2:
        return np.inf
    return (Q - m) / (m * (m - 1.0)) - 2.0 * A / m


def greedy_subset(P, T, k, gamma, log_every=0, tag=''):
    """Greedy (kernel-herding) minimisation of MMD^2(S, T) over |S| = k.

    Returns (positions, trace) where `trace` is the objective after each pick,
    so the caller can confirm it decreased and see where it flattened out.
    """
    N = len(P)
    k = int(min(max(k, 2), N))
    pn = (P ** 2).sum(1)
    tn = (T ** 2).sum(1)
    # a_i = mean_j k(p_i, t_j). Chunked over the pool so the N x n_test block is
    # never held whole.
    a = np.empty(N, dtype=np.float64)
    step = max(1, 2_000_000 // max(1, len(T)))
    for s in range(0, N, step):
        e = min(s + step, N)
        d2 = np.maximum(pn[s:e, None] + tn[None, :] - 2.0 * (P[s:e] @ T.T), 0.0)
        a[s:e] = np.exp(-gamma * d2).mean(axis=1)

    chosen = np.zeros(N, dtype=bool)
    # Seed with the single window most similar to test: at m=1 the unbiased
    # estimator is undefined (m(m-1)=0), so there is no objective to minimise
    # yet and the attraction term is the whole of what is known.
    first = int(np.argmax(a))
    chosen[first] = True
    sim = _rbf_col(P, pn, first, gamma)      # sum_{i in S} k(., i)
    Q = 1.0                                  # k(x,x) = 1
    A = float(a[first])
    picks, trace = [first], []

    for m in range(2, k + 1):
        # Q' = Q + 2*sim_c + 1 and A' = A + a_c for each candidate c.
        f = (Q + 2.0 * sim + 1.0 - m) / (m * (m - 1.0)) - 2.0 * (A + a) / m
        f[chosen] = np.inf
        c = int(np.argmin(f))
        chosen[c] = True
        Q += 2.0 * float(sim[c]) + 1.0
        A += float(a[c])
        sim += _rbf_col(P, pn, c, gamma)
        picks.append(c)
        trace.append(float(f[c]))
        if log_every and (m % log_every == 0 or m == k):
            print(f'    {tag} {m:>6,}/{k:,}  f={f[c]:+.6f}', flush=True)
    return np.array(sorted(picks)), trace


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def build_pools(args, bundle, rep):
    """({arm: R}, {arm: keep}) — the representation of each arm's training set.

    `keep` maps a row of R back to its position in the arm's training set, so a
    dropped non-finite window cannot shift every selected index by one: the
    positions written out have to address the training set itself.
    """
    reps, keep = {}, {}
    for name in bundle.arm_names:
        W = arm_windows(bundle, name, on=args.on)
        if W is None:
            continue
        R = rep(W)
        ok = np.isfinite(R).all(axis=1)
        if not ok.all():
            print(f'  {name}: dropping {int((~ok).sum()):,} of {len(R):,} windows '
                  'with non-finite values', flush=True)
        if int(ok.sum()) < 4:
            print(f'  {name}: fewer than 4 usable windows — skipped', flush=True)
            continue
        reps[name], keep[name] = R[ok], np.flatnonzero(ok)
    return reps, keep


def resolve_gamma(args, reps, extra):
    """The bandwidth, from gap.json when it is there.

    Reading it rather than refitting is what puts every figure in this study on
    one scale: a bandwidth fitted to a different pooled sample would silently
    rescale these bars relative to the ones 02_gap.png already plotted.
    """
    if args.gamma is not None:
        return float(args.gamma), 'command line'
    gap_path = os.path.join(args.out_dir, 'gap.json')
    if os.path.exists(gap_path):
        with open(gap_path) as f:
            g = json.load(f)
        got = (g.get('distances', {}).get(args.repr) or {}).get('gamma')
        if got and np.isfinite(got):
            return float(got), 'gap.json'
    return shared_gamma(list(reps.values()) + list(extra), args.seed), \
        'recomputed (no gap.json)'


def measure(args, bundle):
    rep = REPS[args.repr]
    W_test = bundle.test_ds.window_array(on=args.on, pool=args.pool)
    R_test = rep(W_test)

    reps, keep = build_pools(args, bundle, rep)
    names = list(reps)
    gamma, gamma_from = resolve_gamma(args, reps, [R_test])
    print(f'  gamma = {gamma:.6g}   [{gamma_from}]\n', flush=True)

    out = {}
    for name in names:
        R = reps[name]
        k = int(round(args.select_ratio * len(R)))
        t0 = time.time()
        picks, trace = greedy_subset(R, R_test, k, gamma,
                                     log_every=args.log_every, tag=name)
        secs = time.time() - t0
        positions = keep[name][picks]        # back to training-set positions
        full_b = bootstrap(R, R_test, args, gamma, tag=f'full{name}')
        sub_b = bootstrap(R[picks], R_test, args, gamma, tag=f'sub{name}')
        out[name] = {
            'n_pool': int(len(R)), 'n_selected': int(len(picks)),
            'select_ratio': args.select_ratio,
            'selected': [int(i) for i in positions],
            'objective_final': float(trace[-1]) if trace else None,
            'full': full_b, 'subset': sub_b,
            'seconds': round(secs, 1),
        }
        f_m, s_m = full_b['mmd2']['mean'], sub_b['mmd2']['mean']
        drop = 100.0 * (1.0 - s_m / f_m) if f_m else float('nan')
        print(f'  {name:<24} {len(picks):>6,}/{len(R):,}  '
              f'mmd2 {f_m:.5f} -> {s_m:.5f}  ({drop:+.0f}%)  {secs:.0f}s',
              flush=True)
    return {
        'config': {k: v for k, v in vars(args).items()},
        'gamma': float(gamma), 'gamma_from': gamma_from, 'against': 'test',
        'arms': names, 'test': bundle.meta()['test'],
        'vals': bundle.val_names, 'val_info': bundle.meta()['vals'],
        'budget': bundle.budget, 'subsets': out,
    }


def measure_val(args, bundle):
    """One subset per (corpus, val): the best subset by MMD^2 to *that val*.

    The honest version of `measure`. Selecting against test is an oracle — in a
    real run nobody has the test block, and a selector can only aim at the
    validation set it was given. This aims there, and then reports the distance
    the subset ends up at *from test*, which is the number that actually
    predicts whether the model will be any good. The difference between the two
    is the price of not having test: how much of the oracle's gain survives
    aiming at a proxy.

    A subset is a property of the (corpus, val) pair, so there are A x V of
    them, and `mmd_opt_val` accordingly trains one model per pair rather than
    sharing one across the vals the way `mmd_opt` does.
    """
    rep = REPS[args.repr]
    R_test = rep(bundle.test_ds.window_array(on=args.on, pool=args.pool))
    R_vals = {v: rep(bundle.val_ds_by_name[v].window_array(on=args.on,
                                                           pool=args.pool))
              for v in bundle.val_names}
    reps, keep = build_pools(args, bundle, rep)
    names = list(reps)
    gamma, gamma_from = resolve_gamma(args, reps, list(R_vals.values()) + [R_test])
    print(f'  gamma = {gamma:.6g}   [{gamma_from}]\n', flush=True)

    full_test = {n: bootstrap(reps[n], R_test, args, gamma, tag=f'ft{n}')
                 for n in names}
    out, t0 = {}, time.time()
    for v in bundle.val_names:
        Rv = R_vals[v]
        out[v] = {}
        for name in names:
            R = reps[name]
            k = int(round(args.select_ratio * len(R)))
            picks, trace = greedy_subset(R, Rv, k, gamma,
                                         log_every=args.log_every,
                                         tag=f'{v}|{name}')
            positions = keep[name][picks]
            sub_val = bootstrap(R[picks], Rv, args, gamma, tag=f'sv{v}{name}')
            sub_test = bootstrap(R[picks], R_test, args, gamma, tag=f'st{v}{name}')
            full_val = bootstrap(R, Rv, args, gamma, tag=f'fv{v}{name}')
            out[v][name] = {
                'n_pool': int(len(R)), 'n_selected': int(len(picks)),
                'selected': [int(i) for i in positions],
                'objective_final': float(trace[-1]) if trace else None,
                'full_to_val': full_val, 'subset_to_val': sub_val,
                'full_to_test': full_test[name], 'subset_to_test': sub_test,
            }
            ft = full_test[name]['mmd2']['mean']
            st = sub_test['mmd2']['mean']
            print(f'  {v:<22} {name:<22} ->val {sub_val["mmd2"]["mean"]:.5f}   '
                  f'->test {ft:.5f} -> {st:.5f}  '
                  f'({100.0 * (1 - st / ft) if ft else float("nan"):+.0f}%)',
                  flush=True)
    print(f'\n  {len(names) * len(bundle.val_names)} subsets in '
          f'{(time.time() - t0) / 60:.1f} min', flush=True)
    return {
        'config': {k: v for k, v in vars(args).items()},
        'gamma': float(gamma), 'gamma_from': gamma_from,
        'against': 'val',
        'arms': names, 'vals': bundle.val_names,
        'val_info': bundle.meta()['vals'], 'test': bundle.meta()['test'],
        'budget': bundle.budget, 'subsets_by_val': out,
    }


def plot_subset_val_gap(out, args, path, oracle=None, ncol=5):
    """Per val: where each corpus's val-selected subset lands *relative to test*.

    The bars are all distances to test, because that is the only thing that
    decides whether the model is good — the val is what was aimed at, not what
    is being scored. Three per corpus: the full pool, the subset chosen by
    aiming at this val, and (when subset.json is there) the subset chosen by
    aiming at test itself. The third is the ceiling: the gap between the middle
    bar and it is exactly what is lost by not being able to see test.
    """
    vals, names = out['vals'], out['arms']
    if not vals or not names:
        print('  (nothing to plot)')
        return
    ft = np.array([out['subsets_by_val'][vals[0]][n]['full_to_test']['mmd2']['mean']
                   for n in names])
    order = np.argsort(ft)
    names = [names[i] for i in order]
    ncol = max(1, min(ncol, len(vals)))
    nrow = int(np.ceil(len(vals) / ncol))
    fig, axes = plt.subplots(nrow, ncol, squeeze=False, sharex=True,
                             figsize=(3.6 * ncol, 0.34 * len(names) * nrow + 2.6),
                             layout='constrained')
    y = np.arange(len(names))
    for i, v in enumerate(vals):
        ax = axes[i // ncol, i % ncol]
        cell = out['subsets_by_val'][v]
        full = [cell[n]['full_to_test']['mmd2']['mean'] for n in names]
        sub = [cell[n]['subset_to_test']['mmd2']['mean'] for n in names]
        ax.barh(y + 0.26, full, height=0.25, color=FULL_COLOR, label='full pool')
        ax.barh(y, sub, height=0.25, color='#4C72B0',
                label='subset chosen on this val')
        if oracle:
            orc = [oracle.get(n, np.nan) for n in names]
            ax.barh(y - 0.26, orc, height=0.25, color=OPT_COLOR,
                    label='subset chosen on test (oracle)')
        ax.set_yticks(y)
        ax.set_yticklabels(names if i % ncol == 0 else [], fontsize=6.5)
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.25)
        lab = (out.get('val_info') or {}).get(v, {})
        ax.set_title(f'val {lab.get("data", v)}:{lab.get("column", "")} '
                     f'{lab.get("label", "")}', fontsize=8.5)
        if i // ncol == nrow - 1:
            ax.set_xlabel(f'MMD² to test ({args.repr})', fontsize=8)
    for j in range(len(vals), nrow * ncol):
        axes[j // ncol, j % ncol].set_visible(False)
    axes[0, -1].legend(fontsize=7, loc='lower right')
    t = out['test']
    fig.suptitle('selecting on a val, scored against test — what survives the '
                 'proxy\n'
                 f'test {t["data"]}:{t["column"]} {t["label"]}   |   every bar is '
                 'a distance to TEST; the val is only what the selection aimed at',
                 fontsize=11)
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}', flush=True)


def plot_subset_gap(out, args, path, nulls=None):
    """Full corpus -> test against oracle subset -> test, one row per corpus.

    Sorted by the full-corpus distance, so the left column of bars is the same
    ordering 02_gap.png uses and the two figures can be read side by side. The
    val->test line is the reference that matters: a subset bar below it is a
    corpus whose best half is a closer match to test than the block picking the
    epochs is.
    """
    names = out['arms']
    if not names:
        print('  (nothing to plot: no arm produced a subset)')
        return
    full = np.array([out['subsets'][n]['full']['mmd2']['mean'] for n in names])
    fer = np.array([out['subsets'][n]['full']['mmd2']['std'] for n in names])
    sub = np.array([out['subsets'][n]['subset']['mmd2']['mean'] for n in names])
    ser = np.array([out['subsets'][n]['subset']['mmd2']['std'] for n in names])
    order = np.argsort(full)
    names = [names[i] for i in order]
    full, fer, sub, ser = full[order], fer[order], sub[order], ser[order]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 0.46 * len(names) + 3.4),
                             gridspec_kw=dict(width_ratios=[1.7, 1.0]),
                             layout='constrained')
    y = np.arange(len(names))
    ax = axes[0]
    ax.barh(y + 0.20, full, height=0.38, xerr=fer, color=FULL_COLOR,
            label='full training pool', error_kw=dict(lw=0.8))
    ax.barh(y - 0.20, sub, height=0.38, xerr=ser, color=OPT_COLOR,
            label=f'oracle subset ({out["config"]["select_ratio"]:g} of it)',
            error_kw=dict(lw=0.8))
    if nulls:
        for i, (vname, v) in enumerate(nulls.items()):
            ax.axvline(v, ls='--', lw=1.2, color=NULL_COLOR, alpha=0.85)
            ax.text(v, len(names) - 0.4, f' val {vname}→test', rotation=90,
                    fontsize=6.5, color=NULL_COLOR, va='top', ha='left')
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(f'MMD² to test   ({args.repr})', fontsize=9)
    ax.grid(axis='x', alpha=0.25)
    ax.legend(fontsize=8, loc='lower right')
    ax.set_title('how far each corpus is from test, before and after keeping '
                 'its best half', fontsize=10)

    # How much of the distance was removable. Plotted apart from the bars
    # because it is a ratio and the bars are absolute: a corpus can shed 80% of
    # a tiny gap or 10% of a huge one, and only the left panel says which.
    ax = axes[1]
    frac = 100.0 * (1.0 - np.divide(sub, full, out=np.full_like(sub, np.nan),
                                    where=full != 0))
    ax.barh(y, frac, height=0.6, color=OPT_COLOR, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.axvline(0, color='#333333', lw=0.9)
    ax.set_xlabel('% of the gap removed by selection', fontsize=9)
    ax.grid(axis='x', alpha=0.25)
    ax.set_title('how much was removable', fontsize=10)
    for i, v in enumerate(frac):
        if np.isfinite(v):
            ax.text(v, i, f' {v:.0f}%', va='center', fontsize=7,
                    ha='left' if v >= 0 else 'right')

    t = out['test']
    fig.suptitle('oracle subset selection — the closest to test each corpus '
                 f'could get\ntest {t["data"]}:{t["column"]} {t["label"]}   |   '
                 f'greedy MMD² minimisation, sampling without replacement   '
                 f'|   budget {out["budget"]:,} windows/source', fontsize=11)
    fig.savefig(path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {path}', flush=True)


def build_args():
    p = argparse.ArgumentParser(
        description='Best subset of each training source by MMD^2 to test')
    add_study_args(p)
    p.add_argument('--select_ratio', type=float, default=0.5,
                   help='Fraction of each training pool to keep. Matches '
                        'run_source.py --select_ratio, so the oracle is the '
                        'same size as what the guided arms actually keep.')
    p.add_argument('--against', type=str, default='test', choices=['test', 'val'],
                   help='What the subset is chosen to match. `test` is the '
                        'oracle — one subset per corpus, the closest to the '
                        'target anything could be, and not reachable in a real '
                        'run. `val` is the honest version: one subset per '
                        '(corpus, val), aimed at the validation block the way a '
                        'real selector must, and then reported against test.')
    p.add_argument('--out_name', type=str, default=None,
                   help='Output file name. Default: subset.json for --against '
                        'test, subset_val.json for --against val.')
    p.add_argument('--repr', type=str, default='revin', choices=list(REPS))
    p.add_argument('--on', type=str, default='xy', choices=['x', 'y', 'xy'])
    p.add_argument('--pool', type=int, default=2000,
                   help='Test windows used as the target distribution.')
    p.add_argument('--n_samples', type=int, default=500,
                   help='Windows per bootstrap distance evaluation (reporting '
                        'only; the optimisation itself uses every window).')
    p.add_argument('--repeats', type=int, default=8)
    p.add_argument('--n_proj', type=int, default=256)
    p.add_argument('--no_c2st', action='store_true', default=True)
    p.add_argument('--gamma', type=float, default=None,
                   help='RBF bandwidth. Default: the one in gap.json, so these '
                        'bars share a scale with 02_gap.png.')
    p.add_argument('--log_every', type=int, default=0,
                   help='Print the objective every N picks (0 = only the total).')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out_dir', type=str, default=None)
    return p.parse_args()


def main():
    args = build_args()
    bundle = build_bundle(args)
    if args.out_dir is None:
        args.out_dir = default_out_dir(args, bundle)
    os.makedirs(args.out_dir, exist_ok=True)
    bundle.print_summary()

    on_val = args.against == 'val'
    out = measure_val(args, bundle) if on_val else measure(args, bundle)
    name = args.out_name or ('subset_val.json' if on_val else 'subset.json')
    path = os.path.join(args.out_dir, name)
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\nSubsets saved -> {path}', flush=True)

    if on_val:
        # The test-targeted subsets, when they exist, are the ceiling this
        # figure is read against — how much of the oracle survives aiming at a
        # proxy is the whole question.
        oracle, op = None, os.path.join(args.out_dir, 'subset.json')
        if os.path.exists(op):
            with open(op) as f:
                o = json.load(f)
            oracle = {a: v['subset']['mmd2']['mean']
                      for a, v in (o.get('subsets') or {}).items()}
        plot_subset_val_gap(out, args,
                            os.path.join(args.out_dir, '02d_subset_val_gap.png'),
                            oracle)
        return

    nulls = None
    gap_path = os.path.join(args.out_dir, 'gap.json')
    if os.path.exists(gap_path):
        with open(gap_path) as f:
            g = json.load(f)
        d = (g.get('distances') or {}).get(args.repr) or {}
        by_val = d.get('null_val_test_by_val') or {}
        nulls = {v: by_val[v]['mmd2']['mean'] for v in by_val
                 if np.isfinite(by_val[v]['mmd2']['mean'])}
    plot_subset_gap(out, args, os.path.join(args.out_dir, '02c_subset_gap.png'),
                    nulls)


if __name__ == '__main__':
    main()
