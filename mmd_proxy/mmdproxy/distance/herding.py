"""Choosing the subset of a corpus that is closest in distribution to a target.

The problem
-----------
Given a pool of windows P and a target sample T, keep exactly k of P so that
what is kept is as close to T as the kernel can tell:

    argmin_{S subset of P, |S| = k}   MMD^2(S, T)

drawn without replacement — every window at most once.

The objective, and why the last term drops out
----------------------------------------------
Unbiased MMD^2 between a candidate subset S (size m) and T (size n), RBF kernel k:

    MMD^2(S,T) = 1/(m(m-1)) sum_{i/=j in S} k(s_i,s_j)
               - 2/(mn)     sum_{i in S, j in T} k(s_i,t_j)
               + 1/(n(n-1)) sum_{i/=j in T} k(t_i,t_j)

The third term does not involve S, so minimising over S means minimising

    f(S) = (Q(S) - m) / (m(m-1))  -  2 A(S) / m

with Q(S) = sum_{i,j in S} k(s_i,s_j) (diagonal included, hence the -m, since
k(x,x) = 1 for the RBF) and A(S) = sum_{i in S} a_i, where

    a_i = mean_j k(p_i, t_j)

is window i's mean kernel similarity to the whole target. `a` is computed once
up front and is exported in its own right: it is the closest thing this side of
the experiment has to a *per-window* score, and so it is what a per-window
gradient score gets correlated against.

Choosing S is a cardinality-constrained quadratic problem — NP-hard — so this
does the standard thing: greedy forward selection, which for exactly this
objective is kernel herding. The attraction term -2A/m pulls toward the target;
the repulsion term Q/(m(m-1)) pushes the picks apart, which is what stops the
subset filling up with near-duplicates of one good window — the failure mode of
just taking the top-k by a_i.

Greedy is not optimal, but it is monotone in the objective by construction, so
the distance it reaches is a genuine upper bound on the achievable one: the true
optimum is at least this close, never further.
"""

import numpy as np

from .metrics import _pd2


def attraction(P, T, gamma, chunk_budget=2_000_000):
    """a_i = mean_j k(p_i, t_j) — each pool window's pull toward the target.

    Chunked over the pool so the |P| x |T| kernel block is never held whole.
    """
    P, T = np.asarray(P, dtype=np.float64), np.asarray(T, dtype=np.float64)
    pn, tn = (P ** 2).sum(1), (T ** 2).sum(1)
    a = np.empty(len(P), dtype=np.float64)
    step = max(1, chunk_budget // max(1, len(T)))
    for s in range(0, len(P), step):
        e = min(s + step, len(P))
        d2 = np.maximum(pn[s:e, None] + tn[None, :] - 2.0 * (P[s:e] @ T.T), 0.0)
        a[s:e] = np.exp(-gamma * d2).mean(axis=1)
    return a


def objective(Q, A, m):
    """f(S) = (Q - m)/(m(m-1)) - 2A/m, the S-dependent part of MMD^2(S, T)."""
    if m < 2:
        return np.inf
    return (Q - m) / (m * (m - 1.0)) - 2.0 * A / m


def _rbf_col(P, pn, j, gamma):
    """k(P, P[j]) for every row of P — one column of the kernel matrix.

    Built on demand from the precomputed squared norms rather than materialising
    the full N x N kernel: at a few thousand windows that matrix is hundreds of
    megabytes and is never needed in full, since greedy reads one column a step.
    """
    d2 = np.maximum(pn + pn[j] - 2.0 * (P @ P[j]), 0.0)
    return np.exp(-gamma * d2)


def greedy_subset(P, T, k, gamma, a=None, log_every=0, tag=''):
    """Greedy (kernel-herding) minimisation of MMD^2(S, T) over |S| = k.

    Returns a dict with

        positions   the chosen rows of P, sorted
        order       the same rows in the order greedy picked them, so "how good
                    was this window" has a rank as well as a membership
        trace       the objective after each pick, which should decrease and
                    then flatten; where it flattens is how many windows the
                    corpus really had to offer
        attraction  a_i for every row of P, kept so a caller can correlate a
                    per-window gradient score against it without recomputing
    """
    P = np.asarray(P, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    N = len(P)
    k = int(min(max(k, 2), N))
    pn = (P ** 2).sum(1)
    a = attraction(P, T, gamma) if a is None else np.asarray(a, dtype=np.float64)

    chosen = np.zeros(N, dtype=bool)
    # Seed with the single window most similar to the target: at m = 1 the
    # unbiased estimator is undefined (m(m-1) = 0), so there is no objective to
    # minimise yet and the attraction term is the whole of what is known.
    first = int(np.argmax(a))
    chosen[first] = True
    sim = _rbf_col(P, pn, first, gamma)      # sum_{i in S} k(., i)
    Q, A = 1.0, float(a[first])              # k(x, x) = 1
    order, trace = [first], []

    for m in range(2, k + 1):
        # Q' = Q + 2*sim_c + 1 and A' = A + a_c for each candidate c, so one
        # vectorised expression scores every remaining window at once.
        f = (Q + 2.0 * sim + 1.0 - m) / (m * (m - 1.0)) - 2.0 * (A + a) / m
        f[chosen] = np.inf
        c = int(np.argmin(f))
        chosen[c] = True
        Q += 2.0 * float(sim[c]) + 1.0
        A += float(a[c])
        sim += _rbf_col(P, pn, c, gamma)
        order.append(c)
        trace.append(float(f[c]))
        if log_every and (m % log_every == 0 or m == k):
            print(f'    {tag} {m:>6,}/{k:,}  f={f[c]:+.6f}', flush=True)

    return {
        'positions': np.array(sorted(order), dtype=int),
        'order': np.array(order, dtype=int),
        'trace': trace,
        'attraction': a,
        'objective_start': float(trace[0]) if trace else None,
        'objective_final': float(trace[-1]) if trace else None,
    }


def select(P, T, ratio, gamma, **kw):
    """`greedy_subset` with k given as a fraction of the pool."""
    k = int(round(float(ratio) * len(P)))
    return greedy_subset(P, T, k, gamma, **kw)


def herding_rank(P, T, k, gamma, a=None):
    """A per-window score from the greedy run: high = picked early.

    Membership alone is a coarse signal — a window either made the subset or did
    not — and comparing a gradient score against a binary label throws away most
    of what either method knows. The pick order is the finer version of the same
    judgement, and this turns it into a score every window has: `k - rank` for
    the picked ones, and 0 for the rest.
    """
    out = greedy_subset(P, T, k, gamma, a=a)
    score = np.zeros(len(P), dtype=np.float64)
    for r, i in enumerate(out['order']):
        score[i] = len(out['order']) - r
    out['rank_score'] = score
    return out
