"""Two-sample distances between corpora of windows.

`mmd2` is the one the experiment is built on — it is the objective the offline
selector minimises — and the others are here so a result that depends on the
choice of kernel can be caught.

One bandwidth for everything
----------------------------
`shared_gamma` fits the RBF bandwidth once, on the pooled windows of every
corpus that will be compared, and that value is then reused everywhere. These
numbers are ranked against each other; a per-pair median-heuristic bandwidth
would rescale each comparison by its own spread, and the ranking would then
partly reflect bandwidth rather than distance.
"""

import numpy as np


def _pd2(A, B):
    """Squared euclidean distances, [m, n]."""
    # numpy on macOS/Accelerate raises spurious divide/overflow/invalid warnings
    # from inside matmul even for finite, well-scaled input. Silenced narrowly
    # here so genuine numerical trouble anywhere else still surfaces.
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :]
                          - 2 * A @ B.T, 0.0)


def shared_gamma(reps, seed=0, cap=400):
    """One RBF bandwidth for every comparison: 1 / median pairwise sq distance."""
    reps = [np.asarray(R) for R in reps if R is not None and len(R)]
    if not reps:
        raise SystemExit('shared_gamma: nothing to fit a bandwidth on')
    rng = np.random.default_rng(seed)
    per = max(2, cap // max(1, len(reps)))
    pooled = np.concatenate([
        R if len(R) <= per else R[rng.choice(len(R), per, replace=False)]
        for R in reps])
    med = float(np.median(_pd2(pooled, pooled)))
    return 1.0 / max(med, 1e-12)


def mmd2(A, B, gamma=None):
    """Unbiased MMD^2 with an RBF kernel.

    Unbiased, so it sits near zero under the null rather than being positively
    biased by sample size — which is what makes "this corpus is no further from
    test than val is" a statement one can actually read off the number.
    """
    Kaa, Kbb, Kab = _pd2(A, A), _pd2(B, B), _pd2(A, B)
    if gamma is None:
        gamma = 1.0 / max(float(np.median(Kab)), 1e-12)
    Kaa, Kbb, Kab = np.exp(-gamma * Kaa), np.exp(-gamma * Kbb), np.exp(-gamma * Kab)
    m, n = len(A), len(B)
    a = (Kaa.sum() - np.trace(Kaa)) / (m * (m - 1))
    b = (Kbb.sum() - np.trace(Kbb)) / (n * (n - 1))
    return float(a + b - 2 * Kab.mean())


def energy_distance(A, B):
    return float(2 * np.sqrt(_pd2(A, B)).mean()
                 - np.sqrt(_pd2(A, A)).mean() - np.sqrt(_pd2(B, B)).mean())


def sliced_wasserstein(A, B, n_proj=256, rng=None):
    rng = rng or np.random.default_rng(0)
    P = rng.normal(size=(A.shape[1], n_proj))
    P /= np.linalg.norm(P, axis=0, keepdims=True) + 1e-12
    q = np.linspace(0, 1, min(len(A), len(B), 200))
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        qa = np.quantile(A @ P, q, axis=0)
        qb = np.quantile(B @ P, q, axis=0)
    return float(np.abs(qa - qb).mean())


def c2st_auc(A, B, seed=0):
    """Cross-validated AUC of separating A from B. Saturates at 1.0 in high dim."""
    import warnings
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = np.concatenate([A, B])
    # Drop near-constant columns: StandardScaler would divide by ~0 and hand the
    # solver infinities.
    keep = X.std(axis=0) > 1e-10
    if keep.sum() == 0:
        return 0.5
    X = X[:, keep]
    y = np.concatenate([np.zeros(len(A)), np.ones(len(B))])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.1))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return float(cross_val_score(clf, X, y, cv=cv, scoring='roc_auc').mean())


def distances(A, B, gamma, n_proj=256, rng=None, c2st=False, seed=0,
              extra=True):
    """mmd2 always; the others only when `extra`.

    mmd2 is the objective the offline selector actually minimises, so it is the
    one number the whole study is denominated in. The others exist to catch a
    ranking that holds only under one kernel — worth having once, not worth
    paying for on every cell of a grid.
    """
    out = {'mmd2': mmd2(A, B, gamma=gamma)}
    if extra:
        out['energy'] = energy_distance(A, B)
        out['swd'] = sliced_wasserstein(A, B, n_proj, rng)
    if c2st:
        out['auc'] = c2st_auc(A, B, seed)
    return out


def _sub(X, n, rng):
    return X if len(X) <= n else X[rng.choice(len(X), n, replace=False)]


def bootstrap(A, B, gamma, n_samples=500, repeats=8, n_proj=256, c2st=False,
              seed=0, tag='', extra=True):
    """Mean and std of every distance over `repeats` independent subsamples.

    The spread across subsamples is the error bar every figure in this package
    draws: without it, two corpora whose distances differ by less than the noise
    would read as ranked.
    """
    if A is None or B is None or len(A) < 4 or len(B) < 4:
        return None
    acc = {}
    for r in range(repeats):
        rng = np.random.default_rng(seed + 1000 * r + len(tag))
        for k, v in distances(_sub(A, n_samples, rng), _sub(B, n_samples, rng),
                              gamma, n_proj, rng, c2st, seed, extra).items():
            acc.setdefault(k, []).append(v)
    return {k: {'mean': float(np.mean(v)), 'std': float(np.std(v))}
            for k, v in acc.items()}
