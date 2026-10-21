"""Balanced-target Wasserstein-2 subset selection (no kernel or model).

For k target atoms, rectangular assignment jointly selects k distinct source
atoms and their optimal uniform transport plan. The mean squared matching cost
is W2^2 to this target sample, not necessarily to the original validation pool.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def select(source, target, ratio=0.5, target_seed=0, max_cost_mb=512):
    source, target = np.asarray(source, float), np.asarray(target, float)
    if (source.ndim != 2 or target.ndim != 2 or not len(source)
            or not len(target) or source.shape[1] != target.shape[1]
            or not source.shape[1]):
        raise ValueError('source and target must be nonempty [N, D] arrays with matching D')
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError('Wasserstein inputs must be finite')
    if not np.isfinite(ratio) or not 0 < ratio <= 1:
        raise ValueError('ratio must be in (0, 1]')
    if not np.isfinite(max_cost_mb) or max_cost_mb <= 0:
        raise ValueError('max_cost_mb must be positive and finite')
    k = max(1, min(int(round(ratio * len(source))), len(source)))
    needed = 8 * k * len(source) / 1024**2
    if needed > max_cost_mb:
        raise ValueError(f'Wasserstein cost matrix needs {needed:.1f} MiB; '
                         f'limit is {max_cost_mb} MiB. Reduce data.budget or '
                         'increase selection.options.<arm>.max_cost_mb.')
    # Every target appears floor(k / m) times, plus a seeded sample without
    # replacement. Thus k == m reproduces the original empirical target exactly.
    rng = np.random.default_rng(target_seed)
    q, r = divmod(k, len(target))
    target_positions = np.concatenate((np.tile(np.arange(len(target)), q),
                                      rng.permutation(len(target))[:r]))
    # k x n avoids the assignment solver's transpose of a tall matrix.
    cost = cdist(target[target_positions], source, metric='sqeuclidean')
    if not np.isfinite(cost).all():
        raise ValueError('squared Wasserstein costs overflowed; rescale inputs')
    rows, cols = linear_sum_assignment(cost)
    objective = float(cost[rows, cols].mean())
    return {'positions': np.sort(cols), 'target_positions': target_positions,
            'objective_final': objective, 'wasserstein2': float(np.sqrt(objective)),
            'objective': 'w2_squared_to_balanced_validation_sample',
            'n_selected': k, 'target_seed': int(target_seed)}
