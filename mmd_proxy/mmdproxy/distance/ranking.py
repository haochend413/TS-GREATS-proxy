"""Full-window distances shared by data overviews and matrix ordering."""
import math
import numpy as np
from ..data.prepared import PreparedWindows
from . import represent

def exact_mmd2(A, B, gamma, device, block_size):
    """Unbiased RBF MMD² over all rows, with blockwise kernel summation."""
    import torch

    if block_size < 1:
        raise SystemExit('--block_size must be at least 1')
    A = torch.as_tensor(A, dtype=torch.float32, device=device)
    B = torch.as_tensor(B, dtype=torch.float32, device=device)
    m, n = len(A), len(B)
    if m < 2 or n < 2:
        raise SystemExit('exact MMD requires at least two windows per side')

    def kernel_sum(X, Y, symmetric=False):
        total = 0.0
        for i in range(0, len(X), block_size):
            Xi = X[i:i + block_size]
            x2 = (Xi * Xi).sum(1)[:, None]
            j0 = i if symmetric else 0
            for j in range(j0, len(Y), block_size):
                Yj = Y[j:j + block_size]
                d2 = torch.clamp(x2 + (Yj * Yj).sum(1)[None, :]
                                 - 2.0 * Xi @ Yj.T, min=0.0)
                kernel = torch.exp(-float(gamma) * d2)
                if symmetric and i == j:
                    # Remove the actual computed diagonal rather than assuming
                    # it rounded to exactly one in float32.
                    value = float((kernel.sum() - torch.diagonal(kernel).sum()).item())
                    total += value
                else:
                    value = float(kernel.sum().item())
                    total += 2.0 * value if symmetric else value
        return total

    aa = kernel_sum(A, A, symmetric=True) / (m * (m - 1))
    bb = kernel_sum(B, B, symmetric=True) / (n * (n - 1))
    ab = kernel_sum(A, B) / (m * n)
    return float(aa + bb - 2.0 * ab)


def wasserstein2(source, target, max_cost_mb=512):
    """Exact uniform empirical W2, including unequal sample counts.

    Repeat atoms to the least common multiple of the two sample counts, then
    solve the equal-mass assignment. No source/target windows are discarded and
    this is a full-distribution distance, not the subset-selection objective.
    """
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    source, target = np.asarray(source, float), np.asarray(target, float)
    if source.ndim != 2 or target.ndim != 2 or not len(source) or not len(target) or source.shape[1] != target.shape[1]:
        raise ValueError('Wasserstein requires nonempty [N,D] arrays with matching D')
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError('non-finite Wasserstein representations')
    m, n = len(source), len(target)
    size = math.lcm(m, n)
    needed = 8*(m*n + (size*size if m != n else 0))/1024**2
    if needed > max_cost_mb:
        raise ValueError(f'exact Wasserstein needs at least {needed:.1f} MiB of cost arrays '
                         f'for counts {m}/{n}; --max-cost-mb is {max_cost_mb}')
    cost = cdist(source, target, metric='sqeuclidean')
    if m != n:
        a, b = np.repeat(np.arange(m), size//m), np.repeat(np.arange(n), size//n)
        cost = cost[a[:, None], b[None, :]]
    rows, cols = linear_sum_assignment(cost)
    return float(np.sqrt(max(0., float(cost[rows, cols].mean()))))


def distances_to_test(root, manifest, cfg, trains, vals, test, metrics,
                      max_cost_mb=512, device='cpu', block_size=512):
    # Use full configured window representations for ranking. The scalar used
    # for drawing a curve does not define the distributional distance.
    def representation(entry):
        ds = PreparedWindows(root, entry, cfg.data['label_len'])
        rep = represent(ds.window_array(on=cfg.distance['on']), cfg.distance['repr'])
        if not np.isfinite(rep).all():
            raise ValueError(f"{entry['selector']}: non-finite representations; not silently dropping windows")
        return rep
    reference = representation(test)
    gamma = cfg.distance.get('gamma')
    gamma = manifest['gamma'] if gamma is None else gamma
    scores = {}
    for role, entries in [('train', trains), ('val', vals)]:
        for entry in entries:
            rep = representation(entry)
            result = {}
            if 'mmd' in metrics:
                result['mmd'] = exact_mmd2(rep, reference, gamma, device, block_size)
            if 'wasserstein' in metrics:
                result['wasserstein'] = wasserstein2(rep, reference, max_cost_mb)
            scores[(role, entry['selector'])] = result
            print(f"{role}: {entry['selector']} — " + ', '.join(f'{k}={v:.6g}' for k,v in result.items()), flush=True)
    return scores

