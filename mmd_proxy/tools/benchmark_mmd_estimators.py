#!/usr/bin/env python3
"""Compare cheaper RBF-MMD estimators by error and wall-clock time.

The reference is the repository's exact unbiased quadratic MMD^2 on a fixed,
uniformly sampled pair of train/validation pools. Every approximate method uses
that same pair and the grid's shared validation-only bandwidth. Test is never
loaded.

Methods:
  * linear: paired linear-time unbiased MMD (O(n));
  * block: average exact MMD within shuffled fixed-size blocks (O(n b));
  * uniform_subsample: exact MMD on smaller uniform samples (O(s^2));
  * rff: random Fourier feature mean-distance approximation (O(n D r)).

Example:

    python tools/benchmark_mmd_estimators.py \
        --config configs/grid_5x5.json --cell 0 --repeats 20
"""

import argparse
import copy
import csv
import json
import os
import platform
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mmdproxy.config import Config, load_doc
from mmdproxy.data import build_bundle
from mmdproxy.distance import finite_rows, mmd2, represent
from mmdproxy.experiment import sweep


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--config', default='configs/grid_5x5.json')
    p.add_argument('--cell', type=int, default=0)
    p.add_argument('--reference_size', type=int, default=None,
                   help='Points per side in exact reference; default: distance.n_samples.')
    p.add_argument('--repeats', type=int, default=20)
    p.add_argument('--subsample_sizes', type=int, nargs='+',
                   default=[32, 64, 128, 256])
    p.add_argument('--block_sizes', type=int, nargs='+',
                   default=[4, 8, 16, 32, 64])
    p.add_argument('--rff_features', type=int, nargs='+',
                   default=[32, 64, 128, 256])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output', default='benchmark_mmd_estimators.json')
    return p.parse_args()


def _rbf_pairs(A, B, gamma):
    d2 = np.einsum('ij,ij->i', A - B, A - B)
    return np.exp(-gamma * np.maximum(d2, 0.0))


def linear_mmd2(A, B, gamma, rng):
    """Gretton-style paired linear-time unbiased MMD^2 estimator."""
    n = min(len(A), len(B))
    n -= n % 2
    if n < 2:
        raise ValueError('linear MMD needs at least two points per side')
    X = A[rng.permutation(len(A))[:n]]
    Y = B[rng.permutation(len(B))[:n]]
    return float(np.mean(
        _rbf_pairs(X[0::2], X[1::2], gamma)
        + _rbf_pairs(Y[0::2], Y[1::2], gamma)
        - _rbf_pairs(X[0::2], Y[1::2], gamma)
        - _rbf_pairs(X[1::2], Y[0::2], gamma)))


def block_mmd2(A, B, gamma, block_size, rng):
    """Average unbiased quadratic MMD inside shuffled blocks."""
    b = int(block_size)
    if b < 2:
        raise ValueError('block size must be at least 2')
    n = (min(len(A), len(B)) // b) * b
    if n < b:
        raise ValueError(f'block size {b} exceeds available paired samples')
    X = A[rng.permutation(len(A))[:n]]
    Y = B[rng.permutation(len(B))[:n]]
    return float(np.mean([
        mmd2(X[s:s + b], Y[s:s + b], gamma)
        for s in range(0, n, b)
    ]))


def uniform_subsample_mmd2(A, B, gamma, size, rng):
    """Exact MMD on independent uniform samples without replacement."""
    s = int(size)
    if s < 2 or s > min(len(A), len(B)):
        raise ValueError(f'subsample size {s} is outside 2..{min(len(A), len(B))}')
    X = A[rng.choice(len(A), s, replace=False)]
    Y = B[rng.choice(len(B), s, replace=False)]
    return mmd2(X, Y, gamma)


def rff_mmd2(A, B, gamma, features, rng):
    """RFF approximation to the same unbiased MMD^2 as the reference."""
    r = int(features)
    W = rng.normal(scale=np.sqrt(2.0 * gamma), size=(A.shape[1], r))
    phase = rng.uniform(0.0, 2.0 * np.pi, size=r)
    scale = np.sqrt(2.0 / r)
    ZA = scale * np.cos(A @ W + phase)
    ZB = scale * np.cos(B @ W + phase)
    sa, sb = ZA.sum(axis=0), ZB.sum(axis=0)
    within_a = (sa @ sa - np.einsum('ij,ij->', ZA, ZA)) \
        / (len(ZA) * (len(ZA) - 1))
    within_b = (sb @ sb - np.einsum('ij,ij->', ZB, ZB)) \
        / (len(ZB) * (len(ZB) - 1))
    cross = (sa @ sb) / (len(ZA) * len(ZB))
    return float(within_a + within_b - 2.0 * cross)


def _measure(method, parameter, fn, reference, repeats, seed):
    estimates, seconds = [], []
    for r in range(repeats):
        rng = np.random.default_rng(seed + 1009 * r + 17)
        t0 = time.perf_counter()
        estimate = float(fn(rng))
        seconds.append(time.perf_counter() - t0)
        estimates.append(estimate)
    est = np.asarray(estimates)
    sec = np.asarray(seconds)
    err = est - reference
    denom = max(abs(reference), 1e-12)
    return {
        'method': method,
        'parameter': parameter,
        'repeats': repeats,
        'estimate_mean': float(est.mean()),
        'estimate_std': float(est.std()),
        'bias': float(err.mean()),
        'mae': float(np.abs(err).mean()),
        'rmse': float(np.sqrt(np.mean(err ** 2))),
        'relative_mae': float(np.abs(err).mean() / denom),
        'time_mean_seconds': float(sec.mean()),
        'time_median_seconds': float(np.median(sec)),
        'time_p90_seconds': float(np.quantile(sec, 0.9)),
    }


def _sample(X, n, rng):
    return X if len(X) <= n else X[rng.choice(len(X), n, replace=False)]


def main():
    args = parse_args()
    if args.repeats < 1:
        raise SystemExit('--repeats must be positive')
    source = load_doc(args.config)
    chosen = sweep.select_cells(sweep.cells(source), indices=[args.cell])
    cell_index, cell_name, raw_cell = chosen[0]

    with tempfile.TemporaryDirectory(prefix='mmdproxy-estimator-') as tmp:
        gamma, gamma_source = sweep.grid_gamma(source, tmp, force=True)
        cell = copy.deepcopy(raw_cell)
        cell.setdefault('distance', {})['gamma'] = gamma
        cell.setdefault('data', {})['held_out'] = sweep.grid_held_out(source)
        cfg = Config(cell, source=args.config)
        bundle = build_bundle(cfg)
        d = cfg.distance
        train, _ = finite_rows(represent(
            bundle.windows('train', on=d['on']), d['repr']))
        val, _ = finite_rows(represent(
            bundle.windows('val', on=d['on'], pool=d['pool']), d['repr']))
        if bundle._test is not None:
            raise AssertionError('MMD benchmark unexpectedly opened test')

        n_ref = int(args.reference_size or d['n_samples'])
        n_ref = min(n_ref, len(train), len(val))
        if n_ref < 4:
            raise SystemExit('fewer than four finite points per reference side')
        fixed_rng = np.random.default_rng(args.seed)
        A = _sample(train, n_ref, fixed_rng)
        B = _sample(val, n_ref, fixed_rng)

        exact_times = []
        exact_value = None
        for _ in range(min(max(args.repeats, 1), 5)):
            t0 = time.perf_counter()
            exact_value = mmd2(A, B, gamma)
            exact_times.append(time.perf_counter() - t0)

        rows = [{
            'method': 'exact_quadratic', 'parameter': n_ref,
            'repeats': len(exact_times), 'estimate_mean': exact_value,
            'estimate_std': 0.0, 'bias': 0.0, 'mae': 0.0, 'rmse': 0.0,
            'relative_mae': 0.0,
            'time_mean_seconds': float(np.mean(exact_times)),
            'time_median_seconds': float(np.median(exact_times)),
            'time_p90_seconds': float(np.quantile(exact_times, 0.9)),
        }]

        rows.append(_measure(
            'linear', n_ref,
            lambda rng: linear_mmd2(A, B, gamma, rng),
            exact_value, args.repeats, args.seed))

        for b in args.block_sizes:
            if 2 <= b <= n_ref:
                rows.append(_measure(
                    'block', b,
                    lambda rng, b=b: block_mmd2(A, B, gamma, b, rng),
                    exact_value, args.repeats, args.seed))

        for s in args.subsample_sizes:
            if 2 <= s <= n_ref:
                rows.append(_measure(
                    'uniform_subsample', s,
                    lambda rng, s=s: uniform_subsample_mmd2(
                        A, B, gamma, s, rng),
                    exact_value, args.repeats, args.seed))

        for r in args.rff_features:
            if r > 0:
                rows.append(_measure(
                    'rff', r,
                    lambda rng, r=r: rff_mmd2(A, B, gamma, r, rng),
                    exact_value, args.repeats, args.seed))

    baseline_time = rows[0]['time_median_seconds']
    for row in rows:
        row['speedup_vs_exact'] = (
            baseline_time / row['time_median_seconds']
            if row['time_median_seconds'] > 0 else None)

    report = {
        'config': os.path.abspath(args.config),
        'cell': cell_index,
        'name': cell_name,
        'environment': {
            'platform': platform.platform(),
            'python': platform.python_version(),
            'numpy': np.__version__,
        },
        'gamma': gamma,
        'gamma_source': gamma_source,
        'reference_size_per_side': n_ref,
        'reference_mmd2': exact_value,
        'representation': d['repr'],
        'on': d['on'],
        'test_accessed': False,
        'notes': [
            'Approximation error is measured against one fixed exact sample.',
            'Relative MAE divides by abs(reference_mmd2) and is unstable near zero.',
            'Sampling, shuffling, and random-feature generation are included in time.',
        ],
        'rows': rows,
    }

    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, 'w') as f:
        json.dump(report, f, indent=2)
    csv_path = os.path.splitext(output)[0] + '.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f'cell {cell_index}: {cell_name}', flush=True)
    print(f'exact reference MMD^2={exact_value:+.8f}  n={n_ref} per side',
          flush=True)
    print(f'{"method":<20} {"parameter":>9} {"median ms":>11} '
          f'{"speedup":>9} {"MAE":>12} {"rel MAE":>10}', flush=True)
    for row in rows:
        print(f'{row["method"]:<20} {row["parameter"]:>9} '
              f'{1000 * row["time_median_seconds"]:>11.3f} '
              f'{row["speedup_vs_exact"]:>8.2f}x '
              f'{row["mae"]:>12.6g} {row["relative_mae"]:>10.2%}',
              flush=True)
    print(f'\nJSON -> {output}\nCSV  -> {csv_path}', flush=True)


if __name__ == '__main__':
    main()
