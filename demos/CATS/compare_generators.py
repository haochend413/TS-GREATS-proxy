#!/usr/bin/env python3
"""Is MSE the right objective here, and can retrieval beat the forecast?

Two questions this settles before any more training happens.

1. MSE and distributional realism want opposite things
------------------------------------------------------
At the horizons this pipeline works at, held-out R^2 is roughly 0.3-0.5, and the
MSE-optimal response to an unpredictable target is to regress toward the mean.
That produces a forecast which is too flat — measured, std 0.242 against a real
0.267. Flatness is *rewarded* by MSE and *punished* by every distributional
metric. So this sweeps the residual scale and reports both, side by side. If
distributional closeness peaks at a scale where MSE is clearly worse, then MSE is
the wrong training objective for a guide set and the redesign should target the
distribution instead.

2. Retrieval as a baseline that costs nothing
---------------------------------------------
A regressed forecast is smooth by construction. A retrieved continuation — the
real stretch that followed the most similar past history — has real texture:
correct spread, roughness and autocorrelation, because it is a real trajectory.
At R^2 ~ 0.3 that can beat any amount of model tuning on distributional metrics
while being worse on MSE, which is precisely the tension in question 1.

Every arm is scored the same way: MSE against the real test span, and two-sample
distances against it under the three representations from
measure_split_distance.py. `val vs test` is the reference every arm must beat to
be worth anything.

Usage
-----
    python compare_generators.py --dir ./gapped/ETTh1_c6
    python compare_generators.py --dir ./gapped/ETTh1_c6 --scales 0 1 1.5 2 --retrieval_k 3
"""

import os
import sys
import json
import argparse
import numpy as np

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

np.seterr(all='ignore')
from pipeline_coarse import load_channel
from build_gapped import preprocess


def windows(x, W, S):
    from numpy.lib.stride_tricks import sliding_window_view
    v = sliding_window_view(x, W)[::S]
    return np.ascontiguousarray(v)[:, :, None]


def retrieve(s, origin, n_test, L, k, mode):
    """The continuation that followed the most similar past history.

    Similarity is on the *shape* of the query window — each candidate is
    standardized before comparison — because the level at this distance carries
    almost no information (measured: corr 0.40 at gap 1,646) and matching on it
    would just return whichever stretch happened to sit at the same height.

    Candidates must have their whole continuation before the test span, so
    nothing here reads test data.
    """
    q = s[origin - L:origin]
    qn = (q - q.mean()) / (q.std() + 1e-8)
    last = origin - n_test - L
    if last <= 0:
        raise SystemExit(f'no candidate fits: a match needs {L + n_test:,} steps '
                         f'before the test span, and only {origin:,} exist.')
    cand = np.arange(0, last)
    W = windows(s[:origin], L, 1)[:len(cand), :, 0]
    Wn = (W - W.mean(1, keepdims=True)) / (W.std(1, keepdims=True) + 1e-8)
    d = ((Wn - qn) ** 2).mean(1)
    order = np.argsort(d)[:max(1, k)]
    outs = [s[i + L:i + L + n_test] for i in order]
    if mode == 'blend' and len(outs) > 1:
        # Averaging destroys the texture that makes retrieval worth doing, so it
        # is available but not the default.
        out = np.mean(outs, axis=0)
    else:
        out = outs[0]
    return out, order, d[order]


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', required=True, help='folder written by build_gapped.py')
    p.add_argument('--generated', default=None,
                   help='generated_test.csv; default <dir>/generated/.')
    p.add_argument('--scales', type=float, nargs='+',
                   default=[0.0, 0.5, 1.0, 1.25, 1.5, 2.0],
                   help='Residual multipliers to sweep for the forecast arm.')
    p.add_argument('--residual_source', default='val', choices=['val', 'train+val'])
    p.add_argument('--retrieval_k', type=int, default=1)
    p.add_argument('--retrieval_mode', default='best', choices=['best', 'blend'])
    p.add_argument('--gap_window', type=int, default=96)
    p.add_argument('--gap_stride', type=int, default=1)
    p.add_argument('--n_samples', type=int, default=400)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default=None)
    args = p.parse_args()

    meta = json.load(open(os.path.join(args.dir, 'meta.json')))
    L = meta['seq_len']
    ns = argparse.Namespace(
        data=[meta['dataset']], dataset_path=os.path.join(DEMOS_DIR, 'local_data'),
        cache_dir=None, channel=meta['channel'], features='M', target='OT',
        seq_len=L, pred_len=meta['pred_len'], train_range=None, val_range=None,
        test_range=None, train_on=meta['settings'].get('train_on', 'train+val'),
        **{k: meta['settings'].get(k, d) for k, d in (
            ('smooth_window', 0), ('smooth_kernel', 'hann'), ('smooth_method', None),
            ('smooth_alpha', None), ('savgol_order', 2), ('smooth_causal', False),
            ('outlier_method', 'none'), ('outlier_window', 25),
            ('outlier_threshold', 3.0), ('outlier_quantile', 0.001),
            ('outlier_action', 'median'))})
    z, spans, chan_name, _, _ = load_channel(ns)
    s, _ = preprocess(z, ns)
    origin, end = spans[2]
    n_test = end - origin
    real = z[origin:end]

    gpath = args.generated or os.path.join(args.dir, 'generated', 'generated_test.csv')
    if not os.path.isfile(gpath):
        raise SystemExit(f'{gpath} not found — run generate_gapped.py first.')
    G = np.genfromtxt(gpath, delimiter=',', names=True)
    fc = np.asarray(G['generated'], dtype=float)
    if len(fc) != n_test:
        raise SystemExit(f'{gpath} has {len(fc):,} rows, test span is {n_test:,}.')

    resid_all = z - s
    src = spans[1] if args.residual_source == 'val' else (spans[0][0], origin)
    pool = resid_all[src[0]:src[1]]
    r = pool[-n_test:] if len(pool) >= n_test else np.resize(pool, n_test)

    arms = {}
    for sc in args.scales:
        arms[f'forecast +{sc:g}xresid'] = fc + r * sc
    ret, order, dist = retrieve(s, origin, n_test, L, args.retrieval_k,
                                args.retrieval_mode)
    arms['retrieval'] = ret
    arms['retrieval +resid'] = ret + r
    val_tail = z[spans[1][1] - n_test:spans[1][1]]
    arms['val (reference)'] = val_tail

    print(f'{meta["dataset"]} ch{meta["channel"]} ({chan_name})  '
          f'gap={meta["gap"]:,}  test={n_test:,} steps')
    print(f'  retrieval: best match starts at raw {order[0]:,} '
          f'(shape distance {dist[0]:.4f}), continuation is real data '
          f'from [{order[0] + L:,}, {order[0] + L + n_test:,})')
    print(f'  residual: last {n_test:,} steps of {args.residual_source}')

    from measure_split_distance import REPS, boot
    cfg = argparse.Namespace(n_samples=args.n_samples, repeats=args.repeats,
                             seed=args.seed, n_proj=200, no_c2st=False)
    Wt = windows(real, args.gap_window, args.gap_stride)
    reps_t = {k: f(Wt) for k, f in REPS.items()}

    rows = []
    for name, y in arms.items():
        Wy = windows(np.asarray(y, float), args.gap_window, args.gap_stride)
        d = {k: boot(f(Wy), reps_t[k], cfg, tag=name) for k, f in REPS.items()}
        rows.append(dict(
            name=name, mse=float(np.mean((y - real) ** 2)), std=float(np.std(y)),
            energy=d['raw']['energy'][0], auc=d['raw']['auc'][0],
            energy_revin=d['revin']['energy'][0],
            energy_stats=d['stats']['energy'][0]))

    print(f'\n  {"arm":<22} {"MSE":>8} {"std":>7} | {"energy":>8} {"c2st":>6} '
          f'{"energy(revin)":>14} {"energy(stats)":>14}')
    print('  ' + '-' * 92)
    for r_ in rows:
        print(f'  {r_["name"]:<22} {r_["mse"]:>8.4f} {r_["std"]:>7.4f} | '
              f'{r_["energy"]:>8.4f} {r_["auc"]:>6.3f} {r_["energy_revin"]:>14.4f} '
              f'{r_["energy_stats"]:>14.4f}')
    print(f'  real test std {real.std():.4f}')

    ref = next(r_ for r_ in rows if r_['name'].startswith('val'))
    gen = [r_ for r_ in rows if not r_['name'].startswith('val')]
    best_mse = min(gen, key=lambda r_: r_['mse'])
    best_dist = min(gen, key=lambda r_: r_['energy'])
    print(f'\n  lowest MSE     : {best_mse["name"]}  '
          f'(MSE {best_mse["mse"]:.4f}, energy {best_mse["energy"]:.4f})')
    print(f'  closest in law : {best_dist["name"]}  '
          f'(MSE {best_dist["mse"]:.4f}, energy {best_dist["energy"]:.4f})')
    if best_mse['name'] != best_dist['name']:
        print('  -> the two objectives disagree. MSE rewards the flat arm; the '
              'distribution rewards the textured one. Training on MSE optimises '
              'the wrong one for a guide set.')
    else:
        print('  -> both objectives pick the same arm, so MSE is not actively '
              'misleading here.')
    beats = [r_ for r_ in gen if r_['energy'] < ref['energy']]
    print(f'  arms closer to test than val is: '
          + (', '.join(r_['name'] for r_ in beats) if beats else 'NONE'))

    out = args.out or os.path.join(args.dir, 'generated', 'compare_generators.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as fh:
        json.dump({'arms': rows, 'retrieval_start': int(order[0]),
                   'retrieval_distance': float(dist[0]),
                   'real_std': float(real.std()), 'n_test': int(n_test)}, fh, indent=2)
    print(f'\n-> {out}')


if __name__ == '__main__':
    main()
