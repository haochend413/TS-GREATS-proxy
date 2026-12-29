#!/usr/bin/env python3
"""Same corpus, same arm, same seed, different val blocks — should that differ?

    python tools/check_determinism.py --config configs/grid_31x31.json

Two numbers per (corpus, arm, seed) group, read straight out of the cells'
`results.json`:

    final_test      the test metric at the LAST epoch. Nothing about the val
                    block enters it, and the training trajectory does not depend
                    on val either — so across the cells of one row this must be
                    constant. A spread here is a bug, and this prints which
                    cells disagree.

    selected_test   the test metric at the epoch the val block picked. This is
                    *supposed* to vary: it is the val block doing its second
                    job, and a val that stops training at the wrong moment is a
                    real effect the experiment is measuring.

So: spread in `selected` with none in `final` is the experiment working. Spread
in `final` is not, and the per-epoch traces printed underneath say whether the
weights differ (whole trace differs) or only the scoring does (trace differs by
one constant factor).
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmdproxy.config import Config, load_doc          # noqa: E402
from mmdproxy.experiment import io, sweep             # noqa: E402


# Arms whose training does not read the val block at all, so one corpus at one
# seed must produce one trajectory whatever val the cell was paired with:
#   full / random   never look at val
# The guided arms are a different matter — `greats` scores gradients against val
# every step and `mmd_val` chooses its subset against val, so their trajectories
# differing across val blocks is the experiment working, not a fault.
VAL_INDEPENDENT = ('full', 'random')
VAL_GUIDED = ('greats', 'opus', 'mmd_val', 'mmd_batch')


def collect(doc, metric='mse'):
    """{(corpus, arm, seed): [(val, final, selected, epochs, trace)]}"""
    rows = {}
    for i, name, cell in sweep.cells(doc):
        tn, _, vn = name.partition(' | val ')
        try:
            cfg = Config(cell)
        except SystemExit:
            continue
        res = io.read(cfg.out_dir, 'results.json')
        if not res:
            continue
        for run in res.get('runs', []):
            s = run.get('summary') or {}
            key = (tn, run['arm'], run['seed'])
            rows.setdefault(key, []).append({
                'cell': i, 'val': vn,
                'final': s.get(f'final_test_{metric}'),
                'selected': s.get(f'selected_test_{metric}'),
                'epoch': s.get('selected_epoch'),
                'trace': [e.get(f'test_{metric}') for e in run.get('epochs', [])],
            })
    return rows


def spread(vals):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    if len(v) < 2:
        return None
    return {'n': len(v), 'min': v.min(), 'max': v.max(),
            'pct': 100.0 * (v.max() / v.min() - 1.0) if v.min() > 0 else float('nan')}


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--config', required=True)
    p.add_argument('--set', dest='assignments', action='append', default=None)
    p.add_argument('--out_dir', default=None)
    p.add_argument('--metric', default='mse')
    p.add_argument('--arms', nargs='+', default=list(VAL_INDEPENDENT),
                   help='Arms to check. Default: the ones that never read the '
                        'val block, so a difference across val blocks is a bug. '
                        'Pass "all" to include the guided arms, which are '
                        'SUPPOSED to differ.')
    p.add_argument('--top', type=int, default=25, help='groups printed')
    args = p.parse_args()

    doc = load_doc(args.config, args.assignments)
    if args.out_dir:
        doc['out_dir'] = args.out_dir
    if args.arms == ['all']:
        args.arms = None
    rows = collect(doc, args.metric)
    if not rows:
        raise SystemExit('no results.json found under this config')

    groups = [(k, v) for k, v in rows.items() if len(v) > 1
              and (not args.arms or k[1] in args.arms)]
    if not groups:
        raise SystemExit('every (corpus, arm, seed) appears in only one cell — '
                         'nothing to compare. Is the val axis a real axis?')

    print(f'\n{len(groups)} (corpus, arm, seed) group(s) spanning >1 val block'
          f'   metric {args.metric}'
          + (f'\narms {list(args.arms)}: none of these reads the val block, so '
             'final_test must be constant across a row' if args.arms else
             '\nall arms, including the guided ones — those SHOULD vary')
          + '\n')
    hdr = (f'{"corpus":<32}{"arm":<9}{"sd":>3}{"cells":>6}  '
           f'{"final_test spread":>26}  {"selected_test spread":>26}')
    print(hdr + '\n' + '-' * len(hdr))
    bad = []
    for key, got in sorted(groups, key=lambda kv: kv[0]):
        f, s = spread([g['final'] for g in got]), spread([g['selected'] for g in got])
        fs = f'{f["min"]:.5f}..{f["max"]:.5f} {f["pct"]:+6.2f}%' if f else '-'
        ss = f'{s["min"]:.5f}..{s["max"]:.5f} {s["pct"]:+6.2f}%' if s else '-'
        print(f'{key[0][:32]:<32}{key[1]:<9}{key[2]:>3}{len(got):>6}  {fs:>26}  {ss:>26}')
        if f and f['max'] > f['min'] * (1 + 1e-9):
            bad.append((key, got, f))

    if not bad:
        print('\nfinal_test is constant within every group — these runs are '
              'identical across\nval blocks, so the variation you see is the '
              'epoch each val block selected.\nThat is the experiment, not a bug.')
        return

    print(f'\n{len(bad)} group(s) where final_test VARIES across val blocks. '
          'That should not happen:\n')
    for key, got, f in bad[:args.top]:
        print(f'  {key[0]}  {key[1]}  seed {key[2]}   '
              f'{f["min"]:.6f}..{f["max"]:.6f}  ({f["pct"]:+.2f}%)')
        ref = None
        for g in sorted(got, key=lambda g: (g['final'] is None, g['final'])):
            t = [round(x, 8) for x in (g['trace'] or []) if x is not None]
            # A trace that differs by one constant factor is a scaling
            # difference and the weights are the same; a trace that differs in
            # shape means the runs really diverged.
            tag = ''
            if ref is None:
                ref = t
            elif len(t) == len(ref) and len(t):
                r = np.array(t) / np.array(ref)
                tag = ('  [same weights, rescaled x%.5f]' % r.mean()
                       if np.allclose(r, r[0], rtol=1e-6) else
                       '  [DIFFERENT TRAJECTORY]')
            print(f'      val {g["val"][:36]:<36} final {g["final"]:.6f}'
                  f'  epoch {g["epoch"]}{tag}')
        print()


if __name__ == '__main__':
    main()
