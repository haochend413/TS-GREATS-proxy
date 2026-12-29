#!/usr/bin/env python3
"""Compare second-order GREATS and OPUS with the saved random and GREATS runs.

The new arms live in their own results root because their selector options
differ. This pairs each new run with the old one of the same cell, model and
seed, after checking that everything except the selector options matches.
Reads saved files only; trains and evaluates nothing.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmdproxy.selection.recorder import load_record

KEY = 'last_test_mse'


def load(path):
    """({(arm, seed): run}, fingerprint without the selector options)."""
    doc = json.loads(path.read_text())
    same = {k: v for k, v in doc['source_fingerprint'].items() if k != 'selection_options'}
    return {(r['arm'], r['seed']): r for r in doc['runs']}, same


def kept_overlap(a, b):
    """Fraction of `a`'s kept windows that `b` kept too, over all epochs.

    The same seed shuffles both runs alike and an epoch offers a window at most
    once, so comparing per epoch compares the same batches."""
    if not (a.exists() and b.exists()):
        return float('nan')
    a, b = load_record(a), load_record(b)
    same = sum(len(np.intersect1d(a['kept'][e], b['kept'][e])) for e in a['epochs'])
    return same / sum(len(a['kept'][e]) for e in a['epochs'])


def compare(old_root, new_root):
    rows, skipped = [], []
    for new_path in sorted(new_root.glob('*/*/results_last.json')):
        rel = new_path.relative_to(new_root)
        old_path = old_root / rel
        if not old_path.exists():
            skipped.append(f'{rel.parent}: no old results_last.json')
            continue
        (new, new_id), (old, old_id) = load(new_path), load(old_path)
        if new_id != old_id:
            differ = sorted(k for k in set(new_id) | set(old_id)
                            if new_id.get(k) != old_id.get(k))
            raise SystemExit(f'{rel.parent}: old and new runs differ in {differ}, '
                             'not only in selector options')
        for seed in sorted({s for _, s in new}):
            runs = {'random': old.get(('random', seed)),
                    'greats_old': old.get(('greats', seed)),
                    'greats_new': new.get(('greats', seed)),
                    'opus': new.get(('opus', seed))}
            missing = [k for k, r in runs.items()
                       if r is None or (r.get('summary') or {}).get(KEY) is None]
            if missing:
                skipped.append(f'{rel.parent} seed {seed}: missing {", ".join(missing)}')
                continue
            row = {'cell': rel.parts[0], 'model': rel.parts[1], 'seed': seed}
            row.update({k: r['summary'][KEY] for k, r in runs.items()})

            def record(root, arm):
                return root / rel.parent / 'runs' / f'{arm}_seed{seed}' / 'selection.npz'
            base = record(old_root, 'greats')
            row['new_vs_old_kept'] = kept_overlap(record(new_root, 'greats'), base)
            row['opus_vs_old_kept'] = kept_overlap(record(new_root, 'opus'), base)
            rows.append(row)
    return rows, skipped


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--old', type=Path, required=True, help='Root with random and first-order GREATS')
    p.add_argument('--new', type=Path, required=True, help='Root with second-order GREATS and OPUS')
    args = p.parse_args(argv)
    rows, skipped = compare(args.old, args.new)
    for s in skipped:
        print(f'skipped  {s}')
    if not rows:
        raise SystemExit('no complete pairs to compare; run the last_eval stage on both roots')

    print('\nFinal-epoch test MSE. "kept" = share of windows also kept by the old '
          'GREATS (0.50 is chance).\n')
    print(f'{"model":<9}{"random":>9}{"old GR":>9}{"new GR":>9}{"OPUS":>9}'
          f'{"new kept":>10}{"OPUS kept":>10}  cell')
    for r in rows:
        print(f'{r["model"]:<9}{r["random"]:>9.4f}{r["greats_old"]:>9.4f}'
              f'{r["greats_new"]:>9.4f}{r["opus"]:>9.4f}{r["new_vs_old_kept"]:>10.3f}'
              f'{r["opus_vs_old_kept"]:>10.3f}  {r["cell"]} seed {r["seed"]}')

    by_model = defaultdict(list)
    for r in rows:
        by_model[r['model']].append(r)
    print('\nMean reduction in test MSE against random, % (positive is better)')
    print(f'{"model":<9}{"pairs":>6}{"old GR":>9}{"new GR":>9}{"OPUS":>9}')
    for model, group in sorted(by_model.items()):
        gain = [np.mean([100 * (r['random'] - r[a]) / r['random'] for r in group])
                for a in ('greats_old', 'greats_new', 'opus')]
        print(f'{model:<9}{len(group):>6}' + ''.join(f'{g:>9.2f}' for g in gain))
    return rows


if __name__ == '__main__':
    main()
