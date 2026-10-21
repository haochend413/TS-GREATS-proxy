#!/usr/bin/env python3
"""Step 2 of the selection-corpus study: how far is what each selector kept?

`run_select.py` writes, per method and epoch, the windows that method actually
trained on. This measures the two-sample distance from each of those corpora to
the fixed val block and to the fixed test block, which is the whole result: does
selecting by gradient alignment move the training distribution toward the target,
and toward which target?

    corpus(method, epoch)  ->  val      the block selection is optimising against
    corpus(method, epoch)  ->  test     the block nobody is allowed to look at

Read against three anchors, all measured the same way and on the same axis:

    full pool -> val/test   the corpus before any selection. Every curve is a
                            departure from this line; a selector that does not
                            move off it is not changing the distribution it
                            trains on, whatever it is doing to the gradients.
    baseline  -> val/test   random 50% of every batch. A resampling of the pool
                            that keeps its distribution, so it should sit on the
                            full-pool line up to sampling noise — which is what
                            makes it the honest null, and what says how much of
                            any movement is just the smaller sample size.
    val -> test             drift between the two evaluated blocks. The floor:
                            no corpus can be closer to test than val is without
                            being closer to test than the thing selecting it.

The representation is `revin` — per-window instance normalisation, what the
backbone actually sees (model.py:63-65). Level and scale are divided out, so the
distance is about the shape of the dynamics, which is the only part of a window a
selector can be choosing on that also transfers.

One bandwidth for everything
----------------------------
Gamma is fixed once from the pooled windows of every corpus, every epoch, plus
val, test and the full pool — because these numbers are read *against each
other*, across methods and across epochs. A per-pair median heuristic would
rescale each comparison by its own spread and the curves would then partly plot
bandwidth rather than distance.

The study is rebuilt from `results.json`, not from flags given here, so the
blocks measured against are by construction the blocks that were trained on.

Usage
-----
    python select_gap.py --dir ./ablation/sel_ETTh1_chOT_valP8_testP9
    python select_gap.py --dir ... --repr revin raw --repeats 16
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

from source_data import build_bundle
from source_gap import shared_gamma, bootstrap
from select_data import load_corpus, slice_on
from measure_split_distance import REPS

# Keys of `results.json['config']` that define the study. Named explicitly rather
# than passing the whole namespace through, so a training flag that has nothing
# to do with the geometry (--gpu, --methods) cannot end up looking like one.
_STUDY_KEYS = ('train_config', 'train', 'val_specs', 'test_spec', 'n_blocks',
               'dataset_path', 'cache_dir', 'seq_len', 'label_len', 'pred_len',
               'budget', 'budget_mode', 'budget_seed', 'overlap', 'scale',
               'context')


def study_from_results(res, dataset_path=None):
    """Rebuild the exact bundle `run_select.py` trained on."""
    cfg = res['config']
    missing = [k for k in _STUDY_KEYS if k not in cfg]
    if missing:
        raise SystemExit(f'results.json was written by an older run_select.py — '
                         f'its config has no {missing}. Re-run the sweep.')
    ns = argparse.Namespace(**{k: cfg[k] for k in _STUDY_KEYS})
    if dataset_path:
        ns.dataset_path = dataset_path
    return build_bundle(ns)


def _even(W, k):
    """`k` windows evenly spread through a corpus, or all of them if fewer."""
    if W is None or k is None or len(W) <= k:
        return W
    return W[(np.arange(k) * len(W) // k).astype(int)]


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------

def collect(res, out_dir, args, bundle):
    """{(method, seed): {epoch: [N, T, C]}} plus the union corpus per run."""
    seq_len = res['config']['seq_len']
    runs = {}
    for r in res['runs']:
        path = os.path.join(out_dir, r['corpus'])
        if not os.path.exists(path):
            print(f'  {r["method"]} seed {r["seed"]}: {path} missing — skipped',
                  flush=True)
            continue
        c = load_corpus(path)
        per_epoch = {k: _even(slice_on(W, args.on, seq_len), args.pool)
                     for k, W in c['windows'].items()}
        # The union is the corpus "the run trained on" with the epoch structure
        # collapsed — the question asked without the time axis, which is the
        # form the study was specified in. Subsampled evenly across epochs
        # rather than pooled and cut, so a long run does not become a picture of
        # its last epochs.
        per = max(1, args.pool // max(1, len(per_epoch)))
        union = [_even(W, per) for W in per_epoch.values() if W is not None]
        runs[(r['method'], r['seed'])] = {
            'epochs': per_epoch,
            'union': np.concatenate(union, axis=0) if union else None,
            'counts': c['counts'],
        }
    return runs


def measure(res, runs, bundle, args):
    seq_len = res['config']['seq_len']
    arm = res['arm']

    W_val = bundle.val_ds.window_array(on=args.on, pool=args.pool)
    W_test = bundle.test_ds.window_array(on=args.on, pool=args.pool)
    W_pool = bundle.windows(arm, on=args.on, pool=args.pool)

    out = {}
    for rep_name in args.repr:
        fn = REPS[rep_name]
        R_val, R_test, R_pool = fn(W_val), fn(W_test), fn(W_pool)

        R = {}
        for key, d in runs.items():
            R[key] = {
                'epochs': {k: fn(W) for k, W in d['epochs'].items() if W is not None},
                'union': None if d['union'] is None else fn(d['union']),
            }

        every = [R_val, R_test, R_pool]
        for d in R.values():
            every += list(d['epochs'].values())
        gamma = None if args.per_pair_gamma else shared_gamma(every, args.seed)

        rows = []
        for (method, seed), d in R.items():
            per_epoch = []
            for ep in sorted(d['epochs']):
                A = d['epochs'][ep]
                per_epoch.append({
                    'epoch': int(ep),
                    'n_windows': int(len(A)),
                    'n_selected': int(runs[(method, seed)]['counts'].get(ep, 0)),
                    'to_val': bootstrap(A, R_val, args, gamma, f'{rep_name}v{method}{ep}'),
                    'to_test': bootstrap(A, R_test, args, gamma, f'{rep_name}t{method}{ep}'),
                })
                print(f'  [{rep_name}] {method:<10} seed {seed} e{ep:<3} '
                      f'-> val {per_epoch[-1]["to_val"]["mmd2"]["mean"]:+.5f}   '
                      f'-> test {per_epoch[-1]["to_test"]["mmd2"]["mean"]:+.5f}',
                      flush=True)
            row = {'method': method, 'seed': seed, 'per_epoch': per_epoch}
            if d['union'] is not None:
                row['union'] = {
                    'n_windows': int(len(d['union'])),
                    'to_val': bootstrap(d['union'], R_val, args, gamma,
                                        f'{rep_name}uv{method}'),
                    'to_test': bootstrap(d['union'], R_test, args, gamma,
                                         f'{rep_name}ut{method}'),
                }
                print(f'  [{rep_name}] {method:<10} seed {seed} UNION '
                      f'-> val {row["union"]["to_val"]["mmd2"]["mean"]:+.5f}   '
                      f'-> test {row["union"]["to_test"]["mmd2"]["mean"]:+.5f}',
                      flush=True)
            rows.append(row)

        anchors = {
            'pool_to_val': bootstrap(R_pool, R_val, args, gamma, 'pv'),
            'pool_to_test': bootstrap(R_pool, R_test, args, gamma, 'pt'),
            'val_to_test': bootstrap(R_val, R_test, args, gamma, 'vt'),
        }
        for k, v in anchors.items():
            print(f'  [{rep_name}] ANCHOR {k:<14} '
                  + '  '.join(f'{m}={s["mean"]:+.5f}±{s["std"]:.4f}'
                              for m, s in v.items()), flush=True)

        out[rep_name] = {
            'gamma': None if gamma is None else float(gamma),
            'runs': rows,
            'anchors': anchors,
            'n_val_windows': int(len(R_val)),
            'n_test_windows': int(len(R_test)),
            'n_pool_windows': int(len(R_pool)),
        }
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(
        description='Distance from each selected corpus to the fixed val/test blocks')
    p.add_argument('--dir', type=str, required=True,
                   help='A run_select.py output directory (holds results.json '
                        'and selected/).')
    p.add_argument('--dataset_path', type=str, default=None,
                   help='Override only if the data has moved since the sweep.')
    p.add_argument('--on', type=str, default='xy', choices=['x', 'y', 'xy'],
                   help='Compare input windows, target windows, or both.')
    p.add_argument('--repr', type=str, nargs='+', default=['revin'],
                   choices=list(REPS),
                   help='Window representations. `revin` alone by default — it is '
                        'what the backbone sees, and the only one whose distance '
                        'is about the shape of the dynamics rather than the '
                        "series' own standardisation.")
    p.add_argument('--pool', type=int, default=2000,
                   help='Windows kept per corpus before subsampling.')
    p.add_argument('--n_samples', type=int, default=500,
                   help='Windows per distance evaluation.')
    p.add_argument('--repeats', type=int, default=8,
                   help='Independent subsamples; the spread becomes the error bar.')
    p.add_argument('--n_proj', type=int, default=256, help='Slices for SWD.')
    p.add_argument('--no_c2st', action='store_true',
                   help='Skip the classifier two-sample test (the slow one).')
    p.add_argument('--per_pair_gamma', action='store_true',
                   help='Median-heuristic bandwidth per pair instead of one shared '
                        'one. Makes the epochs and methods less comparable.')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def main():
    args = build_args()
    res_path = os.path.join(args.dir, 'results.json')
    if not os.path.exists(res_path):
        raise SystemExit(f'{res_path} not found — run run_select.py first')
    with open(res_path) as f:
        res = json.load(f)

    bundle = study_from_results(res, args.dataset_path)
    bundle.print_summary()

    runs = collect(res, args.dir, args, bundle)
    if not runs:
        raise SystemExit('no recorded corpora found under '
                         f'{os.path.join(args.dir, "selected")}')

    out = {
        'config': {k: v for k, v in vars(args).items()},
        'val': res['val'], 'test': res['test'], 'arm': res['arm'],
        'budget': res['budget'],
        'methods': sorted({m for m, _ in runs}),
        'seeds': sorted({s for _, s in runs}),
        'distances': measure(res, runs, bundle, args),
    }
    path = os.path.join(args.dir, 'select_gap.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\nGap saved -> {path}', flush=True)
    print('Now plot:  python plot_select.py --dir ' + args.dir, flush=True)


if __name__ == '__main__':
    main()
