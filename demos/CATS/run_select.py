#!/usr/bin/env python3
"""Step 1 of the selection-corpus study: train each selector, keep what it chose.

One training source, one val block, one test block — given as a study dict, the
same shape `run_source.py` reads:

    {"train": [["ETTh1", "OT", "0:8"]],     one source: the corpus every method
     "val":    ["ETTh1", "OT", "8:9"],      selects *from*
     "test":   ["ETTh1", "OT", "9:10"]}     val guides selection and early
                                            stopping; test is only ever measured

One run per selection method, per seed. Every run trains the same model on the
same pool with the same schedule; the only thing that differs is which half of
each batch survives to the optimiser. Every surviving window is recorded, epoch
by epoch (`select_data.SelectionRecorder`), and written to

    <out>/selected/<method>_seed<s>.npz     e1, e2, ... : [N, T, C] windows

which `select_gap.py` then treats as a dataset in its own right and measures
against val and test.

Methods
-------
    baseline    train.py with --select_ratio 0.5 — random half of every batch.
                The null selector, and the reference the others are read against.
    greats      train_greats.py — ghost-gradient top-50% against a fresh guiding
                minibatch drawn from the val block.
    saga        train_greats_saga.py — the same top-k, but the guiding direction
                is a SAGA control-variate estimate of the whole val pool's
                gradient rather than one 32-sample mean.
    full        train.py with --select_ratio 1.0 — no selection at all. The
                anchor: its corpus is the training pool itself, so its distance
                to val and test is the "before selection" number every other
                curve is a departure from.

What is also recorded
---------------------
Per (method, seed, epoch): MSE and MAE on val and test, exactly as `run_source.py`
records them. The distributional result is only interesting next to the losses —
"selection pulled the corpus toward test" and "selection produced a better model
on test" are different claims, and this study can make both.

Usage
-----
    python run_select.py --train_config select_study.json --dataset_path ../local_data \
        --methods baseline greats saga --train_epochs 15 --gpu 0

    python run_select.py --train ETTh1:OT:0:8 --val ETTh1:OT:8:9 --test ETTh1:OT:9:10 \
        --dataset_path ../local_data --methods baseline greats saga
"""

import os
import sys
import json
import time
import shlex
import argparse

import numpy as np
import torch

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from source_data import (patched_providers, slug, add_study_args,
                         build_bundle, study_slug)
from run_ablation import METHODS, _SHARED, _import_method, _parse, eval_checkpoints
from select_data import (SELECT_METHODS, SelectionRecorder, recording,
                         guiding_dataset, corpus_path)


# ---------------------------------------------------------------------------
# Command lines
# ---------------------------------------------------------------------------

def _argv_for(name, args, bundle, ckpt_dir):
    """The command line this method would have been launched with.

    `--greats_data` is keyed off the arm's *script* rather than its name: `full`
    and `baseline` are both train.py, which has no such flag, and handing it one
    is a parse error rather than a no-op. The patched provider ignores both
    --data and --greats_data anyway — the pools are already fixed by `bundle` —
    but they must parse, and they are what lands in the run's config.json, so
    they are set to the truth.
    """
    guided = METHODS[name]['module'] != 'train'
    datasets = []
    for s in bundle.arms[bundle.arm_names[0]]:
        if s.data not in datasets:
            datasets.append(s.data)
    argv = ['--data'] + datasets
    if guided:
        argv += ['--greats_data', bundle.val.data]
    for key in _SHARED:
        val = getattr(args, key, None)
        if val is None:
            continue
        argv += [f'--{key}', str(val)]
    if args.select_ratio is not None:
        argv += ['--select_ratio', str(args.select_ratio)]
    argv += METHODS[name]['flags']
    argv += ['--checkpoints', ckpt_dir]
    for who, flags in (args.extra or []):
        if who in ('all', name):
            argv += shlex.split(flags)
        elif who not in METHODS:
            raise SystemExit(f'--extra {who!r}: not a method name (or "all"); '
                             f'have {list(METHODS)}')
    return argv


def summarize(rows, metric='mse'):
    """selected / final / oracle — the same three numbers run_source.py derives."""
    if not rows:
        return {}
    out = {'epochs': len(rows)}
    last = rows[-1]
    for m in ('mse', 'mae'):
        if f'test_{m}' in last:
            out[f'final_test_{m}'] = last[f'test_{m}']
            out[f'oracle_test_{m}'] = min(r[f'test_{m}'] for r in rows)
    if f'val_{metric}' in last and f'test_{metric}' in last:
        best = min(rows, key=lambda r: r[f'val_{metric}'])
        out['selected_epoch'] = best['epoch']
        out[f'selected_val_{metric}'] = best[f'val_{metric}']
        for m in ('mse', 'mae'):
            if f'test_{m}' in best:
                out[f'selected_test_{m}'] = best[f'test_{m}']
    return out


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def selftest(args, bundle, out_dir):
    """Prove the pool, the guide and the recorder all land where they should.

    Three substitutions hold this study up, and each of them would fail silently:
    a provider that missed would train on the wrong corpus, a guiding pool that
    missed would select against the wrong target, and a step patch that missed
    would record nothing while training perfectly well. All three produce a
    complete-looking set of figures.
    """
    ok = True
    arm = bundle.arm_names[0]
    want_train, want_val, _ = bundle.for_arm(arm)
    for name in args.methods:
        mod = _import_method(name)
        ns = _parse(mod, _argv_for(name, args, bundle,
                                   os.path.join(out_dir, '_selftest')))
        build_guide = guiding_dataset(name, mod)
        with patched_providers(bundle, arm):
            train_ds, loader = mod._data_provider(ns, 'train')
            got = None if build_guide is None else build_guide(ns)
        good_train = train_ds is want_train and len(train_ds) == bundle.budget
        good_guide = got is None or got is want_val

        # The recorder's epoch arithmetic assumes drop_last, so the number it
        # will divide by is checked here against the loader that will be used.
        spe = len(train_ds) // ns.batch_size
        good_steps = spe == len(loader)

        patched = [n for n in ('training_step', '_weighted_training_loss')
                   if hasattr(mod, n)]
        ok &= good_train and good_guide and good_steps and bool(patched)
        print(f'  {name:<12} train={len(train_ds):,} (budget {bundle.budget:,}) '
              f'{"OK" if good_train else "MISMATCH"}'
              + (f'   guide -> {"val" if good_guide else "SOMETHING ELSE"} '
                 f'{"OK" if good_guide else "MISMATCH"}'
                 if build_guide is not None else '   guide -> none (unguided arm)')
              + f'   steps/epoch={spe} {"OK" if good_steps else "MISMATCH"}'
              + f'   record via {patched or "NOTHING TO PATCH"}', flush=True)
    if not ok:
        raise SystemExit('self-test failed: a substitution did not reach every arm')
    print('  self-test passed', flush=True)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_one(name, seed, args, bundle, out_dir, device):
    mod = _import_method(name)
    arm = bundle.arm_names[0]

    ckpt_dir = os.path.join(out_dir, 'runs', name, f'seed{seed}')
    os.makedirs(ckpt_dir, exist_ok=True)
    argv = _argv_for(name, args, bundle, ckpt_dir)
    ns = _parse(mod, argv)

    train_ds, val_ds, test_ds = bundle.for_arm(arm)
    m = bundle.meta()
    print(f'\n=== {name}  seed={seed} ===', flush=True)
    print(f'  train {len(train_ds):,} windows   val {m["val"]["label"]} '
          f'{len(val_ds):,}w   test {m["test"]["label"]} {len(test_ds):,}w',
          flush=True)
    print(f'  argv: {" ".join(argv)}', flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    # drop_last=True in the patched provider, so this is exact.
    rec = SelectionRecorder(
        steps_per_epoch=len(train_ds) // ns.batch_size,
        n_epochs=ns.train_epochs, pred_len=ns.pred_len,
        cap=args.record_cap, seed=seed)

    t0 = time.time()
    with patched_providers(bundle, arm), recording(mod, rec):
        mod.train(ns)
    train_secs = time.time() - t0
    rec.check()

    npz = corpus_path(out_dir, name, seed)
    os.makedirs(os.path.dirname(npz), exist_ok=True)
    rec.save(npz)
    s = rec.summary()
    print(f'  recorded {sum(s["selected_per_epoch"].values()):,} selected windows '
          f'over {len(s["epochs_seen"])} epochs '
          f'({s["mean_kept_per_step"]:.1f}/step of {ns.batch_size}) -> {npz}',
          flush=True)

    eval_sets = {}
    if 'val' in args.eval_splits:
        eval_sets['val'] = val_ds
    if 'test' in args.eval_splits:
        eval_sets['test'] = test_ds
    if 'train' in args.eval_splits:
        eval_sets['train'] = train_ds
    print(f'  training done in {train_secs / 60:.1f} min — scoring checkpoints '
          f'on {list(eval_sets)}', flush=True)
    rows = eval_checkpoints(ns, mod, ckpt_dir, ns.train_epochs, eval_sets, device)

    return {
        'method': name, 'seed': seed, 'arm': arm,
        'ckpt_dir': ckpt_dir, 'corpus': os.path.relpath(npz, out_dir),
        'argv': argv, 'train_secs': train_secs,
        'n_train_windows': len(train_ds), 'n_val_windows': len(val_ds),
        'n_test_windows': len(test_ds),
        'selection': rec.summary(),
        'epochs': rows,
        'summary': summarize(rows),
    }


def build_args():
    p = argparse.ArgumentParser(
        description='Selection-corpus study: one source, one val, one test; '
                    'record what each selector kept')
    add_study_args(p)
    p.add_argument('--methods', type=str, nargs='+', default=SELECT_METHODS,
                   choices=list(METHODS))
    p.add_argument('--seeds', type=int, nargs='+', default=[0],
                   help='One run per seed per method; the spread is the error bar.')
    p.add_argument('--eval_splits', type=str, nargs='+',
                   default=['val', 'test'], choices=['val', 'test', 'train'])
    p.add_argument('--record_cap', type=int, default=4000,
                   help='Windows kept per epoch, reservoir-sampled from everything '
                        'that epoch selected. 4,000 already gives select_gap.py '
                        'eight independent 500-window subsamples, which is what its '
                        'error bars are made of; more costs RAM and buys nothing. '
                        '0 disables the cap.')
    # Training / model — forwarded to every method
    p.add_argument('--features', type=str, default='S', choices=['M', 'S'],
                   help='Recorded in config.json only; the source is one channel '
                        'wide by construction here.')
    p.add_argument('--target', type=str, default='OT')
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--train_epochs', type=int, default=15)
    p.add_argument('--learning_rate', type=float, default=1e-4)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--select_ratio', type=float, default=0.5,
                   help='Random keep-fraction where a method is not selecting — '
                        'the whole run for `baseline`, the warmup steps for the '
                        'guided arms. Keeps every arm at the same number of '
                        'samples per step, which is what makes the recorded '
                        'corpora the same size.')
    p.add_argument('--d_model', type=int, default=256)
    p.add_argument('--d_ff', type=int, default=256)
    p.add_argument('--n_heads', type=int, default=16)
    p.add_argument('--d_layers', type=int, default=3)
    p.add_argument('--patch_len', type=int, default=24)
    p.add_argument('--stride', type=int, default=24)
    p.add_argument('--dropout', type=float, default=0.2)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--extra', action='append', nargs=2, default=None,
                   metavar=('METHOD', 'FLAGS'),
                   help='Raw flags appended to one method\'s command line, where '
                        'METHOD is a method name or "all". Repeatable, and later '
                        'flags win over the per-method defaults.')
    p.add_argument('--out_dir', type=str, default=None,
                   help='Default: ./ablation/sel_<test data>_ch<channel>_... — the '
                        'same place select_gap.py writes select_gap.json.')
    p.add_argument('--selftest', action='store_true',
                   help='Check the pool, the guide and the step patch all land '
                        'where they should, then exit.')
    p.add_argument('--dry_run', action='store_true',
                   help='Print the geometry and each command line, train nothing.')
    return p.parse_args()


def default_out_dir(bundle):
    return os.path.join(MODEL_DIR, 'ablation',
                        'sel_' + study_slug(bundle)[len('src_'):])


def main():
    args = build_args()
    bundle = build_bundle(args)
    if len(bundle.arm_names) != 1:
        raise SystemExit(
            f'this study takes exactly one training source; got '
            f'{len(bundle.arm_names)}: {bundle.arm_names}. Every method here '
            'selects from the same pool — varying the pool as well is what '
            'run_source.py is for.')
    if len(bundle.val_names) != 1:
        raise SystemExit(
            f'this study takes exactly one val; got {len(bundle.val_names)}: '
            f'{bundle.val_names}. Every method here is guided by the same block, '
            'and the corpus each one selects is measured against it — varying '
            'the val as well is what run_source.py is for. Note that declaring '
            'the extra vals also shrank the training pool, since a source drawn '
            'from a val dataset loses every val block.')
    if args.out_dir is None:
        args.out_dir = default_out_dir(bundle)
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    bundle.print_summary()
    print(f'device={device}  methods={args.methods}  seeds={args.seeds}\n'
          f'  -> {len(args.methods) * len(args.seeds)} runs', flush=True)

    if args.selftest:
        selftest(args, bundle, args.out_dir)
        return

    if args.dry_run:
        for name in args.methods:
            print(f'\n{name}:\n  ' + ' '.join(
                _argv_for(name, args, bundle,
                          os.path.join(args.out_dir, 'runs', name, 'seedS'))))
        return

    res_path = os.path.join(args.out_dir, 'results.json')
    m = bundle.meta()
    results = {
        'config': {k: v for k, v in vars(args).items()},
        'val': m['val'], 'test': m['test'], 'n_blocks': bundle.n_blocks,
        'arm': bundle.arm_names[0], 'arm_info': bundle.summary()[0],
        'budget': bundle.budget,
        'runs': [],
    }
    # Merge rather than overwrite: this is how a second --methods invocation, or
    # a second GPU, extends the study.
    if os.path.exists(res_path):
        with open(res_path) as f:
            prev = json.load(f)
        redo = {(mm, s) for mm in args.methods for s in args.seeds}
        results['runs'] = [r for r in prev.get('runs', [])
                           if (r['method'], r['seed']) not in redo]
        print(f'  resuming {res_path}: kept {len(results["runs"])} earlier runs',
              flush=True)

    for name in args.methods:
        for seed in args.seeds:
            rec = run_one(name, seed, args, bundle, args.out_dir, device)
            results['runs'].append(rec)
            with open(res_path, 'w') as f:
                json.dump(results, f, indent=2)

    print(f'\nResults saved -> {res_path}', flush=True)
    print('Now measure:  python select_gap.py --dir ' + args.out_dir, flush=True)


if __name__ == '__main__':
    main()
