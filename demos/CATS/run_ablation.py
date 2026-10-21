#!/usr/bin/env python3
"""Step 2 of the guiding-set ablation: train once per guiding block.

For each block k in the train region, run guided training with **block k as the
guiding set and the other eight blocks as the training set**, then score the
result on the fixed test block. Everything except the guiding set is held
constant across the nine runs — same model, same optimiser, same number of
training windows, same test block — so the only thing that varies is where in
the timeline the guidance came from, which `ablation_gap.py` has already turned
into a number.

Methods
-------
    baseline      train.py — no guidance at all. The control: it still leaves
                  block k out of training, so it isolates how much of any
                  effect is "which data was trained on" rather than "which data
                  guided the selection".
    greats        train_greats.py — one-pass ghost-gradient GREATS scoring.
    saba_greats   train_greats_saba_new.py --saba — GREATS with the projected
                  Fisher preconditioner.

Adding a method: give `METHODS` an entry naming the script (which must live in
this directory and expose `train`, `build_args` and `build_model`) plus the
flags that make it that method. Nothing else needs changing — the data patch
finds any module in this directory that resolves a provider name, so a new
variant is wired in by the same mechanism as the three above.

The training code is imported and called unmodified. The only thing this script
changes is where the data comes from: `ablation_data.patched_providers` swaps
the provider functions those modules resolve at call time, so 'train' means the
eight blocks, 'val' means block k (which is what every guiding path in those
scripts reads), and 'test' means the test block.

What gets recorded
------------------
Per (method, split, seed, epoch): MSE and MAE on the guiding block and on test.
Three summary numbers are then derived per run, because they answer different
questions and can disagree:

    selected  test metric at the epoch with the lowest *guiding* loss. The
              honest number — it is the model you would actually ship, chosen
              the way this setup lets you choose it. A guiding block far from
              test hurts twice here: worse selection during training, and a
              worse early-stopping signal.
    final     test metric at the last epoch. No model selection at all.
    oracle    best test metric over all epochs. Not achievable, but it separates
              "the training was worse" from "the stopping signal was worse":
              if `oracle` is flat across blocks and `selected` is not, the
              guiding set was only ever a bad *validator*.

Usage
-----
    python run_ablation.py --data ETTh1 --dataset_path ../local_data --channel 6 \
        --methods greats --train_epochs 15 --gpu 0

    # all three arms, three seeds each, on the same geometry as ablation_gap.py
    python run_ablation.py --data electricity --dataset_path ../local_data \
        --channel 5 --methods baseline greats saba_greats --seeds 0 1 2 \
        --train_epochs 15 --out_dir ./ablation/electricity_ch5
"""

import sys
import os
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

from ablation_data import load_scaled_series, AblationSplits, patched_providers


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------
#
# `flags` are the method's own switches — the ones that make it that method
# rather than another. Data geometry, model size and the training schedule are
# shared by every arm and are added by `_argv_for`; --extra is appended last so
# a command line can override anything here.

METHODS = {
    'baseline': dict(
        module='train',
        flags=[],
    ),
    'greats': dict(
        module='train_greats',
        flags=['--guiding_size', '32', '--guiding_random',
               '--selection_ratio', '0.5', '--greats_start_step', '100'],
    ),
    'saba_greats': dict(
        module='train_greats_saba_new',
        flags=['--saba', '--selection_ratio', '0.5', '--greats_start_step', '100',
               '--saga_proj_rank', '8', '--saga_pool_size', '4096',
               '--saga_init_size', '4096', '--saga_chunk_size', '64',
               '--fisher_init_size', '4096', '--fisher_solve', 'cg',
               '--fisher_cg_iters', '5', '--fisher_log_every', '200'],
    ),
    # The same top-k as `greats`, but the guiding direction is a SAGA
    # control-variate estimate of the *whole* val pool's gradient rather than the
    # mean of one 32-sample minibatch.
    'saga': dict(
        module='train_greats_saga',
        flags=['--selection_ratio', '0.5', '--greats_start_step', '100',
               '--saga_pool_size', '4096', '--saga_init_size', '4096',
               '--saga_batch_size', '32', '--saga_chunk_size', '64',
               '--saga_proj_rank', '8'],
    ),
    # The no-selection anchor: train.py with the whole batch kept, against
    # `baseline`'s random half. Not a guided arm — it reads no val block during
    # training at all.
    'full': dict(
        module='train',
        flags=['--select_ratio', '1.0'],
    ),
    # The oracle-selection arm: plain train.py on the subset `source_subset.py`
    # already chose by minimising MMD^2 to test. `--select_ratio 1.0` is the
    # point of it — the downsampling happened offline, against the real test
    # distribution, so throwing away half of each batch on top would undo
    # exactly the choice being tested. Not guided: it reads no val block while
    # training either, so one model per source serves every val.
    #
    # Read against `baseline`, which sees the full pool and keeps a random half
    # of each batch: the two put the same number of windows through the
    # optimiser per epoch, and differ only in *which* windows. That difference
    # is the whole experiment.
    'mmd_opt': dict(
        module='train',
        flags=['--select_ratio', '1.0'],
    ),
    # The reachable version of `mmd_opt`: the subset was chosen by minimising
    # MMD^2 to the run's *val* block, not to test, which is all a real selector
    # can do — nobody has the test block at selection time. Still scored on
    # test. `mmd_opt` minus `mmd_opt_val` is the price of not being able to see
    # the target; `baseline` minus `mmd_opt_val` is what distribution-matched
    # selection is actually worth in practice.
    #
    # Its training set is a property of the (corpus, val) pair, so unlike every
    # other train.py arm it cannot share one model across the vals.
    'mmd_opt_val': dict(
        module='train',
        flags=['--select_ratio', '1.0'],
    ),
}

# Arms whose training set is chosen offline and handed to them. `run_source.py`
# narrows the arm's pool to the recorded subset for these and leaves every other
# arm on the full pool.
SUBSET_METHODS = {'mmd_opt'}

# ...and those whose offline subset differs per val, so the narrowing is keyed by
# (arm, val) and the arm needs a model per val.
VAL_SUBSET_METHODS = {'mmd_opt_val'}


def depends_on_val(name):
    """Does this arm's *training* depend on which val the cell names?

    Two ways it can. A guided arm reads the val block during training. A
    val-subset arm never reads it, but was handed a training pool that was
    chosen against it — which makes the model just as val-specific. `--val_mode
    auto` branches on this rather than on `is_guided` alone, because an arm that
    trains on different data per val cannot share one set of checkpoints across
    them.
    """
    return is_guided(name) or name in VAL_SUBSET_METHODS


def is_guided(name):
    """Does this arm read a guiding set during training?

    Keyed off the module rather than off the name, because that is the property
    that decides it: everything built on train.py — `baseline`, `full` — takes no
    --greats_data and would fail to parse one.
    """
    return METHODS[name]['module'] != 'train'


def guiding_dataset(name, mod):
    """The dataset an arm's guiding path resolved, or None if it has no guide.

    Used by every self-test to prove the val block really reached the selector.
    The guided arms build their pool in three different places, and the mapping
    lives here, beside METHODS, so that adding a method touches one table rather
    than the three runners that would each otherwise carry an `elif` chain.
    """
    if not is_guided(name):
        return None
    if name == 'greats':
        return lambda ns: mod._GuidingPool(ns)._dataset
    if name == 'saga':
        return lambda ns: mod._build_val_pool(ns)[0]
    if name == 'saba_greats':
        # The pool lives in train_greats_saba, which train_greats_saba_new
        # imports it from, so the constructor is not on the arm module itself.
        return lambda ns: sys.modules['train_greats_saba']._build_val_pool(ns)[0]
    return None

# Flags every arm understands, built from the shared CLI. `--data` doubles as
# `--greats_data` for the guided arms; the patched provider ignores both, but
# they must parse and they are what lands in each run's config.json.
_SHARED = ('features target seq_len label_len pred_len batch_size num_workers '
           'train_epochs learning_rate patience gpu dataset_path '
           'd_model d_ff n_heads d_layers patch_len stride dropout').split()


_LOADED = {}


def _import_method(name):
    """Import an arm's training module from *this* directory.

    Plain `import train` would find `demos/train.py` — a different, unrelated
    script — because the CATS scripts put DEMOS_DIR ahead of MODEL_DIR on
    sys.path. `train_greats.py` sidesteps that by loading train.py from its file
    path, and so does this: the module is registered in sys.modules under a
    non-colliding name so `ablation_data`'s provider patch can find it.
    """
    if name in _LOADED:
        return _LOADED[name]
    import importlib.util as ilu
    stem = METHODS[name]['module']
    path = os.path.join(MODEL_DIR, f'{stem}.py')
    if not os.path.exists(path):
        raise SystemExit(f'{path} not found')
    modname = f'ablation_{stem}'
    spec = ilu.spec_from_file_location(modname, path)
    mod = ilu.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    for fn in ('train', 'build_args', 'build_model'):
        if not hasattr(mod, fn):
            raise SystemExit(f'{stem}.py has no {fn}()')
    _LOADED[name] = mod
    return mod


def _argv_for(name, args, ckpt_dir):
    """The command line this arm would have been launched with."""
    argv = ['--data'] + list(args.data)
    if is_guided(name):
        argv += ['--greats_data'] + list(args.data)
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


def _parse(mod, argv):
    saved = sys.argv
    sys.argv = ['run_ablation'] + argv
    try:
        return mod.build_args()
    finally:
        sys.argv = saved


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, dataset, device, pred_len, batch_size=64):
    """MSE and MAE over a whole block, in the scaled units every loss uses."""
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                         shuffle=False, drop_last=False)
    model.eval()
    se = ae = cnt = 0.0
    for bx, by, _, _ in loader:
        bx = bx.float().to(device)
        by = by.float().to(device)
        out = model(bx)[:, -pred_len:, :]
        tgt = by[:, -pred_len:, :]
        d = out - tgt
        se += float((d ** 2).sum())
        ae += float(d.abs().sum())
        cnt += d.numel()
    return {'mse': se / cnt, 'mae': ae / cnt}


def eval_checkpoints(ns, mod, ckpt_dir, epochs, eval_sets, device):
    """Score every saved epoch checkpoint on each requested block."""
    enc_in = next(iter(eval_sets.values())).enc_in
    model = mod.build_model(ns, enc_in).to(device)
    rows = []
    for ep in range(1, epochs + 1):
        path = os.path.join(ckpt_dir, f'best_e{ep}.pth')
        if not os.path.exists(path):
            continue
        model.load_state_dict(torch.load(path, map_location=device))
        row = {'epoch': ep}
        for tag, ds in eval_sets.items():
            for k, v in evaluate(model, ds, device, ns.pred_len,
                                 batch_size=ns.batch_size * 2).items():
                row[f'{tag}_{k}'] = v
        rows.append(row)
        print(f'    epoch {ep:>3}  ' + '  '.join(
            f'{k}={row[k]:.5f}' for k in row if k != 'epoch'), flush=True)
    return rows


def summarize(rows, metric='mse'):
    """selected / final / oracle — see the module docstring for what each means."""
    if not rows:
        return {}
    out = {'epochs': len(rows)}
    last = rows[-1]
    for m in ('mse', 'mae'):
        if f'test_{m}' in last:
            out[f'final_test_{m}'] = last[f'test_{m}']
            out[f'oracle_test_{m}'] = min(r[f'test_{m}'] for r in rows)
    if f'guide_{metric}' in last and f'test_{metric}' in last:
        best = min(rows, key=lambda r: r[f'guide_{metric}'])
        out['selected_epoch'] = best['epoch']
        out['selected_guide_' + metric] = best[f'guide_{metric}']
        for m in ('mse', 'mae'):
            if f'test_{m}' in best:
                out[f'selected_test_{m}'] = best[f'test_{m}']
    return out


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def selftest(args, splits, out_dir):
    """Prove each arm's guiding path really lands on block k.

    The whole ablation rests on one substitution, and a substitution that
    silently missed would still train nine models and still produce a plot — one
    showing nothing, with no error anywhere. So each arm's *own* guiding-set
    constructor is called under the patch and the object it hands back is
    checked to be, by identity, the block that was asked for.
    """
    ok = True
    for name in args.methods:
        mod = _import_method(name)
        ns = _parse(mod, _argv_for(name, args, os.path.join(out_dir, '_selftest')))
        for k in (0, splits.n_splits - 1):
            expect_guide = splits.blocks[k]
            n_train = sum(len(b) for i, b in enumerate(splits.blocks) if i != k)
            build_guide = guiding_dataset(name, mod)
            with patched_providers(splits, k):
                train_ds, _ = mod._data_provider(ns, 'train')
                got = None if build_guide is None else build_guide(ns)
            good_train = len(train_ds) == n_train
            good_guide = got is None or got is expect_guide
            ok &= good_train and good_guide
            print(f'  {name:<12} k={k}  train={len(train_ds):,} '
                  f'(expected {n_train:,}) {"OK" if good_train else "MISMATCH"}'
                  + ('' if got is None else
                     f'   guide -> P{splits.blocks.index(got) if got in splits.blocks else "?"} '
                     f'{"OK" if good_guide else "MISMATCH"}'), flush=True)
    if not ok:
        raise SystemExit('self-test failed: the data patch did not reach every arm')
    print('  self-test passed', flush=True)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_one(name, k, seed, args, splits, out_dir, device):
    mod = _import_method(name)

    ckpt_dir = os.path.join(out_dir, 'runs', name, f'split{k}_seed{seed}')
    os.makedirs(ckpt_dir, exist_ok=True)
    argv = _argv_for(name, args, ckpt_dir)
    ns = _parse(mod, argv)

    train_ds, guide_ds, test_ds = splits.for_split(k)
    print(f'\n=== {name}  split k={k}  seed={seed} ===', flush=True)
    print(f'  train {len(train_ds):,} windows (8 blocks)   '
          f'guide {len(guide_ds):,} (P{k})   test {len(test_ds):,}', flush=True)
    print(f'  argv: {" ".join(argv)}', flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    t0 = time.time()
    with patched_providers(splits, k):
        model = mod.train(ns)
    train_secs = time.time() - t0

    eval_sets = {}
    if 'guide' in args.eval_splits:
        eval_sets['guide'] = guide_ds
    if 'train' in args.eval_splits:
        eval_sets['train'] = train_ds
    if 'test' in args.eval_splits:
        eval_sets['test'] = test_ds

    print(f'  training done in {train_secs / 60:.1f} min — scoring checkpoints '
          f'on {list(eval_sets)}', flush=True)
    rows = eval_checkpoints(ns, mod, ckpt_dir, ns.train_epochs, eval_sets, device)

    return {
        'method': name, 'split': k, 'seed': seed,
        'ckpt_dir': ckpt_dir, 'argv': argv, 'train_secs': train_secs,
        'n_train_windows': len(train_ds), 'n_guide_windows': len(guide_ds),
        'n_test_windows': len(test_ds),
        'guide_span': list(guide_ds.span), 'test_span': list(test_ds.span),
        'epochs': rows,
        'summary': summarize(rows),
    }


def build_args():
    p = argparse.ArgumentParser(
        description='Leave-one-block-out guiding-set ablation')
    p.add_argument('--data', type=str, nargs='+', default=['ETTh1'])
    p.add_argument('--dataset_path', type=str, default=None)
    p.add_argument('--cache_dir', type=str,
                   default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--channel', type=str, default=None,
                   help='Channel index or column name. Omit to keep every channel.')
    p.add_argument('--features', type=str, default='M', choices=['M', 'S'])
    p.add_argument('--target', type=str, default='OT')
    p.add_argument('--seq_len', type=int, default=96)
    p.add_argument('--label_len', type=int, default=48)
    p.add_argument('--pred_len', type=int, default=96)
    p.add_argument('--n_splits', type=int, default=9)
    p.add_argument('--context', action='store_true',
                   help='Must match the flag ablation_gap.py was run with, or the '
                        'measured gaps describe different windows than the training.')
    p.add_argument('--methods', type=str, nargs='+', default=['greats'],
                   choices=list(METHODS))
    p.add_argument('--splits', type=int, nargs='+', default=None,
                   help='Which guiding blocks to run (default: all).')
    p.add_argument('--seeds', type=int, nargs='+', default=[0],
                   help='One run per seed per split; the spread is the error bar.')
    p.add_argument('--eval_splits', type=str, nargs='+',
                   default=['guide', 'test'], choices=['guide', 'test', 'train'])
    # Training / model — forwarded to every arm
    p.add_argument('--batch_size', type=int, default=32)
    p.add_argument('--num_workers', type=int, default=0)
    p.add_argument('--train_epochs', type=int, default=15)
    p.add_argument('--learning_rate', type=float, default=1e-4)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--select_ratio', type=float, default=0.5,
                   help='Random keep-fraction during warmup, so the guided and '
                        'baseline arms consume the same number of samples per step.')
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
                   help='Raw flags appended to one arm\'s command line, where METHOD '
                        'is a method name or "all". Repeatable, and later flags win '
                        'over the per-method defaults above. Per-arm rather than '
                        'global because the arms do not share a flag vocabulary — '
                        'a --fisher_* flag handed to the baseline is a parse error. '
                        'e.g. --extra all "--selection_ratio 0.3" '
                        '--extra saba_greats "--fisher_solve exact"')
    p.add_argument('--out_dir', type=str, default=None,
                   help='Default: ./ablation/<data>_ch<channel> — the same place '
                        'ablation_gap.py writes gap.json, so plot_ablation.py '
                        'finds both.')
    p.add_argument('--selftest', action='store_true',
                   help='Check that each arm\'s guiding path really lands on block k, '
                        'then exit. Run once whenever a training script changes.')
    p.add_argument('--dry_run', action='store_true',
                   help='Print the geometry and each arm\'s command line, train nothing.')
    return p.parse_args()


def main():
    args = build_args()
    if args.out_dir is None:
        ch = 'all' if args.channel is None else args.channel
        args.out_dir = os.path.join(MODEL_DIR, 'ablation', f'{args.data[0]}_ch{ch}')
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    series = load_scaled_series(
        args.data, dataset_path=args.dataset_path, channel=args.channel,
        features=args.features, target=args.target, cache_dir=args.cache_dir,
        n_splits=args.n_splits)
    splits = AblationSplits(series, args.seq_len, args.label_len, args.pred_len,
                            context=args.context)
    ks = args.splits if args.splits is not None else list(range(args.n_splits))

    print(f'{series["name"]}  ch={series["cols"]}  n={series["n"]:,}  device={device}',
          flush=True)
    for row in splits.summary():
        print(f'  P{row["block"]:<5} [{row["start"]:>7},{row["end"]:>7})'
              f'  {row["windows"]:>7,} windows', flush=True)
    print(f'  methods={args.methods}  splits={ks}  seeds={args.seeds}'
          f'  -> {len(args.methods) * len(ks) * len(args.seeds)} runs', flush=True)

    if args.selftest:
        selftest(args, splits, args.out_dir)
        return

    if args.dry_run:
        for name in args.methods:
            print(f'\n{name}:\n  ' + ' '.join(
                _argv_for(name, args, os.path.join(args.out_dir, 'runs', name, 'splitK_seedS'))))
        return

    res_path = os.path.join(args.out_dir, 'results.json')
    results = {
        'config': {k: v for k, v in vars(args).items()},
        'dataset': series['name'], 'channel': args.channel,
        'columns': series['cols'], 'n': series['n'],
        'blocks': [list(s) for s in series['blocks']],
        'test': list(series['test']),
        'runs': [],
    }
    # Merge into an existing file rather than overwriting: the runs are long and
    # this is how a second `--methods` or `--splits` invocation extends the study.
    if os.path.exists(res_path):
        with open(res_path) as f:
            prev = json.load(f)
        results['runs'] = [r for r in prev.get('runs', [])
                           if (r['method'], r['split'], r['seed']) not in
                           {(m, k, s) for m in args.methods for k in ks
                            for s in args.seeds}]
        print(f'  resuming {res_path}: kept {len(results["runs"])} earlier runs',
              flush=True)

    for name in args.methods:
        for k in ks:
            for seed in args.seeds:
                rec = run_one(name, k, seed, args, splits, args.out_dir, device)
                results['runs'].append(rec)
                # Written after every run: these are hours-long sweeps and a
                # crash on run 20 must not cost the first nineteen.
                with open(res_path, 'w') as f:
                    json.dump(results, f, indent=2)

    print(f'\nResults saved -> {res_path}', flush=True)
    print('Now plot:  python plot_ablation.py --dir ' + args.out_dir, flush=True)


if __name__ == '__main__':
    main()
