#!/usr/bin/env python3
"""Step 2 of the training-source ablation: train once per (source, val) pair.

Training sources and validation sets are both *sets*, and the sweep is their
cross product, on one fixed test block. Every part of a study is named the same
way — a (dataset, channel, block-range) triple over the block geometry the
guiding-set ablation uses (`source_data.py`):

    val   = [["ETTh1","OT","7:8"],        one selector shape for all three:
             ["ETTh1","OT","8:9"]]        [dataset, channel, "start:end"], where
    test  = ["ETTh1", "OT", "9:10"]       the range is in blocks, start inclusive
    train = [["ETTh2", 3], ...]           and end exclusive

One run per training source, per val, per method, per seed. The two studies
worth running are the degenerate shapes of that sweep:

    one train, many vals   which validation block is the best proxy for test?
                           Train on a fixed corpus and vary only what picks the
                           epoch (and, for the guided methods, what selects the
                           windows). This is the guiding-set ablation with the
                           training corpus unpinned from the val series — which
                           `run_ablation.py` cannot do, since it always trains on
                           the remaining blocks of the val series itself.
    many trains, one val   which corpus transfers best? The original study.

Because the val set is fixed up front, the scaler and the training pools are
built against the *union* of every val block, so a corpus and its units do not
move as the sweep steps from one val to the next. That is what makes test losses
comparable across vals; see `source_data.py`.

Exactly two things vary across the sweep, and each cell names both: the training
corpus and the val block. Everything else is held constant — same model, same
optimiser, same number of training windows, same test block for the number
reported, same per-series scaler. Pair that with a measured distribution distance
per source and per val (`source_gap.py`) and both readings are direct: down the
source axis, does a training corpus closer to the target produce a better model
on the target? Across the val axis, does a val block closer to test pick a better
epoch?

This is the mirror image of `run_ablation.py`, which fixes the corpus and varies
the guiding block. The two share the training scripts, the evaluation, the block
geometry and the provider-patch mechanism.

How many models the val axis actually costs (`--val_mode`)
----------------------------------------------------------
Not every arm depends on its val block. `baseline` and `full` are `train.py`,
which never builds a val loader, never computes a val loss, and does not early
stop — it runs every epoch and saves each one. Their val is read only afterwards,
when the checkpoints are scored and one epoch is picked. Training them once per
val produces N bit-identical models.

The guided arms are the opposite: `greats`, `saga` and `saba_greats` score every
training window against the val block *during* training, so a different val is a
different model, and there is nothing to share.

    auto      (default) decide per method, on that fact: unguided arms train
              once per (source, seed) and every val scores those same
              checkpoints; guided arms train once per (source, val, seed). Same
              recorded rows either way — a `selected` per val, since each val
              still picks its own epoch — at the cheapest correct cost.
    retrain   force one training run per (source, val) for every arm. Only
              differs from `auto` on the unguided arms, where it buys nothing
              but a duplicate.
    score     force the shared-checkpoint path for every arm, guided ones
              included. Refused for the guided arms, because one model cannot
              stand in for vals that selected different training windows.

`is_guided()` — the module is `train.py` or it is not — is what `auto` branches
on, so a new arm inherits the right behaviour from its METHODS entry.

Methods — each one is a training strategy run on every source
-------------------------------------------------------------
    baseline      train.py — plain training on the source. The control: it
                  answers "how good is this source, used wholesale?".
    greats        train_greats.py — one-pass ghost-gradient GREATS scoring,
                  guided by the val block. On a foreign source this is the
                  interesting one: it selects, from foreign data, the windows
                  that help the target.
    saba_greats   train_greats_saba_new.py --saba — GREATS with the projected
                  Fisher preconditioner.
    saga          train_greats_saga.py — the same top-k as greats, but the
                  guiding direction is a SAGA control-variate estimate of the
                  whole val pool's gradient rather than one 32-sample minibatch
                  mean. The arm that should follow the val block most closely,
                  and so the one a many-val sweep separates most.
    full          train.py with the whole batch kept — no selection at all, the
                  anchor `baseline`'s random half is read against.
    mmd_opt_val   the reachable version of `mmd_opt`: the subset was chosen
                  against the run's *val* block, which is all a real selector
                  can see, and the model is still scored on test. Needs the
                  `subset_val` stage. Its pool differs per val, so unlike every
                  other train.py arm it trains one model per (source, val).
    mmd_opt       train.py on the subset `source_subset.py` chose offline by
                  minimising MMD^2 to test, with no further downsampling
                  (--select_ratio 1.0 — the selection already happened). The
                  oracle: it is the only arm that saw test when choosing its
                  windows, so `baseline` minus `mmd_opt` is the value of
                  selecting *well* rather than at random, with the method and
                  the val block taken out of the question. Needs the `subset`
                  stage to have run into the same --out_dir.

The gap between `baseline` and `greats` on a distant source is the quantity worth
looking at: it is how much of a bad corpus selection can rescue.

What gets recorded
------------------
Per (method, source, val, seed, epoch): MSE and MAE on that run's val and on
test. Three summary numbers are then derived per run:

    selected  test metric at the epoch with the lowest *val* loss. The honest
              number — the model you would actually ship.
    final     test metric at the last epoch. No model selection at all.
    oracle    best test metric over all epochs. Not achievable, but it separates
              "training on this source was worse" from "val stopped it at the
              wrong epoch" — which is exactly the axis a many-val study sweeps,
              so `selected` minus `oracle`, read across the vals, is the price of
              each candidate validation block.

Usage
-----
    python run_source.py --val ETTh1:OT:7 --test ETTh1:OT:9 \
        --dataset_path ../local_data --train ETTh1:OT ETTh2:3 electricity:5 \
        --methods baseline --train_epochs 15 --gpu 0

    # one corpus, every block of ETTh1:OT as a validation set in turn
    python run_source.py --train ETTh2:OT --test ETTh1:OT:9:10 \
        --val ETTh1:OT:0 ETTh1:OT:1 ETTh1:OT:2 ETTh1:OT:3 ETTh1:OT:4 \
              ETTh1:OT:5 ETTh1:OT:6 ETTh1:OT:7 ETTh1:OT:8 \
        --dataset_path ../local_data --methods baseline --train_epochs 15

    python run_source.py --train_config study.json --dataset_path ../local_data \
        --methods baseline greats --seeds 0 1 2
"""

import os
import sys
import glob
import json
import time
import shlex
import argparse
import contextlib

import numpy as np
import torch

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from source_data import (patched_providers, restricted_arm, slug, val_slug,
                         add_study_args, build_bundle, default_out_dir)
# The arms, the importer and the checkpoint scorer are identical in both
# ablations; importing them keeps a new training variant wired into both by the
# same edit rather than two.
from run_ablation import (METHODS, SUBSET_METHODS, VAL_SUBSET_METHODS, _SHARED,
                          _import_method, _parse, eval_checkpoints, is_guided,
                          depends_on_val, guiding_dataset)


# ---------------------------------------------------------------------------
# Command lines
# ---------------------------------------------------------------------------

def _argv_for(name, arm, args, bundle, ckpt_dir, val=None):
    """The command line this (arm, val) run would have been launched with.

    `--data` and `--greats_data` are ignored by the patched provider — the pools
    are already fixed by `bundle` — but they must parse, and they are what lands
    in the run's config.json, so they are set to the truth: --data names the
    source, --greats_data names the series this run's val block is cut from.
    """
    datasets = []
    for s in bundle.arms[arm]:
        if s.data not in datasets:
            datasets.append(s.data)
    argv = ['--data'] + datasets
    if is_guided(name):
        argv += ['--greats_data', bundle.vals[val or bundle.val_names[0]].data]
    for key in _SHARED:
        v = getattr(args, key, None)
        if v is None:
            continue
        argv += [f'--{key}', str(v)]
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
    """selected / final / oracle — see the module docstring for what each means."""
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
# Did the selection move the corpus?
# ---------------------------------------------------------------------------
#
# The question the gap files cannot answer on their own. `source_gap.py` measures
# the distance from a training *pool* to val and test — the corpus before any
# selector touched it. A guided method then keeps half of every batch, which is a
# resampling of that pool, and the claim the whole approach rests on is that the
# resampling lands closer to the target than the pool did.
#
# Recording it costs one context manager (`select_data.recording`, which rebinds
# the single `training_step` call every arm funnels its post-selection batch
# through) and one distance measurement per epoch. It is off by default because
# it holds up to `--record_cap` windows per epoch in memory and adds a few
# seconds per run; `--record_selection` turns it on.


def resolve_selected_ids(rec, bundle, arm):
    """{epoch: [pool positions]} for the windows a run actually trained on.

    The training loops never see dataset indices — the loader hands them tensors
    — so the recorder stores window *contents*. They are recoverable exactly
    anyway: a selected window is a bit-identical copy of a pool window, so
    hashing the pool once and looking each one up recovers its position. Both
    sides are cast to float32 first, which is the dtype the recorder keeps and
    is lossless from the pool's float64 view of the same underlying values.

    Degenerate corpora break the correspondence and are reported rather than
    guessed at: `SWaT:50` is a binary label column, so thousands of its windows
    are genuinely identical and a content match cannot say which one was taken.
    Those are counted as ambiguous — the returned ids stay a valid multiset of
    *some* windows with the right contents, which is all an MMD needs, but the
    overlap statistics below are only meaningful where `ambiguous` is small.
    """
    from source_subset import arm_windows
    P = arm_windows(bundle, arm, on='xy')
    if P is None:
        return {}, {'matched': 0, 'missed': 0, 'ambiguous': 0}
    P32 = np.ascontiguousarray(P, dtype=np.float32)
    table = {}
    for i in range(len(P32)):
        table.setdefault(P32[i].tobytes(), []).append(i)
    dup = sum(len(v) for v in table.values() if len(v) > 1)

    ids, stat = {}, {'matched': 0, 'missed': 0, 'ambiguous': 0,
                     'pool_duplicate_windows': int(dup)}
    for ep in rec.epochs:
        C = rec.corpus(ep)
        if C is None:
            continue
        C32 = np.ascontiguousarray(C, dtype=np.float32)
        # Hand out each duplicate position once before repeating, so a corpus
        # with genuine duplicates still yields a plausible index multiset.
        cursor = {}
        got = []
        for j in range(len(C32)):
            key = C32[j].tobytes()
            hit = table.get(key)
            if hit is None:
                stat['missed'] += 1
                continue
            if len(hit) > 1:
                stat['ambiguous'] += 1
            k = cursor.get(key, 0)
            got.append(int(hit[k % len(hit)]))
            cursor[key] = k + 1
            stat['matched'] += 1
        ids[ep] = got
    return ids, stat


def _overlap(sel_ids, ref_ids):
    """|selected ∩ reference| / |reference| — how much of the offline optimum a
    gradient selector actually reproduced. Normalised by the reference so it is
    a recall of the optimum, not a function of how much the selector kept."""
    if not ref_ids:
        return None
    ref = set(int(i) for i in ref_ids)
    return round(len(ref & {int(i) for i in sel_ids}) / len(ref), 4)


def _offline_refs(args, arm, val):
    """(test-optimal ids, val-optimal ids) for this cell, when the stages ran."""
    out = [None, None]
    for i, (fname, key) in enumerate((('subset.json', None),
                                      ('subset_val.json', val))):
        path = os.path.join(args.out_dir, fname)
        if not os.path.exists(path):
            continue
        try:
            with open(path) as f:
                doc = json.load(f)
        except ValueError:
            continue
        cell = ((doc.get('subsets_by_val') or {}).get(key) or {}) if key \
            else (doc.get('subsets') or {})
        out[i] = (cell.get(arm) or {}).get('selected')
    return out


def measure_selection(rec, bundle, arm, val, args):
    """Per-epoch distance from the corpus actually trained on to val and to test.

    Returned beside the pool's own distances, so the three are read together:

        pool -> test       what source_gap.py already reports, the starting point
        selected -> test   where the selector actually put the corpus
        selected -> val    whether it moved toward the block it was guided by

    `selected -> test` below `pool -> test` is selection closing the gap. Doing it
    while `selected -> val` also falls is selection following its guide; doing
    the second without the first is a val that led it away from the target, which
    is the failure mode a many-val sweep exists to find.
    """
    from measure_split_distance import REPS
    from source_gap import bootstrap, shared_gamma

    class _A:                       # the few knobs `bootstrap` reads
        n_samples, repeats, n_proj = args.record_samples, args.record_repeats, 256
        no_c2st, seed = True, args.budget_seed

    W_val = bundle.val_ds_by_name[val].window_array(on='xy', pool=args.record_pool)
    W_test = bundle.test_ds.window_array(on='xy', pool=args.record_pool)
    W_pool = bundle.windows(arm, on='xy', pool=args.record_pool)
    fn = REPS[args.record_repr]
    R_val, R_test, R_pool = fn(W_val), fn(W_test), fn(W_pool)

    per_epoch, corpora = {}, {}
    for ep in rec.epochs:
        C = rec.corpus(ep)
        if C is None or len(C) < 8:
            continue
        corpora[ep] = fn(C)
    # One bandwidth over everything that gets compared, for the same reason
    # source_gap.py fixes it once: these numbers are ranked against each other.
    #
    # Taken from gap.json when it is there, rather than fitted to this run's own
    # corpora. Fitting per run puts every run on its own scale, which is fine
    # for reading one run against its own pool and useless for the comparison
    # that matters here — what the *selector* reached versus what the MMD
    # optimum in subset.json reached. Those two are only the same quantity if
    # they share a kernel.
    gamma, gamma_from = None, 'per-run'
    gap_path = os.path.join(args.out_dir, 'gap.json')
    if os.path.exists(gap_path):
        try:
            with open(gap_path) as f:
                got = (json.load(f).get('distances', {})
                       .get(args.record_repr) or {}).get('gamma')
            if got and np.isfinite(got):
                gamma, gamma_from = float(got), 'gap.json'
        except (ValueError, KeyError, TypeError):
            pass
    if gamma is None:
        gamma = shared_gamma(list(corpora.values()) + [R_val, R_test, R_pool],
                             _A.seed)
    for ep, R in corpora.items():
        per_epoch[ep] = {
            'to_test': bootstrap(R, R_test, _A, gamma, tag=f'se{ep}t')[args.record_metric],
            'to_val': bootstrap(R, R_val, _A, gamma, tag=f'se{ep}v')[args.record_metric],
            'n': int(rec.counts.get(ep, 0)),
        }
    # What the gradient selector actually kept, as pool positions, and how much
    # of each offline optimum it reproduced. This is the proxy hypothesis stated
    # as a number: if distribution matching is what gradient selection is doing,
    # these overlaps should be well above the fraction a random keep would give.
    ids, match = resolve_selected_ids(rec, bundle, arm)
    ref_test, ref_val = _offline_refs(args, arm, val)
    for ep, got in ids.items():
        if ep in per_epoch:
            per_epoch[ep]['n_matched'] = len(got)
            per_epoch[ep]['overlap_opt_test'] = _overlap(got, ref_test)
            per_epoch[ep]['overlap_opt_val'] = _overlap(got, ref_val)
    if args.record_ids:
        os.makedirs(os.path.join(args.out_dir, 'selected_ids'), exist_ok=True)
        np.savez_compressed(
            os.path.join(args.out_dir, 'selected_ids',
                         f'{slug(arm)}__{val_slug(bundle, val)}.npz'),
            **{str(ep): np.asarray(v, dtype=np.int32) for ep, v in ids.items()})

    return {
        'repr': args.record_repr, 'metric': args.record_metric,
        'gamma': float(gamma), 'gamma_from': gamma_from,
        'id_match': match,
        'n_pool': int(len(bundle.arm_train[arm])),
        'n_opt_test': len(ref_test) if ref_test else None,
        'n_opt_val': len(ref_val) if ref_val else None,
        'pool_to_test': bootstrap(R_pool, R_test, _A, gamma, tag='spt')[args.record_metric],
        'pool_to_val': bootstrap(R_pool, R_val, _A, gamma, tag='spv')[args.record_metric],
        'epochs': per_epoch,
    }


def _make_recorder(ns, bundle, arm, args):
    """A SelectionRecorder sized for this run, or None when recording is off."""
    if not args.record_selection:
        return None
    from select_data import SelectionRecorder
    n_train = len(bundle.arm_train[arm])
    steps = max(1, n_train // ns.batch_size)     # drop_last=True in the provider
    return SelectionRecorder(steps, ns.train_epochs, ns.pred_len,
                             cap=args.record_cap, seed=args.budget_seed)


@contextlib.contextmanager
def _maybe_recording(mod, rec):
    if rec is None:
        yield None
    else:
        from select_data import recording
        with recording(mod, rec) as r:
            yield r


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def selftest(args, bundle, out_dir):
    """Prove each (source, val) pair's data really reaches every method.

    The whole ablation rests on one substitution, and a substitution that
    silently missed would still train every cell and still produce a plot — one
    showing nothing, with no error anywhere. So for the corners of the arms x
    vals grid, each method's own train provider and guiding-pool constructor are
    called under the patch and what comes back is checked *by identity* against
    what was asked for. Identity, not equality, is the point: with several vals
    in play the failure to catch is a run guided by the previous val's block,
    which an equality check on lengths would wave straight through.
    """
    ok = True
    corners = [(a, v) for a in {bundle.arm_names[0], bundle.arm_names[-1]}
               for v in {bundle.val_names[0], bundle.val_names[-1]}]
    for name in args.methods:
        mod = _import_method(name)
        for arm, val in corners:
            ns = _parse(mod, _argv_for(name, arm, args, bundle,
                                       os.path.join(out_dir, '_selftest'), val))
            want_train, want_val, _ = bundle.for_run(arm, val)
            build_guide = guiding_dataset(name, mod)
            with patched_providers(bundle, arm, val):
                train_ds, _ = mod._data_provider(ns, 'train')
                got_val, _ = mod._data_provider(ns, 'val')
                got = None if build_guide is None else build_guide(ns)
            good_train = train_ds is want_train and len(train_ds) == bundle.budget
            good_val = got_val is want_val and (got is None or got is want_val)
            ok &= good_train and good_val
            print(f'  {name:<12} {arm:<22} val={val:<18} '
                  f'train={len(train_ds):,} (budget {bundle.budget:,}) '
                  f'{"OK" if good_train else "MISMATCH"}'
                  f'   val/guide -> {"asked-for block" if good_val else "SOMETHING ELSE"} '
                  f'{"OK" if good_val else "MISMATCH"}', flush=True)
    if not ok:
        raise SystemExit('self-test failed: the data patch did not reach every run')
    print('  self-test passed', flush=True)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _describe(name, arm, val, seed, bundle, train_ds, test_ds, extra=''):
    info, m = bundle.arm_info[arm], bundle.meta()
    print(f'\n=== {name}  arm={arm}  val={val}  seed={seed} {extra}===', flush=True)
    print('  train ' + ' + '.join(
        f'{s["data"]}:{s["column"]} {s["label"]}({s["n_used"]:,}w over '
        f'{len(s["blocks"])} blocks)' for s in info['sources'])
          + f' = {len(train_ds):,} windows   '
            f'val {m["vals"][val]["data"]}:{m["vals"][val]["column"]} '
            f'{m["vals"][val]["label"]} {m["vals"][val]["n_windows"]:,}w   '
            f'test {m["test"]["label"]} {len(test_ds):,}w', flush=True)


def _record(name, arm, val, seed, args, bundle, ckpt_dir, argv, rows,
            train_ds, val_ds, test_ds, train_secs, guide_val, mode):
    """One row of results.json: a single cell of the method x arm x val x seed sweep.

    `val_mode` is the mode this run actually took, not what was asked for: under
    `auto` the two differ per method, and the row has to say which path produced
    it or two rows that shared a model are indistinguishable from two that did
    not.
    """
    m = bundle.meta()
    return {
        'method': name, 'arm': arm, 'arm_index': bundle.arm_names.index(arm),
        'val': val, 'val_index': bundle.val_names.index(val),
        'val_mode': mode, 'requested_val_mode': args.val_mode,
        'guide_val': guide_val,
        'seed': seed, 'ckpt_dir': ckpt_dir, 'argv': argv,
        'train_secs': train_secs, 'sources': bundle.arm_info[arm]['sources'],
        'n_train_windows': len(train_ds), 'n_val_windows': len(val_ds),
        'n_test_windows': len(test_ds),
        'val_info': m['vals'][val],
        'val_blocks': m['vals'][val]['blocks'], 'test_blocks': m['test']['blocks'],
        'val_span': list(val_ds.span), 'test_span': list(test_ds.span),
        'epochs': rows,
        'summary': summarize(rows),
    }


def _eval_sets(args, train_ds, test_ds, vals):
    """{tag: dataset} for the checkpoint scorer.

    `vals` is a {name: dataset} mapping, and each one is tagged `val@<name>` so a
    single pass over the checkpoints scores all of them; a lone val keeps the
    plain `val` tag, which is what a single-val results.json has always used.
    """
    out = {}
    if 'val' in args.eval_splits:
        if len(vals) == 1:
            out['val'] = next(iter(vals.values()))
        else:
            out.update({f'val@{k}': v for k, v in vals.items()})
    if 'train' in args.eval_splits:
        out['train'] = train_ds
    if 'test' in args.eval_splits:
        out['test'] = test_ds
    return out


def _rows_for_val(rows, val, many):
    """The per-epoch rows one val sees: its own `val@<name>_*` keys renamed to
    `val_*`, everything else (test, train) kept as it is."""
    if not many:
        return rows
    pre, out = f'val@{val}_', []
    for row in rows:
        r = {k: v for k, v in row.items() if not k.startswith('val@')}
        r.update({f'val_{k[len(pre):]}': v for k, v in row.items()
                  if k.startswith(pre)})
        out.append(r)
    return out


def load_val_subsets(args, arms, vals):
    """{val: {arm: positions}} from subset_val.json.

    The val-targeted twin of `load_subsets`. Same refusal to fall back: an arm
    that quietly trained on the full pool while its row claimed to be a
    val-selected subset would be indistinguishable from `full`.
    """
    path = args.val_subset_file or os.path.join(args.out_dir, 'subset_val.json')
    if not os.path.exists(path):
        raise SystemExit(
            f'{sorted(VAL_SUBSET_METHODS & set(args.methods))} needs subsets '
            f'chosen per val, and {path} does not exist. Run:\n'
            '  CONFIG=<your study> ./SOURCE.sh subset_val')
    with open(path) as f:
        doc = json.load(f)
    got = doc.get('subsets_by_val') or {}
    missing = [(v, a) for v in vals for a in arms
               if not (got.get(v, {}).get(a) or {}).get('selected')]
    if missing:
        raise SystemExit(
            f'{path} has no subset for {missing[:6]}'
            + (f' (+{len(missing) - 6} more)' if len(missing) > 6 else '')
            + '. Re-run the `subset_val` stage against this study.')
    return {v: {a: got[v][a]['selected'] for a in arms} for v in vals}, path


def load_subsets(args, arms):
    """{arm: positions} from subset.json, for the arms that need one.

    Only read when a subset arm is actually being run, so a study that never
    asks for one does not need the `subset` stage at all. Missing or incomplete
    is a hard error rather than a silent fallback to the full pool: an arm that
    quietly trained on 4,536 windows while its row claimed to be the oracle
    would be indistinguishable from `full` in results.json.
    """
    path = args.subset_file or os.path.join(args.out_dir, 'subset.json')
    if not os.path.exists(path):
        raise SystemExit(
            f'{sorted(SUBSET_METHODS & set(args.methods))} needs a selected '
            f'subset, and {path} does not exist. Run the `subset` stage first:\n'
            '  CONFIG=<your study> ./SOURCE.sh subset')
    with open(path) as f:
        doc = json.load(f)
    got = doc.get('subsets') or {}
    missing = [a for a in arms if a not in got or not got[a].get('selected')]
    if missing:
        raise SystemExit(
            f'{path} has no subset for {missing}. Re-run the `subset` stage '
            'against this study (it writes one per arm), or restrict --arms to '
            f'{sorted(got)}.')
    return {a: got[a]['selected'] for a in arms}, path


def subset_ctx(name, arm, val, subsets):
    """Narrow the arm's pool for a subset arm; a no-op for every other arm.

    `val` selects which subset for the val-targeted arms and is ignored by the
    test-targeted ones, whose subset is a property of the corpus alone.
    """
    if name in SUBSET_METHODS:
        return restricted_arm(subsets['bundle'], arm, subsets['by_arm'][arm])
    if name in VAL_SUBSET_METHODS:
        return restricted_arm(subsets['bundle'], arm, subsets['by_val'][val][arm])
    return contextlib.nullcontext()


def ckpt_dir_for(name, arm, val, seed, bundle, out_dir, mode):
    """Where a cell's checkpoints live — one definition, used to write and to find.

    The two run paths name their directories differently because they mean
    different things: a `retrain` cell owns its model, so the val is in the name;
    a `score` cell shares one model across every val, so it must not be. This is
    also what `--score_only` globs, and a second definition of the same string
    would make that silently miss the runs it is meant to reuse.
    """
    tag = (f'{slug(arm)}__{val_slug(bundle, val)}_seed{seed}' if mode == 'retrain'
           else f'{slug(arm)}_seed{seed}')
    return os.path.join(out_dir, 'runs', name, tag)


def has_ckpts(ckpt_dir):
    """Does this directory hold at least one epoch checkpoint to score?"""
    return bool(glob.glob(os.path.join(ckpt_dir, 'best_e*.pth')))


def run_one(name, arm, val, seed, args, bundle, out_dir, device):
    """--val_mode retrain: one training run for this (method, arm, val, seed)."""
    mod = _import_method(name)

    ckpt_dir = ckpt_dir_for(name, arm, val, seed, bundle, out_dir, 'retrain')
    os.makedirs(ckpt_dir, exist_ok=True)
    argv = _argv_for(name, arm, args, bundle, ckpt_dir, val)
    ns = _parse(mod, argv)

    train_ds, val_ds, test_ds = bundle.for_run(arm, val)
    _describe(name, arm, val, seed, bundle, train_ds, test_ds)
    print(f'  argv: {" ".join(argv)}', flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    # --score_only recovers the row from checkpoints that already exist. A cell
    # with none is *skipped*, never quietly trained: the flag's promise is that
    # it does not train, and main() relies on that to leave such a cell's
    # existing row in results.json untouched.
    rec = None if args.score_only else _make_recorder(ns, bundle, arm, args)
    train_secs = None
    if args.score_only:
        if not has_ckpts(ckpt_dir):
            print(f'  --score_only: no best_e*.pth in {ckpt_dir} — skipped',
                  flush=True)
            return []
        print(f'  --score_only: re-scoring the checkpoints in {ckpt_dir}',
              flush=True)
    else:
        t0 = time.time()
        with patched_providers(bundle, arm, val), _maybe_recording(mod, rec):
            mod.train(ns)
        train_secs = time.time() - t0

    eval_sets = _eval_sets(args, train_ds, test_ds, {val: val_ds})
    print(('  scoring checkpoints on ' if train_secs is None else
           f'  training done in {train_secs / 60:.1f} min — scoring checkpoints on ')
          + f'{list(eval_sets)}', flush=True)
    rows = eval_checkpoints(ns, mod, ckpt_dir, ns.train_epochs, eval_sets, device)

    out = _record(name, arm, val, seed, args, bundle, ckpt_dir, argv, rows,
                  train_ds, val_ds, test_ds, train_secs,
                  val if is_guided(name) else None, 'retrain')
    if rec is not None:
        print('  measuring the selected corpus ...', flush=True)
        out['selection'] = measure_selection(rec, bundle, arm, val, args)
        d = out['selection']
        last = d['epochs'][max(d['epochs'])] if d['epochs'] else None
        if last:
            print(f'    pool->test {d["pool_to_test"]["mean"]:.5f}   '
                  f'selected->test {last["to_test"]["mean"]:.5f}   '
                  f'({"closed" if last["to_test"]["mean"] < d["pool_to_test"]["mean"] else "widened"}'
                  ' the gap)', flush=True)
    return [out]


def run_scored(name, arm, vals, seed, args, bundle, out_dir, device, mode='score'):
    """One training run, then every val scores the same checkpoints.

    Returns one record per val — identical `final`/`oracle` numbers, and a
    `selected` that differs because each val picks its own epoch. For an unguided
    arm that is the whole of what the val axis can mean, and this is the only
    path that should ever run it: the alternative is N identical models.

    An unguided arm has no guide at all, and `guide_val` is recorded as None to
    say so; a guided arm forced down this path (`--val_mode score`) is trained
    against `--guide_val` and that name is recorded.
    """
    mod = _import_method(name)
    guided = is_guided(name)
    guide = (args.guide_val or bundle.val_names[0]) if guided else None
    # An unguided arm reads no val during training, so the val handed to the
    # provider is arbitrary; the primary keeps the command line deterministic.
    patch_val = guide or bundle.val_names[0]

    ckpt_dir = ckpt_dir_for(name, arm, None, seed, bundle, out_dir, 'score')
    os.makedirs(ckpt_dir, exist_ok=True)
    argv = _argv_for(name, arm, args, bundle, ckpt_dir, patch_val)
    ns = _parse(mod, argv)

    train_ds, _, test_ds = bundle.for_run(arm, patch_val)
    _describe(name, arm, patch_val, seed, bundle, train_ds, test_ds,
              extra=(f'(guide; scoring {len(vals)} vals) ' if guided else
                     f'(val-independent; one model scored by {len(vals)} vals) '))
    print(f'  argv: {" ".join(argv)}', flush=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    # See run_one: --score_only never trains, and skips a cell it cannot score.
    rec = None if args.score_only else _make_recorder(ns, bundle, arm, args)
    train_secs = None
    if args.score_only:
        if not has_ckpts(ckpt_dir):
            print(f'  --score_only: no best_e*.pth in {ckpt_dir} — skipped',
                  flush=True)
            return []
        print(f'  --score_only: re-scoring the checkpoints in {ckpt_dir}',
              flush=True)
    else:
        t0 = time.time()
        with patched_providers(bundle, arm, patch_val), _maybe_recording(mod, rec):
            mod.train(ns)
        train_secs = time.time() - t0

    val_dss = {v: bundle.for_run(arm, v)[1] for v in vals}
    eval_sets = _eval_sets(args, train_ds, test_ds, val_dss)
    print(('  scoring checkpoints on ' if train_secs is None else
           f'  training done in {train_secs / 60:.1f} min — scoring checkpoints on ')
          + f'{list(eval_sets)}', flush=True)
    rows = eval_checkpoints(ns, mod, ckpt_dir, ns.train_epochs, eval_sets, device)

    many = len(val_dss) > 1
    out = [_record(name, arm, v, seed, args, bundle, ckpt_dir, argv,
                   _rows_for_val(rows, v, many), train_ds, val_dss[v], test_ds,
                   train_secs, guide, mode)
           for v in vals]
    if rec is not None:
        # One model, so one selected corpus — but its distance *to val* is a
        # different number for each val, so it is measured per row.
        print('  measuring the selected corpus ...', flush=True)
        for r, v in zip(out, vals):
            r['selection'] = measure_selection(rec, bundle, arm, v, args)
    return out


# ---------------------------------------------------------------------------
# Study identity
# ---------------------------------------------------------------------------

def study_fingerprint(bundle, args):
    """What has to match for two invocations to be the same experiment.

    The output directory is named after the target alone (`source_data
    .target_slug`), so that re-running one setting extends its own results rather
    than scattering them. The cost of a readable name is that it does not encode
    everything, so the merge is guarded here instead — on the things that would
    make the merged rows describe different experiments:

      target    the test block and the val set, by name and by what each name
                selects. Rows are keyed by val name, so a rename orphans them
                just as surely as a different block would.
      geometry  window shape and the block cut. A row trained on 96-step windows
                is not comparable with one trained on 192.
      budget    the resolved windows-per-source. This one moves on its own —
                `--budget min` is the smallest source in the study, so adding a
                smaller training source silently shrinks every future run's
                corpus, and the old rows are then measuring a different amount of
                data rather than a different source.

    Deliberately not included: methods, seeds, arms, --vals, gpu, out_dir. Those
    are what one extends a study *with*, and every one of them is already keyed
    per row.
    """
    m = bundle.meta()
    keys = ('data', 'channel', 'start', 'end')
    return {
        'test': {k: m['test'][k] for k in keys},
        'vals': {name: {k: m['vals'][name][k] for k in keys}
                 for name in bundle.val_names},
        'geometry': {k: getattr(args, k) for k in
                     ('n_blocks', 'seq_len', 'label_len', 'pred_len',
                      'overlap', 'scale', 'context', 'budget_mode',
                      'budget_seed')},
        'budget': bundle.budget,
    }


def _describe_difference(old, new):
    """Human-readable lines for each part of the fingerprint that moved."""
    out = []
    if old.get('test') != new['test']:
        out.append(f'  test block : was {old.get("test")}   now {new["test"]}')
    ov, nv = old.get('vals') or {}, new['vals']
    gone, added = sorted(set(ov) - set(nv)), sorted(set(nv) - set(ov))
    if gone:
        out.append(f'  vals dropped: {gone}  (their recorded runs would be '
                   'orphaned in this file)')
    if added:
        out.append(f'  vals added  : {added}')
    moved = [k for k in set(ov) & set(nv) if ov[k] != nv[k]]
    if moved:
        out.append('  vals moved  : ' + ', '.join(
            f'{k}: {ov[k]} -> {nv[k]}' for k in sorted(moved)))
    og, ng = old.get('geometry') or {}, new['geometry']
    for k in sorted(set(og) | set(ng)):
        if og.get(k) != ng.get(k):
            out.append(f'  {k:<12}: was {og.get(k)}   now {ng.get(k)}')
    if old.get('budget') != new['budget']:
        out.append(f'  budget     : was {old.get("budget")}   now {new["budget"]}'
                   '   (windows per source — the earlier runs trained on a '
                   'different amount of data)')
    return out


def build_args():
    p = argparse.ArgumentParser(
        description='Training-source ablation: one fixed test block, a set of '
                    'training sources x a set of val blocks, one run per cell')
    add_study_args(p)
    p.add_argument('--methods', type=str, nargs='+', default=['baseline'],
                   choices=list(METHODS))
    p.add_argument('--arms', type=str, nargs='+', default=None,
                   help='Which training sources to run, by arm name — the name '
                        'of a plain source is "dataset:channel". Default: all of '
                        'them. Lets one invocation extend a study.')
    p.add_argument('--vals', type=str, nargs='+', default=None,
                   help='Which of the study\'s vals to run, by name. Default: all '
                        'of them. The same escape hatch --arms is, on the other '
                        'axis of the sweep — it splits a long study across GPUs '
                        'without splitting the study definition.')
    p.add_argument('--val_mode', type=str, default='auto',
                   choices=['auto', 'retrain', 'score'],
                   help='auto (default): per method. The unguided arms (baseline, '
                        'full — train.py, which never reads a val block while '
                        'training) train once per source and let every val score '
                        'those checkpoints; the guided arms (greats, saga, '
                        'saba_greats), which select training windows against the '
                        'val block, train once per (source, val). retrain: force '
                        'the per-val training run everywhere, which on an '
                        'unguided arm buys N identical models. score: force the '
                        'shared-checkpoint path everywhere; refused for guided '
                        'arms.')
    p.add_argument('--guide_val', type=str, default=None,
                   help='Which val trains the model in --val_mode score. Default: '
                        'the first one the study names.')
    p.add_argument('--seeds', type=int, nargs='+', default=[0],
                   help='One run per seed per cell; the spread is the error bar.')
    p.add_argument('--eval_splits', type=str, nargs='+',
                   default=['val', 'test'], choices=['val', 'test', 'train'])
    p.add_argument('--subset_file', type=str, default=None,
                   help='Where the offline-selected training subsets live, for '
                        f'the arms that train on one ({sorted(SUBSET_METHODS)}). '
                        'Default: subset.json in --out_dir, which is what the '
                        '`subset` stage writes.')
    p.add_argument('--val_subset_file', type=str, default=None,
                   help='Where the per-val selected subsets live, for '
                        f'{sorted(VAL_SUBSET_METHODS)}. Default: '
                        'subset_val.json in --out_dir, which is what the '
                        '`subset_val` stage writes.')
    p.add_argument('--score_only', action='store_true',
                   help='Do not train. Re-score the checkpoints each cell '
                        'already has on disk and rebuild its results.json row '
                        'from them — what to run when the models are there but '
                        'the results file is missing, stale, or was written '
                        'before a val was added to the study. A cell with no '
                        'checkpoint is skipped and whatever row it already has '
                        'is left alone, so this can never lose data it cannot '
                        'regenerate. Two things do not survive the round trip: '
                        'train_secs is recorded as null, and --record_selection '
                        'hooks the training loop, so `selection` (and '
                        '10_selection_moves.png) cannot be rebuilt this way.')
    p.add_argument('--record_selection', action='store_true',
                   help='Record the windows each run actually trains on and '
                        'measure, per epoch, how far that corpus is from val and '
                        'from test. Answers the question the pool distances '
                        'cannot: did the selector move the corpus toward the '
                        'target, or only toward its guide? Adds a few seconds '
                        'and up to --record_cap windows of memory per run.')
    p.add_argument('--record_ids', action='store_true',
                   help='Also dump the resolved pool positions per epoch to '
                        'selected_ids/<arm>__<val>.npz. The per-epoch overlap '
                        'with the offline optima is recorded either way; this '
                        'is for looking at the sets themselves.')
    p.add_argument('--record_cap', type=int, default=4000,
                   help='Windows kept per epoch, by reservoir sampling. 4,000 is '
                        'already plenty for the bootstrap below.')
    p.add_argument('--record_pool', type=int, default=2000)
    p.add_argument('--record_samples', type=int, default=400)
    p.add_argument('--record_repeats', type=int, default=4)
    p.add_argument('--record_repr', type=str, default='revin',
                   help='Must match plot-time --gap_repr to be comparable with '
                        'the pool distances in gap.json.')
    p.add_argument('--record_metric', type=str, default='mmd2')
    # Training / model — forwarded to every arm
    p.add_argument('--features', type=str, default='S', choices=['M', 'S'],
                   help='Recorded in config.json only; every source is one channel '
                        'wide by construction here.')
    p.add_argument('--target', type=str, default='OT')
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
                   help='Raw flags appended to one method\'s command line, where '
                        'METHOD is a method name or "all". Repeatable, and later '
                        'flags win over the per-method defaults. Per-method rather '
                        'than global because the methods do not share a flag '
                        'vocabulary — a --fisher_* flag handed to the baseline is a '
                        'parse error.')
    p.add_argument('--out_dir', type=str, default=None,
                   help='Default: ./ablation/src_<eval data>_ch<channel> — the same '
                        'place source_gap.py writes gap.json, so plot_source.py '
                        'finds both.')
    p.add_argument('--selftest', action='store_true',
                   help='Check that each method really trains on the source it was '
                        'given and guides on the val block, then exit. Run once '
                        'whenever a training script changes.')
    p.add_argument('--dry_run', action='store_true',
                   help='Print the geometry and each command line, train nothing.')
    return p.parse_args()


def main():
    args = build_args()
    bundle = build_bundle(args)
    if args.out_dir is None:
        args.out_dir = default_out_dir(args, bundle)
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    bundle.print_summary()

    arms = args.arms if args.arms is not None else bundle.arm_names
    unknown = [a for a in arms if a not in bundle.arm_names]
    if unknown:
        raise SystemExit(f'--arms {unknown}: not a training source in this study; '
                         f'have {bundle.arm_names}')
    vals = args.vals if args.vals is not None else bundle.val_names
    unknown = [v for v in vals if v not in bundle.val_names]
    if unknown:
        raise SystemExit(f'--vals {unknown}: not a val in this study; '
                         f'have {bundle.val_names}')
    if args.guide_val is not None and args.guide_val not in bundle.val_names:
        raise SystemExit(f'--guide_val {args.guide_val!r}: not a val in this '
                         f'study; have {bundle.val_names}')
    if args.val_mode == 'score':
        guided = [m for m in args.methods if depends_on_val(m)]
        if guided:
            raise SystemExit(
                f'--val_mode score with {guided}: those methods *select training '
                'windows* against the val block, so a shared training run cannot '
                'stand in for all the vals — the models would differ. Drop the '
                'flag (--val_mode auto already shares the model wherever it is '
                'safe to), or restrict --methods to the unguided arms '
                f'{[m for m in METHODS if not is_guided(m)]}.')

    # Resolve the mode once, per method, so the plan printed below is the plan
    # that runs. `auto` asks only whether the arm reads a val block while
    # training — everything else follows from that.
    mode_of = {m: (args.val_mode if args.val_mode != 'auto' else
                   ('retrain' if depends_on_val(m) else 'score'))
               for m in args.methods}
    n_cells = len(args.methods) * len(arms) * len(vals) * len(args.seeds)
    n_trains = sum(len(arms) * len(args.seeds) *
                   (len(vals) if mode_of[m] == 'retrain' else 1)
                   for m in args.methods)
    plan = '  '.join(
        f'{m}:{mode_of[m]}'
        + ('' if mode_of[m] == 'retrain' else
           f'(x1{", guided by " + (args.guide_val or bundle.val_names[0]) if is_guided(m) else ""})')
        for m in args.methods)
    print(f'device={device}  seeds={args.seeds}\n'
          f'sources={arms}\nvals={vals}\nmode={args.val_mode}  ->  {plan}\n'
          f'  -> {n_cells} runs recorded from {n_trains} training runs',
          flush=True)
    if args.score_only:
        have = sum(1 for m in args.methods for a in arms for v in vals
                   for s in args.seeds
                   if has_ckpts(ckpt_dir_for(m, a, v, s, bundle, args.out_dir,
                                             mode_of[m])))
        print(f'  --score_only: training nothing. {have} of {n_cells} cells have '
              'checkpoints and will be re-scored; the rest keep whatever row '
              'results.json already holds.', flush=True)
        if args.record_selection:
            print('     (--record_selection is ignored: it instruments the '
                  'training loop, so `selection` cannot be rebuilt from a '
                  'checkpoint)', flush=True)
    if args.val_mode == 'auto' and n_trains < n_cells:
        saved = n_cells - n_trains
        print(f'     ({saved} training run(s) skipped: the unguided arms do not '
              'read a val block while training, so one model per source serves '
              'every val)', flush=True)

    if args.selftest:
        selftest(args, bundle, args.out_dir)
        return

    if args.dry_run:
        for name in args.methods:
            retrain = mode_of[name] == 'retrain'
            trained = vals if retrain else \
                [(args.guide_val or bundle.val_names[0]) if is_guided(name)
                 else bundle.val_names[0]]
            for arm in arms:
                for val in trained:
                    tag = (f'{slug(arm)}__{val_slug(bundle, val)}_seedS'
                           if retrain else f'{slug(arm)}_seedS')
                    scored = '' if retrain else f'  (then scored on {vals})'
                    print(f'\n{name}  [{arm}]  val={val}{scored}:\n  ' + ' '.join(
                        _argv_for(name, arm, args, bundle,
                                  os.path.join(args.out_dir, 'runs', name, tag),
                                  val)))
        return

    res_path = os.path.join(args.out_dir, 'results.json')
    m = bundle.meta()
    results = {
        'config': {k: v for k, v in vars(args).items()},
        'val_mode_by_method': mode_of,
        # `val` is the primary, kept beside `vals` so a single-val results.json
        # reads exactly as it did before the val axis existed.
        'val': m['val'], 'vals': bundle.val_names, 'val_info': m['vals'],
        'test': m['test'],
        'n_blocks': bundle.n_blocks,
        'arms': bundle.arm_names,
        'arm_info': bundle.summary(),
        'budget': bundle.budget,
        'study': study_fingerprint(bundle, args),
        'runs': [],
    }
    # Merge into an existing file rather than overwriting: the runs are long and
    # this is how a second --methods, --arms or --vals invocation extends the
    # study. An older file has no per-run 'val', and everything in it was run
    # against what is now the primary val, so that is what it is keyed under.
    if os.path.exists(res_path):
        with open(res_path) as f:
            prev = json.load(f)
        # Same setting, same folder — so before merging, check it really is the
        # same setting. An older file has no fingerprint; the parts of one it
        # does carry are reconstructed so it is still checked rather than waved
        # through.
        old_fp = prev.get('study') or {
            'test': {k: prev.get('test', {}).get(k)
                     for k in ('data', 'channel', 'start', 'end')},
            'vals': {name: {k: info.get(k)
                            for k in ('data', 'channel', 'start', 'end')}
                     for name, info in (prev.get('val_info') or {}).items()},
            'budget': prev.get('budget'),
        }
        diff = _describe_difference(old_fp, results['study'])
        if diff:
            raise SystemExit(
                f'{res_path} already holds a different experiment:\n'
                + '\n'.join(diff)
                + '\n\nMerging would put runs that measure different things in '
                  'one file, and the plots would read them as one sweep. Either '
                  'point this run somewhere else with --out_dir, or delete '
                  f'{res_path} (and gap.json beside it) to start the new setting '
                  'fresh. Changing --methods, --seeds, --arms or --vals is not '
                  'this: those extend a study and merge cleanly.')
        redo = {(me, a, v, s) for me in args.methods for a in arms
                for v in vals for s in args.seeds}
        if args.score_only:
            # Only the cells that will actually be re-scored. A cell with no
            # checkpoint is skipped by run_one/run_scored and produces no
            # replacement row, so dropping it here would delete a row this run
            # cannot rebuild — turning a read-only operation into data loss.
            redo = {(me, a, v, s) for (me, a, v, s) in redo
                    if has_ckpts(ckpt_dir_for(me, a, v, s, bundle, args.out_dir,
                                              mode_of[me]))}
        primary = bundle.val_names[0]
        results['runs'] = [
            r for r in prev.get('runs', [])
            if (r['method'], r['arm'], r.get('val', primary), r['seed']) not in redo]
        print(f'  extending {res_path}: kept {len(results["runs"])} earlier runs',
              flush=True)

    def _save():
        # Written after every training run: these are hours-long sweeps and a
        # crash on run 20 must not cost the first nineteen.
        with open(res_path, 'w') as f:
            json.dump(results, f, indent=2)

    # The offline-selected pools, for the arms that train on one. Narrowing is
    # applied per (method, arm) around the run rather than to the bundle once,
    # because the same bundle serves every method in this process and `baseline`
    # must keep seeing the full pool — that contrast is the experiment.
    subsets = {'bundle': bundle}
    if SUBSET_METHODS & set(args.methods):
        by_arm, spath = load_subsets(args, arms)
        subsets['by_arm'] = by_arm
        results['subset_file'] = spath
        print(f'  subsets (vs test) from {spath}: {len(by_arm)} arms, '
              f'{len(next(iter(by_arm.values()))):,} windows each', flush=True)
    if VAL_SUBSET_METHODS & set(args.methods):
        by_val, vpath = load_val_subsets(args, arms, vals)
        subsets['by_val'] = by_val
        results['val_subset_file'] = vpath
        print(f'  subsets (vs val) from {vpath}: {len(by_val)} vals x '
              f'{len(arms)} arms', flush=True)

    for name in args.methods:
        for arm in arms:
            for seed in args.seeds:
                if mode_of[name] != 'retrain':
                    with subset_ctx(name, arm, None, subsets):
                        results['runs'] += run_scored(name, arm, vals, seed, args,
                                                      bundle, args.out_dir, device,
                                                      mode_of[name])
                        _save()
                    continue
                for val in vals:
                    # Inside the val loop: a val-subset arm gets a different
                    # training pool for each val, which is the whole point of it.
                    with subset_ctx(name, arm, val, subsets):
                        results['runs'] += run_one(name, arm, val, seed, args,
                                                   bundle, args.out_dir, device)
                        _save()

    print(f'\nResults saved -> {res_path}', flush=True)
    print('Now plot:  python plot_source.py --dir ' + args.out_dir, flush=True)


if __name__ == '__main__':
    main()
