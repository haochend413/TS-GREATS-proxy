"""Stage 3 — train every arm on the same corpus, val block and test block.

One model per (arm, seed). Everything except the selection rule is held fixed:
same backbone, same optimiser, same schedule, same number of epochs, same val
block picking the epoch, same test block reporting the number. That is what
makes a difference between two arms attributable to the choice of windows.

What is recorded per run, beyond the metrics: the corpus positions the arm
actually trained on, epoch by epoch, and the score it gave each window it was
shown. The positions are exact — the loader carries them — so "did GREATS keep
the windows MMD would have kept" is a set operation and not a reconstruction.

Results merge. Running the stage again with different arms, or more seeds,
extends `results.json` rather than replacing it; running it against a different
geometry is refused before anything is written.
"""

import numpy as np
import torch

from ..selection.base import Context
from ..selection.selectors import MMDPoolSelector, build_selector
from ..training.loop import train_arm
from ..selection.stepwise import StepwisePoolSelector
from ..selection.wasserstein import WassersteinPoolSelector
from . import io, subset as subset_stage


def _selector_for(arm, cfg, seed, out_dir, bundle=None):
    sel = build_selector(arm, cfg.selection['ratio'], seed, cfg.arm_options(arm))
    if isinstance(sel, StepwisePoolSelector):
        sel.preset(subset_stage.ensure_stepwise(cfg, bundle, arm)['positions'])
    if isinstance(sel, WassersteinPoolSelector):
        row = subset_stage.ensure_wasserstein(cfg, bundle, arm=arm)
        sel.preset(row['positions'], row)
    if isinstance(sel, MMDPoolSelector):
        if sel.representation is not None:
            subset_stage.ensure_mmd(cfg, bundle, arm)
        doc = io.check_fingerprint(cfg.shared_dir, 'subsets.json', cfg, 'data_fingerprint')
        got = (doc or {}).get('subsets', {}).get(arm)
        if got and got.get('positions'):
            scores = None
            suffix = sel.method_suffix
            p = io.path(cfg.shared_dir, f'attraction_{sel.against}{suffix}.npz')
            try:
                scores = np.load(p)['attraction']
            except (OSError, KeyError):
                pass
            sel.preset(got['positions'], scores)
            print(f'  [{arm}] reusing the subset from subsets.json '
                  f'({len(got["positions"]):,} windows)', flush=True)
        else:
            print(f'  [{arm}] no saved subset — choosing one now. Run the '
                  '`subset` stage first to keep it beside its distances.',
                  flush=True)
    return sel


def make_context(cfg, bundle, device, seed, out_dir):
    ctx = Context(bundle=bundle, cfg=cfg, device=device, seed=seed,
                  repr_name=cfg.distance['repr'], pred_len=bundle.pred_len,
                  lr=cfg.training['lr'])
    # A pinned config value is authoritative even when `gap` was not run.  The
    # old path only copied gap.json, so running `train` directly silently refit a
    # bandwidth from train + val + test in Context.kernel().
    if cfg.distance.get('gamma') is not None:
        ctx.gamma = float(cfg.distance['gamma'])
        return ctx
    # Otherwise share the train+validation kernel `gap` fitted.
    from .gap import gamma_from
    g, _ = gamma_from(cfg.shared_dir, cfg=cfg)
    if g is not None:
        ctx.gamma = g
    return ctx


def _completed(run, cfg):
    """A saved run can be reused only after its full test result was written."""
    key = f'{cfg.report.get("summary", "selected")}_test_{cfg.report["metric"]}'
    value = (run.get('summary') or {}).get(key)
    return (run.get('test_evaluations') == 1
            and len(run.get('epochs') or []) == int(cfg.training['epochs'])
            and value is not None and np.isfinite(value))


def run(cfg, bundle, out_dir, arms=None, seeds=None, device=None, progress=None,
        resume=False):
    io.ensure(out_dir)
    prev = io.check_fingerprint(out_dir, 'results.json', cfg)
    arms = arms or cfg.arms
    seeds = seeds or cfg.seeds
    unknown = [a for a in arms if a not in cfg.arms]
    if unknown:
        print(f'  note: {unknown} are not in selection.arms but will be run',
              flush=True)
    device = device or torch.device(
        f'cuda:{cfg.training["gpu"]}' if torch.cuda.is_available() else
        ('mps' if torch.backends.mps.is_available() else 'cpu'))

    doc = prev or {'fingerprint': cfg.fingerprint(), 'runs': []}
    doc['fingerprint'] = cfg.fingerprint()
    doc['meta'] = bundle.meta()
    doc['config'] = cfg.raw
    redo = {(a, s) for a in arms for s in seeds}
    reusable = ({(r['arm'], r['seed']): r for r in doc.get('runs', [])
                 if (r['arm'], r['seed']) in redo and _completed(r, cfg)}
                if resume else {})
    kept = [r for r in doc.get('runs', [])
            if (r['arm'], r['seed']) not in redo
            or reusable.get((r['arm'], r['seed'])) is r]
    if len(kept) != len(doc.get('runs', [])):
        print(f'  extending results.json: kept {len(kept)} earlier runs', flush=True)
    doc['runs'] = kept

    print(f'device={device}  arms={arms}  seeds={seeds}', flush=True)
    for seed in seeds:
        for arm in arms:
            if (arm, seed) in reusable:
                print(f'  [{arm} seed {seed}] reusing completed run', flush=True)
                if progress:
                    progress({'event': 'run_skipped', 'arm': arm, 'seed': seed})
                continue
            print(f'\n=== {arm}  seed {seed} ===', flush=True)
            sel = _selector_for(arm, cfg, seed, out_dir, bundle)
            ctx = make_context(cfg, bundle, device, seed, out_dir)
            def arm_progress(event, _arm=arm, _seed=seed):
                if progress:
                    progress(dict(event, arm=_arm, seed=_seed))
            rec_out, _, _ = train_arm(arm, sel, bundle, ctx, cfg, seed, out_dir,
                                      device, record=cfg.selection['record'],
                                      progress=arm_progress)
            doc['runs'].append(rec_out)
            # The first completed run has now legitimately opened the holdout;
            # refresh metadata so results record its realised geometry.
            doc['meta'] = bundle.meta()
            # Written after every run: these are long sweeps and a crash on the
            # last arm must not cost the first three.
            io.write(out_dir, 'results.json', doc)
            if progress:
                policy = cfg.report.get('summary', 'selected')
                progress({'event': 'run_completed', 'arm': arm, 'seed': seed,
                          'evaluation_policy': policy,
                          'evaluation_epoch': rec_out['summary'].get(
                              f'{policy}_epoch'),
                          'test_evaluations': rec_out.get('test_evaluations', 0)})
            s = rec_out['summary']
            policy = cfg.report.get('summary', 'selected')
            print(f'  [{arm}] {policy}_test_mse='
                  f'{s.get(f"{policy}_test_mse", float("nan")):.5f}',
                  flush=True)

    p = io.write(out_dir, 'results.json', doc)
    print(f'\nresults -> {p}', flush=True)
    return doc
