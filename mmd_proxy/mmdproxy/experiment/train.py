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
from ..selection.wasserstein import WassersteinPoolSelector
from . import io, subset as subset_stage


def _selector_for(arm, cfg, seed, out_dir, bundle=None):
    sel = build_selector(arm, cfg.selection['ratio'], seed, cfg.arm_options(arm))
    if isinstance(sel, WassersteinPoolSelector):
        row = subset_stage.ensure_wasserstein(cfg, bundle)
        sel.preset(row['positions'], row)
    if isinstance(sel, MMDPoolSelector):
        doc = io.read(cfg.shared_dir, 'subsets.json')
        got = (doc or {}).get('subsets', {}).get(arm)
        if got and got.get('positions'):
            scores = None
            p = io.path(cfg.shared_dir, f'attraction_{sel.against}.npz')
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
    g, _ = gamma_from(cfg.shared_dir)
    if g is not None:
        ctx.gamma = g
    return ctx


def run(cfg, bundle, out_dir, arms=None, seeds=None, device=None, progress=None):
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
    kept = [r for r in doc.get('runs', []) if (r['arm'], r['seed']) not in redo]
    if len(kept) != len(doc.get('runs', [])):
        print(f'  extending results.json: kept {len(kept)} earlier runs', flush=True)
    doc['runs'] = kept

    print(f'device={device}  arms={arms}  seeds={seeds}', flush=True)
    for seed in seeds:
        for arm in arms:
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
