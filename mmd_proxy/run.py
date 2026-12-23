#!/usr/bin/env python3
"""The experiment driver.

    python run.py all     --config configs/etth1_self.json
    python run.py gap     --config configs/etth1_self.json
    python run.py subset  --config configs/etth1_self.json
    python run.py train   --config configs/etth1_self.json --arms random greats
    python run.py probe   --config configs/etth1_self.json
    python run.py report  --config configs/etth1_self.json
    python run.py status  --config configs/etth1_self.json

Stages, in the order `all` runs them:

    gap      how far the corpus sits from validation. Fits the train+validation
             kernel bandwidth every later selection stage reads. Test remains
             unopened. No GPU, ~1 min.
    subset   the offline MMD-minimum subset aimed at validation. No GPU.
    train    one model per (arm, seed). The GPU stage.
    last_eval post-hoc evaluation of saved final checkpoints. Writes a separate
             results_last.json and never modifies results.json.
    probe    per-batch agreement between the gradient score and the kernel
             attraction, at several model states. Needs `train` for the
             checkpoints, or probes an untrained model with --states init.
    report   the four-level verdict plus the figures.

Two stages stand outside that order, because they are about the *grid* rather
than one cell:

    matrix   the trained grid, panelled both ways round: one panel per corpus
             over every val block, and one panel per val block over every
             corpus, each arm a line. Reads results.json, trains nothing.

Anything in the config can be overridden without editing it:

    python run.py all --config configs/etth1_self.json \
        --set training.epochs=3 --set model.name=dlinear \
        --set selection.arms='["random","greats","mmd_val"]'

`--set` values are read as JSON where they parse as JSON and as plain strings
otherwise, so `--set data.path=../demos/local_data` and
`--set training.seeds=[0,1,2]` both do what they look like.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mmdproxy import build_bundle, load_config
from mmdproxy.config import load_doc
from mmdproxy.experiment import (gap, io, last_eval, matrix, probe, report,
                                 subset, sweep, train)

STAGES = ('gap', 'subset', 'train', 'last_eval', 'probe', 'report', 'all', 'status',
          'sweep', 'sweep_status', 'matrix')


def build_args():
    p = argparse.ArgumentParser(
        description=__doc__.split('\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    p.add_argument('stage', choices=STAGES)
    p.add_argument('--config', type=str, default=None,
                   help='The experiment JSON. Every stage reads the same one.')
    p.add_argument('--set', dest='assignments', action='append', default=None,
                   metavar='KEY.PATH=VALUE',
                   help='Override one config value. Repeatable.')
    p.add_argument('--out_dir', type=str, default=None,
                   help='Results ROOT. Artefacts land in '
                        '<root>/<experiment slug>/<model>, so a sweep keeps one '
                        'directory per cell. Default: ./results.')
    p.add_argument('--arms', type=str, nargs='+', default=None,
                   help='train: which arms to run. Default: selection.arms. '
                        'Lets one invocation extend an experiment, or split it '
                        'across GPUs.')
    p.add_argument('--seeds', type=int, nargs='+', default=None,
                   help='train: which seeds to run; matrix: which saved seeds '
                        'to plot. Default: all configured/saved seeds.')
    p.add_argument('--greats_diversity', '--greats-diversity',
                   dest='greats_diversity', action='store_true',
                   help='Enable the GREATS identity-Hessian diversity '
                        'correction (equivalent to setting selection.options.'
                        'greats.diversity_weight=1.0). Existing config and '
                        '--set values for that weight are overridden.')
    p.add_argument('--states', type=str, nargs='+', default=['init', '1', '5'],
                   help='probe: model states to score at — "init" or an epoch '
                        'number. The proxy is allowed to decay with training, '
                        'and this is what would show it.')
    p.add_argument('--from_arm', type=str, default=None,
                   help='probe: the run whose checkpoints supply the model '
                        'states. Default: random_seed<first seed> — a '
                        'trajectory neither selection rule produced.')
    p.add_argument('--probe_batches', type=int, default=40)
    m = p.add_argument_group('matrix (the trained grid, panelled both ways)')
    m.add_argument('--summary', type=str, default=None,
                   choices=['selected', 'last'],
                   help='matrix: test loss under the checkpoint policy used '
                        'during training: selected (validation-chosen epoch) or '
                        'last (precommitted final epoch). Test is evaluated once.')
    m.add_argument('--baseline', type=str, default='random',
                   help='matrix: the arm the others are counted against — the '
                        'panel titles, the gain column, and the quantity the '
                        'matrix_delta_* figures plot (arm minus this).')
    m.add_argument('--sort-by', '--sort_by', choices=['auto', 'mmd', 'wasserstein', 'config'],
                   default='auto', help='matrix: order both axes by increasing distance '
                   'to fixed test. Auto matches the proxy comparison; both proxies '
                   'produce two ordered versions. Config restores the original order.')
    m.add_argument('--delta_arms', type=str, nargs=2, default=None,
                   metavar='ARM',
                   help='matrix: the two arms whose gains over the baseline the '
                        'agreement figure correlates. Default: greats and '
                        'mmd_val when both are present.')
    m.add_argument('--max_trains', type=int, default=None,
                   help='matrix: keep only the first N corpora.')
    m.add_argument('--max_vals', type=int, default=None,
                   help='matrix: keep only the first N val blocks.')
    m.add_argument('--free_y', action='store_true',
                   help='matrix: let every panel scale its own y-axis. Off by '
                        'default — every number is a loss on the one fixed test '
                        'block, so a shared axis is the honest one.')
    m.add_argument('--dpi', type=int, default=130,
                   help='matrix: 31 panels at 130 dpi is a ~4000px image.')
    p.add_argument('--force', action='store_true',
                   help='gap / subset: recompute even when the shared directory '
                        'already holds an answer for this corpus and kernel.')
    p.add_argument('--log_every', type=int, default=0,
                   help='subset: print the greedy objective every N picks.')
    g = p.add_argument_group('sweep (a grid of cells: sweep.train x sweep.val)')
    g.add_argument('--stages', type=str, nargs='+', default=['gap', 'subset'],
                   choices=list(sweep.STAGES),
                   help='sweep: which stages to run per cell. The default is the '
                        'cheap offline pair — run those over the whole grid '
                        'first, inspect _sweep/sweep.json, then spend GPU on '
                        'the cells worth training.')
    g.add_argument('--cells', type=int, nargs='+', default=None,
                   help='sweep: run only these cell indices (see `sweep_status`).')
    g.add_argument('--trains', type=str, nargs='+', default=None,
                   help='sweep: keep only cells whose corpus matches one of these.')
    g.add_argument('--vals', type=str, nargs='+', default=None,
                   help='sweep: keep only cells whose val matches one of these.')
    g.add_argument('--max_cells', type=int, default=None)
    g.add_argument('--top', type=int, default=45,
                   help='Maximum rows in aggregate ranked figures; all rows '
                        'remain in sweep.json.')
    g.add_argument('--stop_on_error', action='store_true',
                   help='sweep: abort on the first failing cell instead of '
                        'recording it and carrying on.')
    p.add_argument('--resume', action='store_true',
                   help='train/sweep: reuse completed arm-and-seed runs in '
                        'results.json and train only missing runs.')
    g.add_argument('--plot_every', type=int, default=1, metavar='N',
                   help='sweep: refresh _sweep/sweep.json and live figures '
                        'after every N completed cells (default: 1; 0 disables '
                        'intermediate plotting). Status and logging remain on.')
    p.add_argument('--dry_run', action='store_true',
                   help='sweep: list the cells and the run count, do nothing.')
    p.add_argument('--no_distribution', action='store_true',
                   help='report: skip the per-epoch corpus distances, which are '
                        'the slow part of the report.')
    return p.parse_args()


def enable_greats_diversity(doc):
    """Turn on the paper's identity-Hessian GREATS correction in a config doc."""
    greats = doc.setdefault('selection', {}).setdefault(
        'options', {}).setdefault('greats', {})
    greats['diversity_weight'] = 1.0
    return doc


def status(cfg, out_dir):
    print(f'\n{cfg.shared_dir}   (shared: model-independent)', flush=True)
    print(f'{out_dir}   (this model)', flush=True)
    for name, stage in (('gap.json', 'gap'), ('subsets.json', 'subset'),
                        ('results.json', 'train'), ('probe.json', 'probe'),
                        ('report.json', 'report')):
        where = cfg.shared_dir if name in ('gap.json', 'subsets.json') else out_dir
        doc = io.read(where, name)
        mark = 'present' if doc else f'MISSING — run `{stage}`'
        extra = ''
        if doc and name == 'results.json':
            done = {(r['arm'], r['seed']) for r in doc.get('runs', [])}
            want = {(a, s) for a in cfg.arms for s in cfg.seeds}
            missing = sorted(want - done)
            spare = len(done - want)
            extra = (f'   {len(done & want)}/{len(want)} (arm, seed) cells'
                     + (f'   missing {missing[:6]}' if missing else '   complete')
                     + (f'   (+{spare} outside this config)' if spare else ''))
        if doc and name == 'subsets.json':
            extra = '   ' + ', '.join(sorted(doc.get('subsets', {})))
        print(f'  {name:<16}{mark}{extra}', flush=True)
    figs = os.path.join(out_dir, 'figures')
    got = sorted(os.listdir(figs)) if os.path.isdir(figs) else []
    print(f'  figures/        {len(got)} file(s)'
          + (f'   {", ".join(got)}' if got else ''), flush=True)


def main():
    args = build_args()

    if args.stage in ('sweep', 'sweep_status', 'matrix'):
        doc = load_doc(args.config, args.assignments)
        if args.greats_diversity:
            enable_greats_diversity(doc)
        if args.out_dir:
            doc['out_dir'] = args.out_dir
        if args.stage == 'matrix':
            # Training configs overlay the frozen experiment, just as train_grid
            # does. Resolve paths before cells construct Config without source.
            prepared = (doc.get('data') or {}).get('prepared_root')
            if prepared:
                import json
                from pathlib import Path
                from mmdproxy.config import _merge
                from mmdproxy.data.prepared import load_manifest
                config_base = Path(args.config).resolve().parent if args.config else Path.cwd()
                data_root = (config_base / prepared).resolve()
                manifest = load_manifest(data_root)
                saved = json.loads((data_root / manifest['config_file']).read_text())
                if (doc.get('model') or {}).get('name', saved['model']['name']) != saved['model']['name']:
                    saved['model'] = {}
                doc = _merge(saved, doc)
                doc['data']['prepared_root'] = str(data_root)
                if not args.out_dir and doc.get('out_dir'):
                    doc['out_dir'] = str((config_base / doc['out_dir']).resolve())
            # The val axis needs a study to hang off, and a sweep file leaves
            # study.train/val empty — so the first candidate stands in while the
            # geometry is resolved. Nothing here trains on it.
            cell = dict(doc)
            cell.pop('sweep', None)
            cell.setdefault('study', {})
            sw = (doc.get('sweep') or {})
            if sw.get('train'):
                cell['study']['train'] = sw['train'][0]
            if sw.get('val'):
                cell['study']['val'] = sw['val'][0]
            from mmdproxy.config import Config
            cfg = Config(cell)
            cfg.describe()
            matrix.run(doc, cfg, trains=args.trains, vals=args.vals,
                       arms=args.arms, seeds=args.seeds, summary=args.summary,
                       baseline=args.baseline, delta_arms=args.delta_arms,
                       max_trains=args.max_trains, max_vals=args.max_vals,
                       dpi=args.dpi, free_y=args.free_y, sort_by=args.sort_by)
            return
        if args.stage == 'sweep_status':
            sweep.status(doc, args.cells, args.trains, args.vals, args.max_cells)
            return
        sweep.run(doc, stages=args.stages, indices=args.cells, trains=args.trains,
                  vals=args.vals, limit=args.max_cells, dry_run=args.dry_run,
                  arms=args.arms, seeds=args.seeds, states=args.states,
                  probe_batches=args.probe_batches, force=args.force,
                  log_every=args.log_every,
                  no_distribution=args.no_distribution,
                  keep_going=not args.stop_on_error,
                  plot_every=args.plot_every, resume=args.resume)
        return

    doc = load_doc(args.config, args.assignments)
    if args.greats_diversity:
        enable_greats_diversity(doc)
    if args.out_dir:
        doc['out_dir'] = args.out_dir
    from mmdproxy.config import Config
    cfg = Config(doc, source=args.config)
    out_dir = cfg.out_dir
    io.ensure(out_dir)
    io.ensure(cfg.shared_dir)
    cfg.describe()
    print('', flush=True)

    if args.stage == 'status':
        status(cfg, out_dir)
        return

    cfg.save(io.path(out_dir, 'config.json'))
    bundle = build_bundle(cfg)
    bundle.describe()

    stage = args.stage
    # The two offline stages write into the shared directory one level up: they
    # build no model, so their answer is the same for every backbone.
    if stage in ('gap', 'all'):
        print('\n== 1. gap ==', flush=True)
        gap.run(cfg, bundle, force=args.force)
    if stage in ('subset', 'all'):
        print('\n== 2. subset ==', flush=True)
        subset.run(cfg, bundle, log_every=args.log_every, force=args.force)
    if stage in ('train', 'all'):
        print('\n== 3. train ==', flush=True)
        train.run(cfg, bundle, out_dir, args.arms, args.seeds,
                  resume=args.resume)
    if stage == 'last_eval':
        print('\n== post-hoc final-checkpoint evaluation ==', flush=True)
        last_eval.run(cfg, bundle, out_dir, args.arms, args.seeds)
    if stage in ('probe', 'all'):
        print('\n== 4. probe ==', flush=True)
        probe.run(cfg, bundle, out_dir, args.from_arm,
                  [s for s in args.states], args.probe_batches)
    if stage in ('report', 'all'):
        print('\n== 5. report ==', flush=True)
        report.run(cfg, bundle, out_dir, args.no_distribution)


if __name__ == '__main__':
    main()
