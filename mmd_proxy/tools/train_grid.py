#!/usr/bin/env python3
"""Run a configurable grid from frozen datasets using the existing sweep driver.

Precedence: saved experiment < --config < --set < explicit CLI options.
Data-defining settings must continue to match the prepared artifact.
"""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mmdproxy.config import Config, _apply_set, _merge, load_doc
from mmdproxy.data.prepared import data_identity, find_entry, load_manifest
from mmdproxy.experiment import sweep
from mmdproxy.models import BUILDERS
from mmdproxy.selection.selectors import ARMS
from mmdproxy.spec import sel_name, train_name


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', type=Path, help='Experiment/training config overlaid on the saved data experiment')
    p.add_argument('--data', type=Path, help='Prepared data directory; otherwise use config data.prepared_root')
    p.add_argument('--output', type=Path, help='Results root; otherwise use config out_dir')
    p.add_argument('--models', '--model', nargs='+', choices=sorted(BUILDERS),
                   help='Override models; default config models list, then model.name; without config cats dlinear')
    seeds = p.add_mutually_exclusive_group()
    seeds.add_argument('--seeds', '--seed', type=int, nargs='+', help='Explicit seed IDs, e.g. 0 1 2')
    seeds.add_argument('--num-seeds', type=int, help='Run seeds 0 through N-1; alternative to --seeds')
    p.add_argument('--methods', '--arms', dest='arms', nargs='+', choices=sorted(ARMS),
                   help='Selection methods; default selection.arms from config')
    p.add_argument('--epochs', type=int)
    p.add_argument('--select-batch', type=int,
                   help='Stepwise offline arms: windows considered at a time (default 32). '
                        'Results at another size need their own --output')
    p.add_argument('--gpu', type=int, help='CUDA device index; normal CPU/MPS fallback applies without CUDA')
    p.add_argument('--cells', type=int, nargs='+', help='Grid cell IDs from --dry-run')
    p.add_argument('--trains', nargs='+', help='Training-source name filters, matching the existing sweep')
    p.add_argument('--vals', nargs='+', help='Validation-source name filters')
    p.add_argument('--max-cells', '--max_cells', type=int)
    p.add_argument('--set', dest='assignments', action='append', default=[], help='Repeatable KEY.PATH=VALUE override')
    p.add_argument('--stages', nargs='+', choices=sweep.STAGES, default=['gap', 'subset', 'train'])
    p.add_argument('--dry-run', '--dry_run', action='store_true')
    p.add_argument('--resume', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--reuse-shared-data', action='store_true',
                   help='Reuse gap/subset caches and resume saved model runs when only their prepared-data ID '
                   'differs. Asserts that the existing prepared data is being reused; '
                   'all other settings, including architecture and training, must match.')
    p.add_argument('--keep-going', action='store_true', help='Record failed cells and continue instead of stopping')
    p.add_argument('--force', action='store_true', help='Recompute cached offline gap/subset stages')
    p.add_argument('--plot-every', '--plot_every', type=int, default=0)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    supplied = load_doc(str(args.config)) if args.config else {}
    config_base = args.config.resolve().parent if args.config else Path.cwd()
    root = args.data
    if root is None:
        prepared = (supplied.get('data') or {}).get('prepared_root')
        if not prepared:
            p.error('provide --data or data.prepared_root in --config')
        root = config_base / prepared
    root = root.resolve()
    manifest = load_manifest(root)
    saved = json.loads((root/manifest['config_file']).read_text())
    if (supplied.get('model') or {}).get('name', saved['model']['name']) != saved['model']['name']:
        saved['model'] = {}  # Do not carry CATS architecture fields into another model.
    doc = _apply_set(_merge(saved, supplied), args.assignments)
    doc['data']['prepared_root'] = str(root)
    if args.reuse_shared_data:
        doc['reuse_shared_data'] = True
    output = args.output
    if output is None:
        configured = doc.get('out_dir')
        if not configured:
            p.error('provide --output or out_dir in --config')
        output = config_base / configured
    doc['out_dir'] = str(output.resolve())
    if args.epochs is not None:
        if args.epochs < 1:
            p.error('--epochs must be positive')
        doc.setdefault('training', {})['epochs'] = args.epochs
    if args.gpu is not None:
        if args.gpu < 0:
            p.error('--gpu must be nonnegative')
        doc.setdefault('training', {})['gpu'] = args.gpu
    if args.max_cells is not None and args.max_cells < 1:
        p.error('--max-cells must be positive')
    if args.plot_every < 0:
        p.error('--plot-every must be nonnegative')
    if args.num_seeds is not None and args.num_seeds < 1:
        p.error('--num-seeds must be positive')
    requested_seeds = list(range(args.num_seeds)) if args.num_seeds is not None else args.seeds
    if requested_seeds is not None:
        doc.setdefault('training', {})['seeds'] = list(dict.fromkeys(requested_seeds))
    effective_seeds = doc['training']['seeds']
    if isinstance(effective_seeds, int) and not isinstance(effective_seeds, bool):
        effective_seeds = [effective_seeds]
    if not isinstance(effective_seeds, list) or not effective_seeds or any(
            isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in effective_seeds):
        p.error('training seeds must be a nonempty list of nonnegative integers')
    doc['training']['seeds'] = list(dict.fromkeys(effective_seeds))
    if args.arms is not None:
        doc.setdefault('selection', {})['arms'] = list(dict.fromkeys(args.arms))
    if args.select_batch is not None:
        if args.select_batch < 4:
            p.error('--select-batch must be at least 4')
        for arm in ('mmd_val_stepwise', 'wasserstein_val_stepwise'):
            doc.setdefault('selection', {}).setdefault('options', {}).setdefault(
                arm, {})['select_batch'] = args.select_batch
    methods = doc['selection']['arms']
    if not isinstance(methods, list) or not methods or any(a not in ARMS for a in methods):
        p.error('selection.arms must be a nonempty list of known selection methods')
    models = args.models
    if models is None:
        model_assignment = any(a.split('=', 1)[0] in ('model', 'model.name') for a in args.assignments)
        if model_assignment:
            models = [doc['model']['name']]
        elif args.config:
            models = doc.get('models', [doc['model']['name']])
        else:
            models = ['cats', 'dlinear']
    if not isinstance(models, list) or not models or any(not isinstance(m, str) for m in models):
        p.error('models must be a nonempty list of model names')
    unknown = set(models) - set(BUILDERS)
    if unknown:
        p.error(f'unknown models: {sorted(unknown)}')
    experiments = []
    model_settings = _apply_set({'model': {}}, [a for a in args.assignments
                               if a.split('=', 1)[0] == 'model' or a.split('=', 1)[0].startswith('model.')])['model']
    model_settings.pop('name', None)
    for model in dict.fromkeys(models):
        experiment = copy.deepcopy(doc)
        if model != experiment.get('model', {}).get('name'):
            experiment['model'] = _merge({'name': model}, model_settings)
        # Validate the effective data settings and grid membership even during a
        # dry run, without loading arrays, CSVs, or model weights.
        chosen = sweep.select_cells(sweep.cells(experiment), args.cells, args.trains, args.vals, args.max_cells)
        held = sweep.grid_held_out(experiment)
        for _, _, cell in chosen:
            cell.setdefault('data', {})['held_out'] = held
            cfg = Config(cell)
            if data_identity(cfg) != manifest['data_identity']:
                p.error('data settings differ from prepared data; generate a new artifact for data changes')
            find_entry(manifest, 'train', train_name(cfg.train_sels))
            find_entry(manifest, 'val', sel_name(cfg.val_sel))
            find_entry(manifest, 'test', sel_name(cfg.test_sel))
        experiments.append(experiment)
    print(f'Loading prepared data {manifest["dataset_id"]}\nNo CSV sampling or scaler fitting.', flush=True)
    for experiment in experiments:
        print(f'\nModel: {experiment["model"]["name"]}; methods: {experiment["selection"]["arms"]}; '
              f'seeds: {experiment["training"]["seeds"]}; '
              f'distance repr: {experiment.get("distance", {}).get("repr", "revin")}', flush=True)
        sweep.run(experiment, stages=args.stages, indices=args.cells,
                  trains=args.trains, vals=args.vals, limit=args.max_cells,
                  dry_run=args.dry_run, keep_going=args.keep_going,
                  force=args.force, plot_every=args.plot_every, resume=args.resume)


if __name__ == '__main__':
    main()
