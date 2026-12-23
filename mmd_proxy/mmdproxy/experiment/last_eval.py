"""Post-hoc evaluation of already-saved final-epoch checkpoints.

This stage exists for diagnostics made after a validation-selected experiment
has already finished.  It never changes ``results.json``.  Instead it copies
the saved run records into ``results_last.json`` and adds ``last_*`` metrics.

When validation selected the final epoch originally, its existing test metric
is reused and the holdout is not opened.  Otherwise the saved final checkpoint
is loaded and evaluated once.  The artifact records which case applied, making
the additional post-hoc test access explicit rather than folding it into the
precommitted experiment.
"""

import copy
import os

import torch

from ..models import build_model
from ..training.evaluate import evaluate
from . import io


def _device(cfg, device=None):
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device(f'cuda:{cfg.training["gpu"]}')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def _checkpoint(run, out_dir, epoch):
    candidates = []
    if run.get('ckpt_dir'):
        candidates.append(os.path.join(run['ckpt_dir'], f'e{epoch}.pth'))
    candidates.append(os.path.join(
        out_dir, 'runs', f'{run["arm"]}_seed{run["seed"]}', f'e{epoch}.pth'))
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[-1]


def _has_last(run, metric):
    return (run.get('summary') or {}).get(f'last_test_{metric}') is not None


def run(cfg, bundle, out_dir, arms=None, seeds=None, device=None):
    """Create/extend ``results_last.json`` from existing final checkpoints."""
    source = io.read(out_dir, 'results.json', required=True, stage='train')
    source_path = io.path(out_dir, 'results.json')
    dest = io.read(out_dir, 'results_last.json')
    if (dest and dest.get('source_fingerprint') != source.get('fingerprint')
            and not io.accept_prepared_reuse(out_dir, 'results_last.json', cfg,
                                            dest.get('source_fingerprint'),
                                            source.get('fingerprint'))):
        raise SystemExit(
            f'{io.path(out_dir, "results_last.json")} belongs to a different '
            'results.json. Move it aside before evaluating this experiment.')

    wanted_arms = set(arms) if arms else None
    wanted_seeds = set(int(s) for s in seeds) if seeds else None
    previous = {(r.get('arm'), int(r.get('seed', 0))): r
                for r in (dest or {}).get('runs', [])}
    output = copy.deepcopy(source)
    output['source_results'] = source_path
    output['source_fingerprint'] = source.get('fingerprint')
    output['artifact'] = 'posthoc-final-checkpoint-evaluation'
    output['runs'] = []

    metric = cfg.report['metric']
    epochs = int(cfg.training['epochs'])
    device = _device(cfg, device)
    evaluated = reused = skipped = 0

    for original in source.get('runs', []):
        key = (original.get('arm'), int(original.get('seed', 0)))
        run_out = copy.deepcopy(previous.get(key, original))
        selected = ((wanted_arms is None or key[0] in wanted_arms)
                    and (wanted_seeds is None or key[1] in wanted_seeds))
        if not selected or _has_last(run_out, metric):
            output['runs'].append(run_out)
            skipped += int(not selected)
            continue

        rows = run_out.get('epochs') or []
        if len(rows) < epochs:
            raise SystemExit(f'{key[0]}_seed{key[1]} has {len(rows)} epoch rows; '
                             f'cannot evaluate configured final epoch {epochs}')
        last = rows[epochs - 1]
        summary = run_out.setdefault('summary', {})

        # If the original one permitted holdout evaluation was already on the
        # final epoch, copying it is exact and costs no additional test access.
        if all(f'test_{m}' in last for m in ('mse', 'mae')):
            metrics = {m: last[f'test_{m}'] for m in ('mse', 'mae')}
            reused_existing = True
            reused += 1
            checkpoint = run_out.get('evaluation_checkpoint') or \
                _checkpoint(run_out, out_dir, epochs)
        else:
            checkpoint = _checkpoint(run_out, out_dir, epochs)
            if not os.path.exists(checkpoint):
                raise SystemExit(
                    f'final checkpoint missing for {key[0]}_seed{key[1]}: '
                    f'{checkpoint}. This run cannot be backfilled without '
                    'retraining.')
            model = build_model(cfg.model, bundle.enc_in, bundle.seq_len,
                                bundle.pred_len, device=device).to(device)
            model.load_state_dict(torch.load(checkpoint, map_location=device))
            metrics = evaluate(model, bundle.test, device, bundle.pred_len,
                               cfg.training['batch_size'] * 2)
            for name, value in metrics.items():
                last[f'posthoc_last_test_{name}'] = value
            reused_existing = False
            evaluated += 1

        summary.update(
            last_epoch=epochs,
            last_val_mse=last.get('val_mse'),
            last_test_mse=float(metrics['mse']),
            last_test_mae=float(metrics['mae']),
        )
        run_out['posthoc_last'] = {
            'checkpoint': checkpoint,
            'epoch': epochs,
            'reused_existing_test_metric': reused_existing,
            'additional_test_evaluations': 0 if reused_existing else 1,
            'source_test_evaluations': int(original.get('test_evaluations', 0)),
        }
        output['runs'].append(run_out)
        # Persist after every model: a long evaluation can resume without
        # reopening test for runs already present in this separate artifact.
        io.write(out_dir, 'results_last.json', output)
        action = 'reused existing metric' if reused_existing else 'evaluated checkpoint'
        print(f'  [{key[0]} seed {key[1]}] {action}: '
              f'last_test_mse={metrics["mse"]:.5f}', flush=True)

    output['posthoc_summary'] = {
        'new_checkpoint_evaluations': evaluated,
        'reused_existing_final_metrics': reused,
        'runs_outside_filter': skipped,
    }
    path = io.write(out_dir, 'results_last.json', output)
    print(f'last-epoch results -> {path}  '
          f'({evaluated} evaluated, {reused} reused)', flush=True)
    return output
