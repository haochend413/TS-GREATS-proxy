#!/usr/bin/env python3
"""Benchmark the validation-only costs of the MMD proxy and GREATS.

This deliberately does not call ``train_arm``: that routine evaluates the test
set after training, while a cost benchmark has no reason to open the holdout.
The two-epoch loop below mirrors its loader, optimizer, scheduler and selector
logic, but stops before validation/checkpoint/test evaluation. Epoch 1 preserves
the configured warmup; epoch 2 measures a complete fully-active GREATS epoch.

Example:

    python tools/benchmark_training_costs.py \
        --config configs/grid_5x5.json --cells 0 --seed 0
"""

import argparse
import copy
import json
import os
import platform
import sys
import tempfile
import time

import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mmdproxy.config import Config, load_doc
from mmdproxy.data import build_bundle
from mmdproxy.experiment import gap as gap_stage
from mmdproxy.experiment import subset as subset_stage
from mmdproxy.experiment import sweep
from mmdproxy.experiment.train import make_context
from mmdproxy.models import build_model
from mmdproxy.selection.base import take
from mmdproxy.selection.selectors import MMDPoolSelector, build_selector
from mmdproxy.training.evaluate import mse_loss
from mmdproxy.training.loop import make_loader


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--config', default='configs/grid_5x5.json')
    p.add_argument('--cells', type=int, nargs='+', default=[0],
                   help='Grid cell indices to benchmark (default: 0).')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--repeats', type=int, default=6,
                   help='Fresh two-epoch runs per variant (default: 6). Orders '
                        'are counterbalanced in groups of three.')
    p.add_argument('--selector_repeats', type=int, default=10,
                   help='Synchronized active GREATS calls for selector-only timing.')
    p.add_argument('--device', default=None,
                   help='cpu, mps, cuda, or cuda:N. Default: normal trainer choice.')
    p.add_argument('--output', default='benchmark_training_costs.json')
    p.add_argument('--log_every', type=int, default=0,
                   help='Print MMD herding progress every N picks.')
    return p.parse_args()


def _device(requested, gpu):
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device(f'cuda:{gpu}')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps' and hasattr(torch, 'mps'):
        torch.mps.synchronize()


def _timed(fn, device=None):
    if device is not None:
        _sync(device)
    t0 = time.perf_counter()
    value = fn()
    if device is not None:
        _sync(device)
    return value, time.perf_counter() - t0


def time_two_epochs(cfg, bundle, arm, seed, device, pool_positions=None,
                    diversity_weight=None):
    """Run production epochs 1 and 2; epoch 2 has GREATS fully active."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    t_cfg, s_cfg = cfg.training, cfg.selection
    options = cfg.arm_options(arm)
    if diversity_weight is not None:
        options['diversity_weight'] = float(diversity_weight)
    selector = build_selector(arm, s_cfg['ratio'], seed, options)
    ctx = make_context(cfg, bundle, device, seed, cfg.out_dir)

    train_ds = bundle.train
    batch_size = int(t_cfg['batch_size'])
    if isinstance(selector, MMDPoolSelector):
        if pool_positions is None:
            raise ValueError('mmd_val timing requires precomputed pool positions')
        selector.preset(pool_positions)
        positions, _ = selector.select_pool(ctx)
        train_ds = bundle.restricted(positions)
        if str(t_cfg.get('pool_batch', 'match')).lower() == 'match':
            batch_size = max(1, int(round(s_cfg['ratio'] * batch_size)))
    elif hasattr(selector, 'start_run'):
        selector.start_run(ctx)

    loader = make_loader(train_ds, batch_size, shuffle=True, drop_last=True,
                         num_workers=t_cfg['num_workers'], indexed=False,
                         seed=seed)
    if not len(loader):
        raise SystemExit(f'{arm}: no complete training batch')

    model = build_model(cfg.model, bundle.enc_in, bundle.seq_len,
                        bundle.pred_len, device=device).to(device)
    optimizer = Adam(model.parameters(), lr=t_cfg['lr'])
    ctx.optimizer = optimizer
    # These are the first two epochs of the configured run, not a new two-epoch
    # LR schedule. That distinction matters for OneCycleLR.
    scheduler = OneCycleLR(optimizer, max_lr=t_cfg['lr'],
                           steps_per_epoch=len(loader),
                           epochs=t_cfg['epochs'])

    global_step = 0

    def run_epoch(epoch):
        nonlocal global_step
        model.train()
        losses = []
        seen = kept = 0
        before = {k: int(getattr(selector, k, 0))
                  for k in ('active_steps', 'warm_steps', 'fallback_steps')}
        for batch in loader:
            seen += int(batch[0].shape[0])
            tensors = batch
            if selector.kind == 'batch':
                idx, _ = selector.select_batch(model, tensors, global_step, ctx)
                tensors = take(tensors, idx)
            kept += int(tensors[0].shape[0])
            optimizer.zero_grad()
            loss = mse_loss(model, tensors, device, bundle.pred_len)
            loss.backward()
            optimizer.step()
            scheduler.step()
            # Production records loss.item() every step; retain its sync cost.
            losses.append(loss.item())
            global_step += 1
        after = {k: int(getattr(selector, k, 0))
                 for k in ('active_steps', 'warm_steps', 'fallback_steps')}
        return {
            'epoch': epoch, 'steps': len(loader), 'offered_windows': seen,
            'trained_windows': kept, 'mean_train_loss': float(np.mean(losses)),
            'selector_steps': {k: after[k] - before[k] for k in before},
        }

    epoch_rows = []
    for epoch in (1, 2):
        row, seconds = _timed(lambda epoch=epoch: run_epoch(epoch), device)
        row['seconds'] = seconds
        row['seconds_per_step'] = seconds / len(loader)
        epoch_rows.append(row)
    info = selector.info()
    result = {
        'arm': arm,
        'variant': ('diverse' if diversity_weight else
                    'raw' if arm == 'greats' else arm),
        # `seconds` is intentionally the fully-active epoch for simple sorting
        # and backwards-compatible consumers. Both epochs remain explicit.
        'seconds': epoch_rows[1]['seconds'],
        'steps': len(loader),
        'seconds_per_step': epoch_rows[1]['seconds_per_step'],
        'offered_windows': epoch_rows[1]['offered_windows'],
        'trained_windows': epoch_rows[1]['trained_windows'],
        'mean_train_loss': epoch_rows[1]['mean_train_loss'],
        'batch_size': batch_size,
        'selector': info,
        'first_epoch': epoch_rows[0],
        'full_active_epoch': epoch_rows[1],
    }
    del model, optimizer, scheduler, loader
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return result


def time_active_greats(cfg, bundle, seed, device, diversity_weight, repeats):
    """Synchronized selector-only timing on one batch, with one warm-up call."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    options = cfg.arm_options('greats')
    options['diversity_weight'] = float(diversity_weight)
    selector = build_selector('greats', cfg.selection['ratio'], seed, options)
    ctx = make_context(cfg, bundle, device, seed, cfg.out_dir)
    selector.start_run(ctx)
    loader = make_loader(bundle.train, int(cfg.training['batch_size']),
                         shuffle=True, drop_last=True,
                         num_workers=cfg.training['num_workers'], indexed=False,
                         seed=seed)
    batch = next(iter(loader))
    model = build_model(cfg.model, bundle.enc_in, bundle.seq_len,
                        bundle.pred_len, device=device).to(device)
    active_step = int(getattr(selector, 'start_step', 0))
    selector.select_batch(model, batch, active_step, ctx)
    _sync(device)
    samples = []
    for _ in range(int(repeats)):
        _sync(device)
        t0 = time.perf_counter()
        selector.select_batch(model, batch, active_step, ctx)
        _sync(device)
        samples.append(time.perf_counter() - t0)
    del model, loader
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    a = np.asarray(samples)
    return {
        'variant': 'diverse' if diversity_weight else 'raw',
        'repeats': len(samples),
        'seconds_median': float(np.median(a)),
        'seconds_mean': float(a.mean()),
        'seconds_std': float(a.std()),
        'seconds_min': float(a.min()),
        'seconds_max': float(a.max()),
        'samples': samples,
    }


def summarize_epoch_samples(samples, arm, variant):
    got = [x for x in samples if x['arm'] == arm and x['variant'] == variant]
    sec = np.asarray([x['seconds'] for x in got])
    out = dict(got[0])
    out.update(
        repeats=len(got), seconds=float(np.median(sec)),
        seconds_median=float(np.median(sec)), seconds_mean=float(sec.mean()),
        seconds_std=float(sec.std()), seconds_min=float(sec.min()),
        seconds_max=float(sec.max()), seconds_samples=sec.tolist(),
        seconds_per_step=float(np.median(sec)) / got[0]['steps'],
        run_order_positions=[x['order_position'] for x in got],
        first_epoch_seconds_median=float(np.median([
            x['first_epoch']['seconds'] for x in got])),
        first_epoch_seconds_samples=[x['first_epoch']['seconds'] for x in got],
        full_active_epoch_seconds_median=float(np.median(sec)),
        full_active_epoch_seconds_samples=sec.tolist(),
    )
    out.pop('repeat', None)
    out.pop('order_position', None)
    return out


def main():
    args = parse_args()
    if args.repeats < 3:
        raise SystemExit('--repeats must be at least 3 for counterbalancing')
    if args.selector_repeats < 1:
        raise SystemExit('--selector_repeats must be positive')
    source = load_doc(args.config)
    selected = sweep.select_cells(sweep.cells(source), indices=args.cells)
    device = _device(args.device, (source.get('training') or {}).get('gpu', 0))
    report = {
        'config': os.path.abspath(args.config),
        'cells': args.cells,
        'seed': args.seed,
        'device': str(device),
        'environment': {
            'platform': platform.platform(),
            'python': platform.python_version(),
            'numpy': np.__version__,
            'torch': torch.__version__,
            'accelerator': (torch.cuda.get_device_name(device)
                            if device.type == 'cuda' else device.type),
        },
        'notes': [
            'No test windows are materialized.',
            'Training timings exclude validation, checkpointing and test evaluation.',
            'Model construction is outside the epoch timer; batch loading is inside.',
            'mmd_val subset construction is reported separately from its epoch.',
            'GREATS start_step/pause settings are preserved from the config.',
            'Each fresh run executes epochs 1 and 2 in sequence.',
            'Epoch 2 is reported as the directly measured fully-active epoch.',
            'Fresh two-epoch runs use counterbalanced variant order.',
            'Selector-only timings are synchronized and exclude optimizer work.',
        ],
        'test_accessed': False,
        'results': [],
    }

    with tempfile.TemporaryDirectory(prefix='mmdproxy-cost-') as tmp:
        _, grid_kernel_seconds = _timed(
            lambda: sweep.grid_gamma(source, tmp, force=True))
        gamma, _ = sweep.grid_gamma(source, tmp, force=False)
        held_out = sweep.grid_held_out(source)
        report['grid_kernel_fit_seconds'] = grid_kernel_seconds
        report['gamma'] = gamma

        print(f'device={device}  grid kernel fit={grid_kernel_seconds:.3f}s  '
              f'gamma={gamma:.6g}', flush=True)

        for cell_index, cell_name, raw_cell in selected:
            cell = copy.deepcopy(raw_cell)
            cell.setdefault('distance', {})['gamma'] = gamma
            cell.setdefault('data', {})['held_out'] = held_out
            cfg = Config(cell, source=args.config)
            bundle, bundle_seconds = _timed(lambda: build_bundle(cfg))
            if bundle._test is not None:
                raise AssertionError('benchmark setup unexpectedly opened test')

            gap_doc, gap_seconds = _timed(lambda: gap_stage.measure(cfg, bundle))
            subset_doc, subset_total_seconds = _timed(
                lambda: subset_stage.measure(cfg, bundle, tmp, args.log_every))
            mmd_row = subset_doc['subsets']['mmd_val']
            positions = np.asarray(mmd_row['positions'], dtype=int)

            variants = [('mmd_val', None), ('greats', 0.0), ('greats', 1.0)]
            samples = []
            for repeat in range(args.repeats):
                order = list(range(3))
                if (repeat // 3) % 2:
                    order.reverse()
                shift = repeat % 3
                order = order[shift:] + order[:shift]
                for order_position, variant_index in enumerate(order):
                    arm, weight = variants[variant_index]
                    row = time_two_epochs(
                        cfg, bundle, arm, args.seed, device,
                        pool_positions=positions, diversity_weight=weight)
                    row.update(repeat=repeat, order_position=order_position)
                    samples.append(row)
                    print(f'  cell {cell_index:>2} repeat {repeat + 1}/'
                          f'{args.repeats} {arm:<7} {row["variant"]:<7} '
                          f'epoch1={row["first_epoch"]["seconds"]:>7.3f}s  '
                          f'active={row["seconds"]:>7.3f}s', flush=True)

            timings = [
                summarize_epoch_samples(samples, 'mmd_val', 'mmd_val'),
                summarize_epoch_samples(samples, 'greats', 'raw'),
                summarize_epoch_samples(samples, 'greats', 'diverse'),
            ]

            selector_timings = [
                time_active_greats(cfg, bundle, args.seed, device, 0.0,
                                   args.selector_repeats),
                time_active_greats(cfg, bundle, args.seed, device, 1.0,
                                   args.selector_repeats),
            ]
            for row in selector_timings:
                print(f'  active GREATS selector {row["variant"]:<7} '
                      f'{1000 * row["seconds_median"]:.3f} ms/call median',
                      flush=True)

            mmd_epoch = timings[0]['seconds']
            for row in timings:
                row['time_ratio_vs_mmd_val_epoch'] = row['seconds'] / mmd_epoch
                row['time_ratio_vs_mmd_val_full_active_epoch'] = (
                    row['seconds'] / mmd_epoch)
            print('  median training epochs:', flush=True)
            for row in timings:
                print(f'    {row["arm"]:<7} {row["variant"]:<7}  '
                      f'epoch1={row["first_epoch_seconds_median"]:.3f}s  '
                      f'fully-active={row["seconds"]:.3f}s  '
                      f'({row["time_ratio_vs_mmd_val_full_active_epoch"]:.2f}x '
                      'mmd_val)', flush=True)

            if bundle._test is not None:
                raise AssertionError('cost benchmark unexpectedly opened test')
            cell_result = {
                'cell': cell_index,
                'name': cell_name,
                'bundle_build_seconds': bundle_seconds,
                'distribution_gap_seconds': gap_seconds,
                'distribution_gap_mmd2': gap_doc['distances'][
                    'corpus_to_val']['mmd2'],
                'mmd_subset_total_seconds': subset_total_seconds,
                'mmd_herding_seconds': mmd_row['seconds'],
                'mmd_selected_windows': int(len(positions)),
                'mmd_proxy_setup_plus_first_epoch_seconds': (
                    gap_seconds + subset_total_seconds
                    + timings[0]['first_epoch_seconds_median']),
                'epoch_timings': timings,
                'active_selector_timings': selector_timings,
            }
            report['results'].append(cell_result)
            print(f'  cell {cell_index:>2} gap={gap_seconds:.3f}s  '
                  f'MMD subset total={subset_total_seconds:.3f}s '
                  f'(herding={mmd_row["seconds"]:.1f}s)', flush=True)

    def stats(values):
        values = np.asarray(values, dtype=float)
        return {'mean': float(values.mean()),
                'median': float(np.median(values)),
                'min': float(values.min()), 'max': float(values.max())}

    report['summary'] = {
        'distribution_gap_seconds': stats([
            r['distribution_gap_seconds'] for r in report['results']]),
        'mmd_subset_total_seconds': stats([
            r['mmd_subset_total_seconds'] for r in report['results']]),
        'mmd_val_first_epoch_seconds': stats([
            r['epoch_timings'][0]['first_epoch_seconds_median']
            for r in report['results']]),
        'greats_raw_first_epoch_seconds': stats([
            r['epoch_timings'][1]['first_epoch_seconds_median']
            for r in report['results']]),
        'greats_diverse_first_epoch_seconds': stats([
            r['epoch_timings'][2]['first_epoch_seconds_median']
            for r in report['results']]),
        'mmd_val_full_active_epoch_seconds': stats([
            r['epoch_timings'][0]['seconds'] for r in report['results']]),
        'greats_raw_full_active_epoch_seconds': stats([
            r['epoch_timings'][1]['seconds'] for r in report['results']]),
        'greats_diverse_full_active_epoch_seconds': stats([
            r['epoch_timings'][2]['seconds'] for r in report['results']]),
    }

    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, 'w') as f:
        json.dump(report, f, indent=2)
    print(f'\nbenchmark -> {output}', flush=True)


if __name__ == '__main__':
    main()
