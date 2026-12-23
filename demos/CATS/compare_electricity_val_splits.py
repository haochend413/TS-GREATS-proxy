#!/usr/bin/env python3
"""Compare two electricity:5 validation spans with GREATS and random selection.

Run from TS-GREATS-proxy:
    .venv/bin/python demos/CATS/compare_electricity_val_splits.py

Two GREATS jobs and one shared random job use the split resolver in
plot_series.py. The upper panels show the raw series and target spans. The
lower panels compare both methods' validation and test MSE at every saved
epoch. Each method's checkpoint is chosen by that case's validation MSE;
test curves are post-hoc diagnostics only.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_provider.dataset import resolve_split_borders
from plot_series import draw_spans, rolling


ROOT = Path(__file__).resolve().parents[2]
GREATS_TRAINER = Path(__file__).with_name('train_greats.py')
RANDOM_TRAINER = Path(__file__).with_name('train.py')
CASES = (
    ('val_55_65', (0.55, 0.65), 'Validation 55–65%'),
    ('val_67_77', (0.67, 0.77), 'Validation 67–77%'),
)
TRAIN = (0.0, 0.55)
TEST = (0.9, 1.0)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-path', type=Path, default=ROOT / 'demos/local_data')
    p.add_argument('--out-dir', type=Path,
                   default=ROOT / 'results/electricity_ch5_greats_val_comparison')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--eval-batch-size', type=int, default=128)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--selection-ratio', type=float, default=0.5)
    p.add_argument('--guiding-size', type=int, default=32)
    p.add_argument('--greats-start-step', type=int, default=100)
    p.add_argument('--downsample', type=float, default=None,
                   help='Optional train-only fraction for a quick trial. Full train is the default.')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--seq-len', type=int, default=96)
    p.add_argument('--label-len', type=int, default=48)
    p.add_argument('--pred-len', type=int, default=96)
    p.add_argument('--d-model', type=int, default=256)
    p.add_argument('--d-ff', type=int, default=256)
    p.add_argument('--n-heads', type=int, default=16)
    p.add_argument('--d-layers', type=int, default=3)
    p.add_argument('--force', action='store_true',
                   help='Retrain both GREATS jobs and the shared random job.')
    p.add_argument('--dry-run', action='store_true', help='Check spans and print training commands.')
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.eval_batch_size < 1:
        p.error('epochs and batch sizes must be positive')
    if not 0 < args.selection_ratio <= 1:
        p.error('--selection-ratio must be in (0, 1]')
    if args.downsample is not None and not 0 < args.downsample <= 1:
        p.error('--downsample must be in (0, 1]')
    import math
    random_kept = math.ceil(args.selection_ratio * args.batch_size)
    greats_kept = max(1, round(args.selection_ratio * args.batch_size))
    if random_kept != greats_kept:
        p.error('this batch size and selection ratio give different retained '
                f'counts (random {random_kept}, GREATS {greats_kept}); choose '
                'a budget-matched combination')
    args.dataset_path = args.dataset_path.resolve()
    args.out_dir = args.out_dir.resolve()
    return args


def train_command(args, case_dir, val_range, method):
    trainer = GREATS_TRAINER if method == 'greats' else RANDOM_TRAINER
    cmd = [sys.executable, str(trainer),
           '--data', 'electricity',
           '--dataset_path', str(args.dataset_path),
           '--univariate', '--channels', '5',
           '--train_range', *map(str, TRAIN),
           '--val_range', *map(str, val_range),
           '--test_range', *map(str, TEST),
           '--seq_len', str(args.seq_len), '--label_len', str(args.label_len),
           '--pred_len', str(args.pred_len),
           '--train_epochs', str(args.epochs), '--batch_size', str(args.batch_size),
           '--learning_rate', str(args.learning_rate),
           '--seed', str(args.seed), '--gpu', str(args.gpu),
           '--d_model', str(args.d_model), '--d_ff', str(args.d_ff),
           '--n_heads', str(args.n_heads), '--d_layers', str(args.d_layers),
           '--checkpoints', str(case_dir)]
    if method == 'greats':
        cmd += ['--greats_data', 'electricity',
                '--selection_ratio', str(args.selection_ratio),
                '--guiding_size', str(args.guiding_size),
                '--greats_start_step', str(args.greats_start_step),
                '--guiding_random']
    else:
        cmd += ['--select_ratio', str(args.selection_ratio),
                '--select_start_step', str(args.greats_start_step)]
    if args.downsample is not None:
        cmd += ['--downsample', str(args.downsample)]
    return cmd


def saved_run_matches(case_dir, cmd, epochs):
    manifest = case_dir / 'command.json'
    if not manifest.exists():
        return False
    if json.loads(manifest.read_text()) != cmd:
        return False
    return all((case_dir / f'best_e{i}.pth').exists()
               for i in range(1, epochs + 1))


def run_training(args, case_dir, cmd):
    if not args.force and saved_run_matches(case_dir, cmd, args.epochs):
        print(f'Reusing checkpoints: {case_dir}', flush=True)
        return
    case_dir.mkdir(parents=True, exist_ok=True)
    log = case_dir / 'training_stdout.log'
    print(f'Training {case_dir.name}; live log: {log}', flush=True)
    with log.open('w') as stream:
        result = subprocess.run(cmd, cwd=ROOT, stdout=stream,
                                stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        tail = '\n'.join(log.read_text().splitlines()[-25:])
        raise RuntimeError(f'{case_dir.name} training failed (exit {result.returncode}); '
                           f'see {log}\n{tail}')
    (case_dir / 'command.json').write_text(json.dumps(cmd, indent=2) + '\n')


@torch.no_grad()
def mse(model, loader, device, pred_len):
    model.eval()
    sum_sq = 0.0
    count = 0
    for bx, by, _bxm, _bym in loader:
        diff = model(bx.float().to(device))[:, -pred_len:, :] - \
               by.float().to(device)[:, -pred_len:, :]
        sum_sq += float(diff.square().sum())
        count += diff.numel()
    if not count:
        raise RuntimeError('evaluation split has no windows')
    return sum_sq / count


def evaluate_checkpoints(args, case_dir, val_range, metrics_path,
                         shared_test_mse=None):
    checkpoints = [case_dir / f'best_e{i}.pth' for i in range(1, args.epochs + 1)]
    if (not args.force and metrics_path.exists() and
            metrics_path.stat().st_mtime >= max(p.stat().st_mtime for p in checkpoints)):
        cached = json.loads(metrics_path.read_text())
        if (len(cached.get('epochs', [])) == args.epochs and
                cached.get('val_range') == list(val_range)):
            print(f'Reusing checkpoint metrics: {case_dir}', flush=True)
            return cached
    # Read the exact saved training config, so model geometry, channel selection,
    # scaler, and split ranges match the checkpoints even when CLI flags change.
    from train_greats import _data_provider, build_model
    cfg = argparse.Namespace(**json.loads((case_dir / 'config.json').read_text()))
    # The random model never uses validation data during training. Its one
    # trajectory can therefore be scored against either validation span.
    cfg.val_range = list(val_range)
    cfg.batch_size = args.eval_batch_size
    cfg.num_workers = 0
    _val_ds, val_loader = _data_provider(cfg, 'val')
    test_loader = None
    if shared_test_mse is None:
        _test_ds, test_loader = _data_provider(cfg, 'test')
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    model = build_model(cfg, 1).to(device)
    rows = []
    for epoch in range(1, args.epochs + 1):
        checkpoint = checkpoints[epoch - 1]
        model.load_state_dict(torch.load(checkpoint, map_location=device,
                                         weights_only=True))
        val_mse = mse(model, val_loader, device, cfg.pred_len)
        test_mse = (shared_test_mse[epoch] if shared_test_mse is not None else
                    mse(model, test_loader, device, cfg.pred_len))
        rows.append({'epoch': epoch, 'val_mse': val_mse, 'test_mse': test_mse})
        print(f'  {case_dir.name} epoch {epoch}: val={val_mse:.5f} '
              f'test={test_mse:.5f}', flush=True)
    best = min(rows, key=lambda row: row['val_mse'])
    record = {'val_range': list(val_range), 'epochs': rows,
              'selected_epoch': best['epoch'],
              'selected_val_mse': best['val_mse'],
              'selected_test_mse': best['test_mse'],
              'note': 'Test at every epoch is exploratory; selection uses validation only.'}
    metrics_path.write_text(json.dumps(record, indent=2) + '\n')
    return record


def plot_figure(args, dates, signal, records):
    fig, axes = plt.subplots(2, 2, figsize=(17, 9), layout='constrained')
    colors = {'greats': '#4C72B0', 'random': '#DD8452'}
    all_mse = [r[k] for pair in records for record in pair.values()
               for r in record['epochs']
               for k in ('val_mse', 'test_mse')]
    ymax = max(all_mse) * 1.10
    for j, ((name, val_range, title), pair) in enumerate(zip(CASES, records)):
        b1, b2 = resolve_split_borders(
            len(signal), args.seq_len, args.pred_len, TRAIN, val_range, TEST,
            name='electricity')
        spans = {key: (b1[i] + (args.seq_len if i else 0), b2[i])
                 for i, key in enumerate(('train', 'val', 'test'))}
        top = axes[0, j]
        top.plot(dates, signal, lw=0.45, color='0.35', alpha=0.75)
        smooth, _ = rolling(signal, max(8, len(signal) // 200))
        top.plot(dates, smooth, lw=1.3, color='#C44E52', label='rolling mean')
        draw_spans(top, spans, dates, show_labels=True)
        top.set_title(f'{chr(65+j)}. {title} · train 0–55%, test 90–100%')
        top.set_ylabel('Electricity channel 5 (raw)')
        top.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        top.tick_params(axis='x', rotation=25)
        top.grid(alpha=0.2)

        bottom = axes[1, j]
        epochs = [r['epoch'] for r in pair['greats']['epochs']]
        for method in ('greats', 'random'):
            record = pair[method]
            color = colors[method]
            for metric, style, label in [('val_mse', '-', 'validation'),
                                         ('test_mse', '--', 'test (post-hoc)')]:
                bottom.plot(epochs, [r[metric] for r in record['epochs']],
                            marker='o', ms=3.5, lw=1.8, ls=style, color=color,
                            label=f'{method.upper()} {label}')
            selected = record['selected_epoch']
            bottom.scatter([selected], [record['selected_test_mse']], s=75,
                           marker='D', color=color, edgecolors='white',
                           linewidths=0.8, zorder=5)
            bottom.axvline(selected, ls=':', lw=1, color=color, alpha=0.8)
        benefit = (pair['random']['selected_test_mse'] -
                   pair['greats']['selected_test_mse'])
        bottom.set_title('Validation-selected test MSE: '
                         f'GREATS {pair["greats"]["selected_test_mse"]:.4f}, '
                         f'random {pair["random"]["selected_test_mse"]:.4f}\n'
                         f'GREATS benefit vs random: {benefit:+.4f}')
        bottom.set_xlabel('Checkpoint (epoch)')
        bottom.set_ylabel('MSE, train-scaled units')
        bottom.set_xticks(epochs)
        bottom.set_ylim(0, ymax)
        bottom.grid(alpha=0.25)
        bottom.legend(fontsize=8, ncol=2, loc='upper right')
    fig.suptitle('Electricity channel 5: validation position and GREATS vs random selection\n'
                 'One shared random training run; each case selects each method’s checkpoint by validation MSE',
                 fontsize=14, weight='bold')
    out = args.out_dir / 'electricity_ch5_greats_val_comparison.png'
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main():
    args = arguments()
    csv = args.dataset_path / 'electricity.csv'
    if not csv.exists():
        raise SystemExit(f'missing {csv}')
    # Match plot_series.py channel resolution: index 5 among non-date columns.
    header = pd.read_csv(csv, nrows=0).columns.tolist()
    cols = [c for c in header if c != 'date']
    if len(cols) <= 5:
        raise SystemExit(f'electricity has only {len(cols)} channels; need index 5')
    col = cols[5]
    frame = pd.read_csv(csv, usecols=['date', col])
    dates = pd.to_datetime(frame['date']).to_numpy()
    signal = frame[col].to_numpy(dtype=np.float64)
    for name, val_range, _title in CASES:
        b1, b2 = resolve_split_borders(len(signal), args.seq_len, args.pred_len,
                                        TRAIN, val_range, TEST, name='electricity')
        print(f'{name}: train [0,{b2[0]}), val [{b1[1]+args.seq_len},{b2[1]}), '
              f'test [{b1[2]+args.seq_len},{b2[2]})', flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    import shlex
    random_dir = args.out_dir / 'random_shared'
    # train.py reads the validation range only to validate split geometry; it
    # never trains on, guides with, or selects checkpoints using validation.
    random_cmd = train_command(args, random_dir, CASES[0][1], 'random')
    if args.dry_run:
        print(shlex.join(random_cmd), flush=True)
    else:
        run_training(args, random_dir, random_cmd)
    for name, val_range, _title in CASES:
        case_dir = args.out_dir / name
        cmd = train_command(args, case_dir, val_range, 'greats')
        if args.dry_run:
            print(shlex.join(cmd), flush=True)
        else:
            run_training(args, case_dir, cmd)
    if args.dry_run:
        return
    records = []
    random_test_mse = None
    for name, val_range, _title in CASES:
        greats = evaluate_checkpoints(args, args.out_dir / name, val_range,
                                      args.out_dir / name / 'metrics.json')
        random = evaluate_checkpoints(args, random_dir, val_range,
                                      random_dir / f'metrics_{name}.json',
                                      shared_test_mse=random_test_mse)
        random_test_mse = {r['epoch']: r['test_mse'] for r in random['epochs']}
        records.append({'greats': greats, 'random': random})
        benefit = random['selected_test_mse'] - greats['selected_test_mse']
        print(f'{name}: validation-selected GREATS benefit vs random '
              f'= {benefit:+.5f} test MSE', flush=True)
    out = plot_figure(args, dates, signal, records)
    print(f'Figure saved: {out}', flush=True)


if __name__ == '__main__':
    main()
