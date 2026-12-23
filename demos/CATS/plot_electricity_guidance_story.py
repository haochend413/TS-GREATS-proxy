#!/usr/bin/env python3
"""Render the electricity guiding-set comparison from saved results, without training.

    .venv/bin/python demos/CATS/plot_electricity_guidance_story.py

The figure follows one series -> shared train/test -> two guides -> outcomes.
Only the data views are smoothed; checkpoint losses are read verbatim from
metrics.json. Outputs include PNG, PDF, SVG, and a numerical source record.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / 'results/electricity_ch5_greats_val_comparison'
CASES = ('val_55_65', 'val_67_77')
INK = '#171717'
GRID = '#DEDEDE'
TRAIN = '#34495E'
TEST = '#49326A'
RANDOM = '#171717'
COLORS = ('#00594F', '#8C2D25')


def read_json(path):
    return json.loads(path.read_text())


def selected(record):
    """Reconstruct the validation-selected result and check the saved summary."""
    row = min(record['epochs'], key=lambda r: r['val_mse'])
    if row['epoch'] != record['selected_epoch'] or not np.isclose(
            row['test_mse'], record['selected_test_mse'], atol=1e-10, rtol=0):
        raise ValueError('Saved selection summary disagrees with epoch metrics')
    return row


def load_results(results_dir, dataset_path):
    baseline_cfg = read_json(results_dir / 'random_shared/config.json')
    cases = []
    # These quantities must be common for one shared baseline to be meaningful.
    common_keys = ('data', 'channels', 'train_range', 'test_range', 'seq_len',
                   'label_len', 'pred_len', 'batch_size', 'learning_rate',
                   'train_epochs', 'seed', 'd_model', 'd_ff', 'n_heads',
                   'd_layers', 'patch_len', 'stride', 'dropout', 'downsample')
    for key, color in zip(CASES, COLORS):
        cfg = read_json(results_dir / key / 'config.json')
        for field in common_keys:
            if cfg[field] != baseline_cfg[field]:
                raise ValueError(f'{key}: {field} differs from the shared baseline')
        if (cfg['selection_ratio'] != baseline_cfg['select_ratio'] or
                cfg['greats_start_step'] != baseline_cfg['select_start_step']):
            raise ValueError(f'{key}: selection budget/warmup differs from baseline')
        greats = read_json(results_dir / key / 'metrics.json')
        random = read_json(results_dir / 'random_shared' / f'metrics_{key}.json')
        for record in (greats, random):
            if record['val_range'] != cfg['val_range']:
                raise ValueError(f'{key}: validation range differs between config and metrics')
        g, r = selected(greats), selected(random)
        cases.append(dict(key=key, color=color, cfg=cfg, greats=greats, random=random,
                          g_selected=g, r_selected=r,
                          benefit=r['test_mse'] - g['test_mse'],
                          relative_benefit=100 * (r['test_mse'] - g['test_mse']) /
                          r['test_mse']))
    if [(r['epoch'], r['test_mse']) for r in cases[0]['random']['epochs']] != [
            (r['epoch'], r['test_mse']) for r in cases[1]['random']['epochs']]:
        raise ValueError('The two random records do not share one test trajectory')
    if baseline_cfg['data'] != ['electricity'] or baseline_cfg['channels'] != [5]:
        raise ValueError('This figure is for electricity channel index 5')
    csv = dataset_path / 'electricity.csv'
    columns = [c for c in pd.read_csv(csv, nrows=0).columns if c != 'date']
    frame = pd.read_csv(csv, usecols=['date', columns[5]])
    values = frame[columns[5]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('The series contains non-finite observations')
    return baseline_cfg, cases, frame['date'], values


def bounds(span, n):
    # Same fractional-boundary convention as data_provider.resolve_split_borders.
    return tuple(round(float(x) * n) for x in span)


def percent_span(span):
    return f'{100 * span[0]:g}–{100 * span[1]:g}%'


def smooth(values, hours=168):
    # Smooth each extracted span independently: no observations from a gap or
    # adjacent split enter the overlaid guide/test trends. Endpoints use partial
    # windows, with at least half a week's observations.
    return pd.Series(values).rolling(hours, center=True,
                                    min_periods=hours // 2).mean().to_numpy()


def style_axis(ax):
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(0.8)
    ax.tick_params(labelsize=9, colors=INK, length=3, width=0.8)
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def arrow(fig, start, end, color):
    fig.add_artist(FancyArrowPatch(
        start, end, transform=fig.transFigure,
        connectionstyle='arc3,rad=0', arrowstyle='-|>', mutation_scale=12,
        lw=1.4, color=color, zorder=-1))


def render(results_dir, dataset_path, output_stem, dpi=220, outcome_view='curves'):
    cfg, cases, dates, values = load_results(results_dir, dataset_path)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'text.color': INK, 'axes.labelcolor': INK,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42,
                         'lines.solid_capstyle': 'butt'})
    fig = plt.figure(figsize=(11.6, 7.4), facecolor='white')
    timeline = fig.add_axes([.075, .805, .90, .185])
    position = np.linspace(0, 100, len(values))
    trend = smooth(values)
    timeline.plot(position, values, color='#999999', lw=.25, rasterized=True)
    timeline.plot(position, trend, color=INK, lw=1.2)
    spans = [(cfg['train_range'], TRAIN, 'Train'),
             (cases[0]['cfg']['val_range'], COLORS[0], 'Guide A'),
             (cases[1]['cfg']['val_range'], COLORS[1], 'Guide B'),
             (cfg['test_range'], TEST, 'Test')]
    for span, color, _name in spans:
        a, b = bounds(span, len(values))
        timeline.plot(position[a:b], trend[a:b], color=color, lw=1.5)
    timeline.set_xlim(0, 100)
    timeline.set_ylim(-60, max(values) * 1.04)
    timeline.set_xticks([0, 20, 40, 60, 80, 100],
                        ['0%', '20%', '40%', '60%', '80%', '100%'])
    timeline.set_yticks([0, 1000, 2000])
    timeline.set_ylabel('Value', fontsize=10)
    style_axis(timeline)
    timeline.legend(handles=[Line2D([0], [0], color='#999999', lw=1, label='Hourly'),
                             Line2D([0], [0], color=INK, lw=1.5, label='7-day mean')],
                    loc='upper center', ncol=2, fontsize=8.5, frameon=False)
    rail = fig.add_axes([.075, .716, .90, .045])
    rail.set_xlim(0, 1)
    rail.set_ylim(0, 1)
    rail.axis('off')
    for span, color, name in spans:
        rail.add_patch(Rectangle((span[0], 0), span[1] - span[0], 1,
                                 facecolor=color, lw=0))
        rail.text(np.mean(span), .5, f'{name}\n{percent_span(span)}',
                  ha='center', va='center', color='white', fontsize=8.5)

    ta, tb = bounds(cfg['test_range'], len(values))
    test_trend = smooth(values[ta:tb])
    trends = [test_trend]
    for case in cases:
        a, b = bounds(case['cfg']['val_range'], len(values))
        guide_values = values[a:b]
        case['guide_trend'] = smooth(guide_values)
        case['guide_change'] = float(guide_values[-168:].mean() - guide_values[:168].mean())
        case['indices'] = (a, b)
        trends.append(case['guide_trend'])
    low = np.floor(min(np.nanmin(t) for t in trends) / 100) * 100
    high = np.ceil(max(np.nanmax(t) for t in trends) / 100) * 100
    all_test_mse = [row['test_mse'] for c in cases for method in ('greats', 'random')
                    for row in c[method]['epochs']]
    loss_low = np.floor(min(all_test_mse) / .005) * .005 - .002
    loss_high = np.ceil(max(all_test_mse) / .005) * .005 + .002

    for j, case in enumerate(cases):
        left = .075 + j * .50
        color = case['color']
        span = case['cfg']['val_range']
        letter = 'AB'[j]
        arrow(fig, (.075 + .90 * np.mean(span), .713),
              (left + .20, .665), color)
        ax = fig.add_axes([left, .420, .40, .235])
        ax.plot(np.linspace(0, 100, len(case['guide_trend'])), case['guide_trend'],
                color=color, lw=1.9, label=f'Guide {letter}')
        ax.plot(np.linspace(0, 100, len(test_trend)), test_trend,
                color=TEST, lw=1.8, ls=(0, (4, 2)), label='Test')
        ax.set_xlim(0, 100)
        ax.set_ylim(low, high)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylabel('7-day mean', fontsize=10)
        ax.set_xlabel('Span position (%)', fontsize=10)
        style_axis(ax)
        ax.legend(loc='upper left' if j == 0 else 'upper right',
                  ncol=2, fontsize=9, frameon=False)
        arrow(fig, (left + .20, .355), (left + .20, .325), color)

        ax = fig.add_axes([left, .080, .40, .235])
        for method, method_color, ls in [('random', RANDOM, '--'), ('greats', color, '-')]:
            rows = case[method]['epochs']
            ax.plot([row['epoch'] for row in rows], [row['test_mse'] for row in rows],
                    color=method_color, lw=1.8, ls=ls,
                    marker='s' if method == 'random' else 'o', ms=3.5,
                    markerfacecolor='white' if method == 'random' else method_color,
                    label='Random' if method == 'random' else 'GREATS')
        ax.set_ylim(loss_low, loss_high)
        ax.set_xlim(.7, cfg['train_epochs'] + .3)
        ax.set_xticks(np.arange(1, cfg['train_epochs'] + 1))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.set_ylabel('Test MSE', fontsize=10)
        ax.set_xlabel('Epoch', fontsize=10)
        style_axis(ax)
        ax.legend(loc='upper right', ncol=2, fontsize=9, frameon=False)

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf', 'svg'):
        path = output_stem.with_suffix('.' + extension)
        fig.savefig(path, dpi=dpi, facecolor='white')
        print(f'Saved {path}')
    plt.close(fig)
    source = {'results_dir': str(results_dir), 'data_csv': str(dataset_path / 'electricity.csv'),
              'outcome_view': outcome_view,
              'train_range': cfg['train_range'], 'test_range': cfg['test_range'],
              'train_indices': bounds(cfg['train_range'], len(values)), 'test_indices': (ta, tb),
              'series_dates': [dates.iloc[0], dates.iloc[-1]],
              'smoothing': '168-hour centered mean; at least 84 observations; per span',
              'cases': [{k: c[k] for k in ('key', 'indices', 'benefit', 'relative_benefit',
                                          'g_selected', 'r_selected', 'guide_change')}
                        for c in cases]}
    output_stem.with_suffix('.json').write_text(json.dumps(source, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=DEFAULT_RESULTS)
    parser.add_argument('--dataset-path', type=Path, default=ROOT / 'demos/local_data')
    parser.add_argument('--output-stem', type=Path, default=None,
                        help='Output path without extension (PNG, PDF, SVG are all saved).')
    parser.add_argument('--dpi', type=int, default=220)
    parser.add_argument('--outcome-view', choices=('curves',), default='curves',
                        help='Show test loss across every saved epoch (default).')
    args = parser.parse_args()
    output = args.output_stem or args.results_dir / 'electricity_ch5_guidance_story'
    render(args.results_dir.resolve(), args.dataset_path.resolve(), output.resolve(),
           args.dpi, args.outcome_view)


if __name__ == '__main__':
    main()
