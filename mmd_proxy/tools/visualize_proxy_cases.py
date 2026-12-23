#!/usr/bin/env python3
"""Plot train/validation/test series for closest and worst outcome proxies to GREATS.

Example (from repository root):
  python mmd_proxy/tools/visualize_proxy_cases.py \
    --results-root results/grid_8x8_proxy --models cats dlinear --seeds 0

No training or checkpoint loading. Cases are ranked by absolute difference of
mean percentage gains over random. Raw loss differences are also recorded.
"""
import argparse
import html
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def local_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERE = Path(__file__).resolve().parent
comparison = local_module('case_comparison', HERE / 'compare_proxy_failures.py')
selectors = comparison._selectors
ROLE_COLORS = {'train': '#4477AA', 'validation': '#EE7733', 'test': '#228833'}


def choose_cases(rows, proxy, n_good, n_bad, include_near_zero=False):
    """Rank magnitude differences only, without the earlier binary success rule."""
    eligible = [r for r in rows if include_near_zero or r['group'] != 'near_zero']
    ordered = sorted(eligible, key=lambda r: (r[f'{proxy}_error_pp'], r['train'], r['val']))
    good = ordered[:n_good]
    used = {(r['train'], r['val']) for r in good}
    bad = sorted((r for r in eligible if (r['train'], r['val']) not in used),
                 key=lambda r: (-r[f'{proxy}_error_pp'], r['train'], r['val']))[:n_bad]
    return [('closest', i, r) for i, r in enumerate(good, 1)] + [
        ('largest_disagreement', i, r) for i, r in enumerate(bad, 1)]


def preview_windows(dataset, count, seq_len, pred_len):
    """Read actual dataset items; never resample or concatenate the raw timeline."""
    n = len(dataset)
    indices = np.arange(min(n, count), dtype=int) * n // min(n, count)
    windows = []
    for index in indices:
        x, y, *_ = dataset[int(index)]
        windows.append(np.concatenate([np.asarray(x), np.asarray(y)[-pred_len:]], axis=0)[:, 0])
    return indices, np.asarray(windows)


def window_location(dataset, index, bundle):
    """Map a budgeted dataset index back to its original series and sample start."""
    if hasattr(dataset, 'indices') and hasattr(dataset, 'dataset'):
        return window_location(dataset.dataset, int(dataset.indices[index]), bundle)
    if hasattr(dataset, 'subsets'):
        part = int(np.searchsorted(dataset.cum, index, side='right'))
        offset = int(dataset.cum[part-1]) if part else 0
        return window_location(dataset.subsets[part], index-offset, bundle)
    if hasattr(dataset, '_locate'):
        span, local = dataset._locate(index)
        return window_location(span, int(local), bundle)
    start = int(dataset.read_from + index)
    source = next((f"{name}:{ser['col']}" for (name, _), ser in bundle._series.items()
                   if np.shares_memory(dataset.data_x, ser['values'])), None)
    return {'source': source, 'start': start, 'forecast_start': start+bundle.seq_len,
            'end_exclusive': start+bundle.seq_len+bundle.pred_len,
            'block_span': list(dataset.span)}


def build_case_bundle(row, args):
    # Use the SAME Config and Bundle as training. No independently reimplemented
    # budget sampling, normalization, or block/window boundary logic.
    if str(HERE.parent) not in sys.path:
        sys.path.insert(0, str(HERE.parent))
    from mmdproxy.config import Config
    from mmdproxy.data import build_bundle
    cfg = raw_config(row)
    if args.data_path:
        cfg.setdefault('data', {})['path'] = str(args.data_path)
    return build_bundle(Config(cfg))


def raw_config(row):
    source = Path(row['source'])
    doc = json.loads(source.read_text())
    cfg = doc.get('config')
    if not cfg:
        cfg = json.loads(source.with_name('results.json').read_text())['config']
    return cfg


def covered_signal(dataset, bundle):
    """Union of time points covered by actual windows; overlapping points drawn once."""
    by_source = {}
    for index in range(len(dataset)):
        loc = window_location(dataset, index, bundle)
        by_source.setdefault(loc['source'], []).append((loc['start'], loc['end_exclusive']))
    result = []
    for source, intervals in by_source.items():
        merged = []
        for a, b in sorted(intervals):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        ser = next(ser for (name, _), ser in bundle._series.items() if f"{name}:{ser['col']}" == source)
        for a, b in merged:
            result.append({'source': source, 'start': a, 'end_exclusive': b,
                           'values': ser['values'][a:b, 0]})
    return result


def draw_case(row, proxy, kind, rank, args, cache):
    source = row['source']
    if source not in cache:
        cache.clear()
        cache[source] = build_case_bundle(row, args)
    bundle = cache[source]
    datasets = {'train': bundle.train, 'validation': bundle.val, 'test': bundle.test}
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), layout='constrained')
    arm = comparison.PROXIES[proxy]
    fig.suptitle(f"{row['model']} / {proxy} / {kind.replace('_', ' ')} #{rank} — "
                 f"difference from GREATS: {row[f'{proxy}_error_pp']:.2f} pp\n"
                 f"GREATS gain {row['greats_gain_pct']:+.2f}%  |  {proxy} gain {row[f'{arm}_gain_pct']:+.2f}%", fontsize=12)
    metadata = []
    for ax, (role, ds) in zip(axes, datasets.items()):
        segments = covered_signal(ds, bundle)
        sources = list(dict.fromkeys(s['source'] for s in segments))
        for name in sources:
            parts = [s for s in segments if s['source'] == name]
            origin = min(s['start'] for s in parts)
            for i, part in enumerate(parts):
                x = np.arange(part['start']-origin, part['end_exclusive']-origin)
                ax.plot(x, part['values'], color=ROLE_COLORS[role] if len(sources) == 1 else f'C{sources.index(name)%10}',
                        lw=.65, label=name if i == 0 else None)
        ax.set_title(f"{role.capitalize()} — {', '.join(sources)} — {len(ds):,} windows", loc='left', fontsize=10)
        ax.set(xlabel='Time step within this split', ylabel='Value (training scale)')
        ax.grid(alpha=.2)
        if len(sources) > 1:
            ax.legend(fontsize=8)
        metadata.append({'role': role, 'n_windows': len(ds),
                         'n_covered_time_points': sum(len(s['values']) for s in segments),
                         'covered_spans': [{k: v for k, v in s.items() if k != 'values'} for s in segments]})
    destination = args.output_dir / row['model'] / proxy
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f'{kind}_{rank:02d}.png'
    fig.savefig(path, dpi=args.dpi)
    plt.close(fig)
    return path, {'dataset_meta': bundle.meta(), 'signals': metadata}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-root', type=Path, required=True)
    p.add_argument('--models', nargs='+', default=['cats', 'dlinear'])
    p.add_argument('--seeds', nargs='+', type=int)
    p.add_argument('--min-seeds', type=int, default=1)
    p.add_argument('--summary', choices=['selected', 'last'], default='selected')
    p.add_argument('--metric', default='mse')
    p.add_argument('--data-path', type=Path, help='Override raw CSV directory; relative to working directory')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--n-good', type=int, default=3)
    p.add_argument('--n-bad', type=int, default=3)
    p.add_argument('--include-near-zero', action='store_true')
    p.add_argument('--dpi', type=int, default=140)
    args = p.parse_args()
    if args.n_good < 0 or args.n_bad < 0 or args.n_good+args.n_bad == 0 or args.min_seeds < 1:
        p.error('require positive min-seeds, nonnegative case counts with a positive sum')
    args.models = list(dict.fromkeys(args.models))
    args.results_root = args.results_root.resolve()
    if not args.results_root.is_dir():
        p.error(f'no results root: {args.results_root}')
    args.output_dir = (args.output_dir or args.results_root / '_sweep' / 'visual_cases').resolve()
    if args.data_path:
        args.data_path = args.data_path.resolve()
    # Reuse exactly the matched-seed gain calculation from the joint comparison.
    args.tolerance_pp, args.zero_pct, args.tie_pp = 1., .5, .1
    rows, _, missing = comparison.read_results(args)
    if not rows:
        p.error('no comparable results with random, GREATS, Wasserstein, and MMD on common seeds')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest, windows, sections, cache = [], [], [], {}
    for model in args.models:
        rr = [r for r in rows if r['model'] == model]
        for proxy in comparison.PROXIES:
            chosen = choose_cases(rr, proxy, args.n_good, args.n_bad, args.include_near_zero)
            print(f'{model}/{proxy}: {len(chosen)} cases', flush=True)
            parts = [f'<h2>{html.escape(model)} / {proxy}</h2>']
            for kind, rank, row in chosen:
                path, details = draw_case(row, proxy, kind, rank, args, cache)
                rel = path.relative_to(args.output_dir).as_posix()
                manifest.append(dict(row, proxy=proxy, selection=kind, rank=rank,
                                     ranking_error_pp=row[f'{proxy}_error_pp'],
                                     raw_loss_difference=abs(row[f'{comparison.PROXIES[proxy]}_loss']-row['greats_loss']),
                                     figure=rel))
                windows.append({'figure': rel, **details})
                parts.append(f'<h3>{kind.replace("_", " ")} #{rank}: {row[f"{proxy}_error_pp"]:.2f} pp</h3>'
                             f'<p>{html.escape(row["train"])} → {html.escape(row["val"])}</p>'
                             f'<a href="{rel}"><img loading="lazy" src="{rel}" alt="Train, validation, test signals"></a>')
            sections.append('\n'.join(parts))
    comparison.write_csv(args.output_dir / 'cases.csv', manifest)
    comparison.write_csv(args.output_dir / 'missing.csv', missing)
    metadata = {'ranking': 'absolute difference of mean matched-seed gains over random (percentage points)',
                'near_zero_excluded': not args.include_near_zero, 'near_zero_pct': args.zero_pct,
                'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'cases': windows, 'missing': missing,
                'notes': ['Post-hoc visualization of stored test outcomes; no retraining.',
                          'Exact Config/Bundle reconstruct budget sampling, scaling, held-out blocks, and context behavior.',
                          'Closest/largest disagreement are relative ranks, not threshold-based success labels.',
                          'Line plots show the union of time points covered by actual dataset windows, with overlaps drawn once.',
                          'Excluded gaps remain disconnected; no arbitrary window preview or display cap is applied.',
                          'Train is the budgeted candidate corpus, before per-arm online/offline selection.',
                          'Validation/test are not length-capped by data.budget; actual split counts appear in every figure.',
                          'Near-zero means all three mean gains lie within +/-0.5 percent.',
                          'A proxy can outperform GREATS and still be far from GREATS.',
                          'One seed cannot establish stability.']}
    (args.output_dir / 'manifest.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')
    (args.output_dir / 'index.html').write_text(
        '<!doctype html><html><meta charset="utf-8"><title>Proxy case gallery</title>'
        '<style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:0 20px}img{width:100%}h2{margin-top:70px}p{line-height:1.6}</style>'
        '<h1>Closest and largest disagreements with GREATS</h1>'
        '<p>One case = a training source / validation target pair. Ranked by absolute difference of percentage gains over random. '
        'Near-zero cases are excluded by default. Each figure shows three simple time-series curves for train, validation, and test in model units, '
        'with the training budget, scaling, and block boundaries preserved. No model forecasts are plotted.</p>' + '\n'.join(sections) + '</html>')
    print(f'{len(manifest)} figures; {len(missing)} missing/incomplete entries. Open {args.output_dir / "index.html"}')


if __name__ == '__main__':
    main()
