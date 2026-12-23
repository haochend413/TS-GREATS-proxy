#!/usr/bin/env python3
"""Compare Wasserstein and MMD as outcome proxies for GREATS, without training.

Run from any directory; --results-root is the sweep's results root, not figures/.
Requires numpy, scipy, matplotlib. Reads stored test outcomes only (post hoc).
"""
import argparse
import csv
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

# Import the pure selector helpers without mmdproxy.__init__, which loads torch.
_spec = importlib.util.spec_from_file_location(
    'proxy_selector_spec', Path(__file__).resolve().parents[1] / 'mmdproxy' / 'spec.py')
_selectors = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_selectors)
parse_sel, parse_train = _selectors.parse_sel, _selectors.parse_train
sel_name, train_name = _selectors.sel_name, _selectors.train_name

ARMS = ('random', 'greats', 'wasserstein_val', 'mmd_val')
PROXIES = {'wasserstein': 'wasserstein_val', 'mmd': 'mmd_val'}
GROUPS = ['both_good', 'wasserstein_only', 'mmd_only', 'both_poor', 'near_zero']
COLORS = ['#66c2a5', '#3288bd', '#fdae61', '#d53e4f', '#cccccc']
GROUP_LABELS = {'both_good': 'Both succeed', 'wasserstein_only': 'Only Wasserstein succeeds',
                'mmd_only': 'Only MMD succeeds', 'both_poor': 'Both fail',
                'near_zero': 'All gains near zero (set aside)'}


def set_overlap(left, right, universe):
    """Exact set sizes, with an undefined Jaccard for two empty sets."""
    union = left | right
    return {'n_compared': len(universe), 'left_count': len(left), 'right_count': len(right),
            'both': len(left & right), 'left_only': len(left - right),
            'right_only': len(right - left), 'neither': len(universe - union),
            'jaccard': len(left & right) / len(union) if union else None}


def md_table(rows):
    lines = ['| Sample | Training source | Validation target | GREATS gain | W gain | MMD gain | W error | MMD error |',
             '|---|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        escape = lambda x: str(x).replace('|', '\\|').replace('\n', ' ')
        lines.append('| ' + ' | '.join([
            r['sample_id'], escape(r['train']), escape(r['val']),
            f"{r['greats_gain_pct']:+.2f}%", f"{r['wasserstein_val_gain_pct']:+.2f}%",
            f"{r['mmd_val_gain_pct']:+.2f}%", f"{r['wasserstein_error_pp']:.2f} pp",
            f"{r['mmd_error_pp']:.2f} pp"]) + ' |')
    return lines


def write_overlap_report(rows, out, args):
    """List the actual cases, not only aggregate errors."""
    lines = ['# Where each proxy succeeds and fails', '',
             'One sample here is one **training-source / validation-target pair**, '
             'not an individual time window. Success means matching the GREATS outcome.', '',
             f'Success requires the same direction as GREATS and gain error ≤ {args.tolerance_pp:g} '
             f'percentage points. Gains within ±{args.zero_pct:g}% are neutral. '
             'Cases where all three gains are neutral are listed separately and excluded from overlaps.', '',
             'Positive gain means lower test loss than random selection. '
             'Matching GREATS when GREATS hurts still counts as successful prediction. '
             'A proxy that beats GREATS substantially can count as a prediction failure.', '',
             'These are descriptive labels. With one seed, stability cannot be assessed. '
             'See cells.csv for seed variation and paired_seeds.csv for individual runs.', '']
    overlaps = []
    for model in args.models:
        rr = [r for r in rows if r['model'] == model]
        if not rr:
            continue
        active = [r for r in rr if r['group'] != 'near_zero']
        universe = {r['sample_id'] for r in active}
        w = {r['sample_id'] for r in active if r['wasserstein_good']}
        m = {r['sample_id'] for r in active if r['mmd_good']}
        lines += [f'## {model}', '', f'{len(rr)} comparable samples; {len(rr)-len(active)} near-zero samples set aside.', '',
                  '| Category | Count |', '|---|---:|']
        for group in GROUPS:
            count = sum(r['group'] == group for r in rr)
            lines.append(f'| {GROUP_LABELS[group]} | {count} |')
        lines += ['', 'Overlap uses intersection / union (Jaccard); 100% means identical nonempty sets.', '']
        print(f'\n{model}: success/failure sets ({len(active)} non-neutral samples)')
        for label, left, right in [('success', w, m), ('failure', universe-w, universe-m)]:
            stats = set_overlap(left, right, universe)
            overlaps.append(dict(model=model, kind=label, left='wasserstein', right='mmd', **stats))
            j = 'undefined (both sets empty)' if stats['jaccard'] is None else f"{100*stats['jaccard']:.1f}%"
            lines.append(f"- **{label.capitalize()} overlap:** W={len(left)}, MMD={len(right)}, "
                         f"shared={stats['both']}; Jaccard={j}.")
            print(f"  {label}: W={len(left)}, MMD={len(right)}, shared={stats['both']}; overlap={j}")
        lines += ['', '### Actual samples', '']
        for group in GROUPS:
            cases = sorted([r for r in rr if r['group'] == group],
                           key=lambda r: max(r['wasserstein_error_pp'], r['mmd_error_pp']), reverse=True)
            write_csv(out / f'{model}_{group}.csv', cases)
            lines += [f'#### {GROUP_LABELS[group]} ({len(cases)})', '']
            lines += md_table(cases) if cases else ['None.']
            lines.append('')
        # Explicit 2x2 overlap counts, independent of the grid's row ordering.
        counts = np.array([[len(w & m), len(w - m)],
                           [len(m - w), len(universe - (w | m))]])
        fig, ax = plt.subplots(figsize=(6, 5), layout='constrained')
        ax.imshow(counts, cmap='Blues', vmin=0, vmax=max(int(counts.max()), 1))
        for i, j in itertools.product(range(2), repeat=2):
            ax.text(j, i, str(counts[i, j]), ha='center', va='center', fontsize=24,
                    color='white' if counts[i, j] > counts.max()*.5 else 'black')
        ax.set_xticks([0, 1], ['MMD succeeds', 'MMD fails'])
        ax.set_yticks([0, 1], ['W succeeds', 'W fails'])
        ax.set_title(f'{model}: which samples overlap?\n{len(active)} compared; {len(rr)-len(active)} near-zero set aside')
        fig.savefig(out / f'{model}_overlap.png', dpi=args.dpi)
        plt.close(fig)
    lines += ['## Do the same samples succeed across models?', '',
              'Compare only matching source/validation pairs with identical seed sets, '
              'excluding cases marked near-zero in either model.', '']
    for a, b in itertools.combinations(args.models, 2):
        aa = {(r['train'], r['val']): r for r in rows if r['model'] == a}
        bb = {(r['train'], r['val']): r for r in rows if r['model'] == b}
        universe = {k for k in aa.keys() & bb.keys()
                    if aa[k]['group'] != 'near_zero' and bb[k]['group'] != 'near_zero'
                    and aa[k]['seeds'] == bb[k]['seeds']}
        for proxy in PROXIES:
            for kind, good in [('success', True), ('failure', False)]:
                left = {k for k in universe if aa[k][f'{proxy}_good'] == good}
                right = {k for k in universe if bb[k][f'{proxy}_good'] == good}
                stats = set_overlap(left, right, universe)
                overlaps.append(dict(model=proxy, kind=f'cross_model_{kind}', left=a, right=b, **stats))
                j = 'undefined' if stats['jaccard'] is None else f"{100*stats['jaccard']:.1f}%"
                lines += [f"- {proxy}, {kind}: {a}={len(left)}, {b}={len(right)}, "
                          f"shared={stats['both']}/{len(universe)} compared; Jaccard={j}."]
    write_csv(out / 'overlap.csv', overlaps)
    (out / 'report.md').write_text('\n'.join(lines) + '\n')


def write_csv(path, rows):
    if not rows:
        path.write_text('')
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def correlation(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def sd(x):
    return float(np.std(x, ddof=1)) if len(x) > 1 else None


def direction(x, tolerance):
    return int(x > tolerance) - int(x < -tolerance)


def read_results(args):
    """Keep the exact same seed intersection across all four arms per cell."""
    rows, paired, missing = [], {}, []
    artifact = 'results.json' if args.summary == 'selected' else 'results_last.json'
    key = f'{args.summary}_test_{args.metric}'
    tests = set()
    seen = set()
    for model in args.models:
        paths = sorted(args.results_root.glob(f'*/{model}/{artifact}'))
        if not paths:
            missing.append({'model': model, 'reason': f'no */{model}/{artifact}'})
        for path in paths:
            doc = json.loads(path.read_text())
            # last_eval artifacts may omit config; original training file has it.
            cfg = doc.get('config')
            if not cfg and artifact != 'results.json':
                original = path.with_name('results.json')
                cfg = json.loads(original.read_text()).get('config') if original.exists() else None
            if not cfg:
                raise ValueError(f'{path}: missing config metadata')
            study = cfg['study']
            tn = train_name(parse_train(study['train']))
            vn = sel_name(parse_sel(study['val'], 'val'))
            test = sel_name(parse_sel(study['test'], 'test'))
            identity = (model, tn, vn)
            if identity in seen:
                raise ValueError(f'duplicate train/val cell for {model}: {tn} | {vn}')
            seen.add(identity)
            values = {a: {} for a in ARMS}
            for run in doc.get('runs', []):
                a, s = run.get('arm'), int(run.get('seed', 0))
                v = (run.get('summary') or {}).get(key)
                if a in values and v is not None and np.isfinite(v):
                    if s in values[a]:
                        raise ValueError(f'{path}: duplicate {a} seed {s}')
                    values[a][s] = float(v)
            seeds = sorted(set.intersection(*(set(values[a]) for a in ARMS)))
            if args.seeds is not None:
                seeds = sorted(set(seeds) & set(args.seeds))
            if len(seeds) < args.min_seeds:
                missing.append({'model': model, 'train': tn, 'val': vn,
                                'path': str(path), 'reason': f'only {len(seeds)} common finite seeds',
                                'available_seeds': json.dumps({a: sorted(v) for a, v in values.items()})})
                continue
            b = np.array([values['random'][s] for s in seeds])
            if np.any(b <= 0):
                raise ValueError(f'{path}: positive random loss required for percent gains')
            losses = {a: np.array([values[a][s] for s in seeds]) for a in ARMS}
            gains = {a: 100 * (b - losses[a]) / b for a in ARMS[1:]}
            row = {'model': model, 'train': tn, 'val': vn, 'test': test,
                   'n_seeds': len(seeds), 'seeds': ' '.join(map(str, seeds)),
                   'source': str(path)}
            for a in ARMS:
                row[f'{a}_loss'] = float(losses[a].mean())
            for a, g in gains.items():
                row[f'{a}_gain_pct'] = float(g.mean())
                row[f'{a}_gain_sd_pct'] = sd(g)
            target = row['greats_gain_pct']
            for p, a in PROXIES.items():
                d = gains[a] - gains['greats']
                error = abs(float(d.mean()))
                same = direction(row[f'{a}_gain_pct'], args.zero_pct) == direction(target, args.zero_pct)
                # "Good" requires matching direction plus small magnitude error.
                row[f'{p}_error_pp'] = error
                row[f'{p}_seed_mae_pp'] = float(np.abs(d).mean())
                row[f'{p}_bias_pp'] = float(d.mean())
                row[f'{p}_difference_sd_pp'] = sd(d)
                row[f'{p}_direction_match'] = same
                row[f'{p}_good'] = same and error <= args.tolerance_pp
                row[f'{p}_fraction_seeds_good'] = float(np.mean([
                    abs(x - y) <= args.tolerance_pp and direction(x, args.zero_pct) == direction(y, args.zero_pct)
                    for x, y in zip(gains[a], gains['greats'])]))
            near = all(abs(row[f'{a}_gain_pct']) <= args.zero_pct for a in ARMS[1:])
            w, m = row['wasserstein_good'], row['mmd_good']
            row['group'] = ('near_zero' if near else 'both_good' if w and m else
                            'wasserstein_only' if w else 'mmd_only' if m else 'both_poor')
            row['error_difference_pp'] = row['wasserstein_error_pp'] - row['mmd_error_pp']
            row['winner'] = ('tie' if abs(row['error_difference_pp']) <= args.tie_pp else
                             'wasserstein' if row['error_difference_pp'] < 0 else 'mmd')
            rows.append(row)
            paired[identity] = {'losses': losses, 'seeds': seeds}
            tests.add(test)
    if len(tests) > 1:
        raise ValueError(f'results contain multiple test targets: {sorted(tests)}; analyze each sweep separately')
    return rows, paired, missing


def summarize(rows, paired, label):
    out = {'subset': label, 'n_cells': len(rows)}
    target = [r['greats_gain_pct'] for r in rows]
    for p, a in PROXIES.items():
        out[f'{p}_mae_pp'] = float(np.mean([r[f'{p}_error_pp'] for r in rows]))
        out[f'{p}_direction_accuracy'] = float(np.mean([r[f'{p}_direction_match'] for r in rows]))
        out[f'{p}_spearman'] = correlation(target, [r[f'{a}_gain_pct'] for r in rows])
        # Split both arm and baseline runs across disjoint seed sets, then swap.
        # This removes shared-run noise, at the cost of fewer seeds per estimate.
        for swap in (0, 1):
            x, y = [], []
            for r in rows:
                item = paired[(r['model'], r['train'], r['val'])]
                ls, n = item['losses'], len(item['seeds'])
                A, B = np.arange(swap, n, 2), np.arange(1 - swap, n, 2)
                if not len(A) or not len(B):
                    continue
                x.append(float(np.mean(100 * (ls['random'][A] - ls['greats'][A]) / ls['random'][A])))
                y.append(float(np.mean(100 * (ls['random'][B] - ls[a][B]) / ls['random'][B])))
            out[f'{p}_split_spearman_{swap}'] = correlation(x, y)
            out[f'{p}_split_n_{swap}'] = len(x)
    for group in GROUPS:
        out[group] = sum(r['group'] == group for r in rows)
    return out


def plot_model(rows, out, model, dpi):
    trains = list(dict.fromkeys(r['train'] for r in rows))
    vals = list(dict.fromkeys(r['val'] for r in rows))
    shape = (len(trains), len(vals))
    diff, groups = np.full(shape, np.nan), np.full(shape, np.nan)
    for r in rows:
        i, j = trains.index(r['train']), vals.index(r['val'])
        diff[i, j] = r['error_difference_pp']
        groups[i, j] = GROUPS.index(r['group'])
    fig, axes = plt.subplots(1, 2, figsize=(max(13, len(vals) * 1.3), max(6, len(trains) * .6)), layout='constrained')
    lim = max(float(np.nanmax(np.abs(diff))), .01)
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#eeeeee')
    im = axes[0].imshow(diff, cmap=cmap, vmin=-lim, vmax=lim, aspect='auto')
    fig.colorbar(im, ax=axes[0], label='Wasserstein error − MMD error (percentage points)')
    axes[0].set_title('Blue: Wasserstein closer; red: MMD closer')
    cm = ListedColormap(COLORS)
    cm.set_bad('#eeeeee')
    im = axes[1].imshow(groups, cmap=cm, norm=BoundaryNorm(np.arange(-.5, 5.5), 5), aspect='auto')
    cb = fig.colorbar(im, ax=axes[1], ticks=range(5))
    cb.ax.set_yticklabels(GROUPS)
    axes[1].set_title('Good = direction match + magnitude within tolerance')
    for ax in axes:
        ax.set_xticks(range(len(vals)), vals, rotation=65, ha='right', fontsize=8)
        ax.set_yticks(range(len(trains)), trains, fontsize=8)
        ax.set_xlabel('Validation target')
        ax.set_ylabel('Training source')
    fig.suptitle(f'{model}: matched-seed proxy agreement; gray holes = missing')
    fig.savefig(out / f'{model}_heatmaps.png', dpi=dpi)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout='constrained')
    for ax, (p, a) in zip(axes, PROXIES.items()):
        x = np.array([r['greats_gain_pct'] for r in rows])
        y = np.array([r[f'{a}_gain_pct'] for r in rows])
        xs = np.array([r['greats_gain_sd_pct'] or 0 for r in rows])
        ys = np.array([r[f'{a}_gain_sd_pct'] or 0 for r in rows])
        ax.errorbar(x, y, xerr=xs, yerr=ys, fmt='none', ecolor='#aaaaaa', alpha=.3, lw=.6)
        ax.scatter(x, y, c=[COLORS[GROUPS.index(r['group'])] for r in rows], s=28)
        lo, hi = min(x.min(), y.min(), 0), max(x.max(), y.max(), 0)
        pad = max((hi - lo) * .05, .1)
        ax.plot([lo-pad, hi+pad], [lo-pad, hi+pad], '--', c='black', lw=.8)
        ax.axhline(0, color='gray', lw=.6)
        ax.axvline(0, color='gray', lw=.6)
        ax.set(xlabel='GREATS gain over random (%)', ylabel=f'{p} gain over random (%)',
               title=f'{p}; Spearman={correlation(x, y)}', xlim=(lo-pad, hi+pad), ylim=(lo-pad, hi+pad))
    fig.suptitle(f'{model}: gains (positive = improvement); bars = seed SD, not confidence intervals')
    fig.savefig(out / f'{model}_agreement.png', dpi=dpi)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-root', type=Path, required=True, help='Root containing <cell>/<model>/results.json')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--models', nargs='+', default=['cats', 'dlinear'])
    p.add_argument('--summary', choices=['selected', 'last'], default='selected')
    p.add_argument('--metric', default='mse', help='Loss metric; lower must be better')
    p.add_argument('--seeds', type=int, nargs='+')
    p.add_argument('--min-seeds', type=int, default=1)
    p.add_argument('--tolerance-pp', type=float, default=1., help='Maximum gain error for good agreement; percentage points')
    p.add_argument('--zero-pct', type=float, default=.5, help='Gains inside ± this percent count as neutral')
    p.add_argument('--tie-pp', type=float, default=.1)
    p.add_argument('--examples', type=int, default=3, help='Representative cells per group per model')
    p.add_argument('--dpi', type=int, default=160)
    args = p.parse_args()
    if args.min_seeds < 1 or args.examples < 0 or min(args.tolerance_pp, args.zero_pct, args.tie_pp) < 0:
        p.error('min-seeds must be positive; thresholds and examples must be nonnegative')
    args.models = list(dict.fromkeys(args.models))
    args.results_root = args.results_root.resolve()
    if not args.results_root.is_dir():
        p.error(f'no results directory: {args.results_root}')
    out = (args.output_dir or args.results_root / '_sweep' / 'proxy_comparison').resolve()
    rows, paired, missing = read_results(args)
    if not rows:
        p.error('no cells with all four arms on common seeds; check results root, models, metric, and summary')
    out.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        for i, row in enumerate((r for r in rows if r['model'] == model), 1):
            row['sample_id'] = f'{model}_{i:03d}'
    write_csv(out / 'cells.csv', rows)
    write_overlap_report(rows, out, args)
    write_csv(out / 'missing.csv', missing)
    per_seed = []
    for r in rows:
        item = paired[(r['model'], r['train'], r['val'])]
        for i, seed in enumerate(item['seeds']):
            record = {k: r[k] for k in ('model', 'train', 'val')}
            record['seed'] = seed
            for a, losses in item['losses'].items():
                record[f'{a}_loss'] = float(losses[i])
            per_seed.append(record)
    write_csv(out / 'paired_seeds.csv', per_seed)
    summaries, examples = [], []
    for model in args.models:
        rr = [r for r in rows if r['model'] == model]
        if not rr:
            continue
        summaries.append(summarize(rr, paired, model))
        plot_model(rr, out, model, args.dpi)
        for axis in ('train', 'val'):
            for name in dict.fromkeys(r[axis] for r in rr):
                summaries.append(summarize([r for r in rr if r[axis] == name], paired, f'{model}/{axis}/{name}'))
        for group in GROUPS:
            candidates = [r for r in rr if r['group'] == group]
            # Prefer substantial effects; inspect SDs/fractions in the CSV for stability.
            candidates.sort(key=lambda r: abs(r['greats_gain_pct']), reverse=True)
            examples.extend(candidates[:args.examples])
    write_csv(out / 'summary.csv', summaries)
    write_csv(out / 'representative_cases.csv', examples)
    cross = []
    for a, b in itertools.combinations(args.models, 2):
        aa = {(r['train'], r['val']): r for r in rows if r['model'] == a}
        bb = {(r['train'], r['val']): r for r in rows if r['model'] == b}
        for cell in sorted(aa.keys() & bb.keys()):
            ra, rb = aa[cell], bb[cell]
            cross.append({'model_a': a, 'model_b': b, 'train': cell[0], 'val': cell[1],
                          'group_a': ra['group'], 'group_b': rb['group'],
                          'winner_a': ra['winner'], 'winner_b': rb['winner'],
                          'same_winner': ra['winner'] == rb['winner'],
                          'error_difference_a_pp': ra['error_difference_pp'],
                          'error_difference_b_pp': rb['error_difference_pp']})
    write_csv(out / 'cross_model.csv', cross)
    metadata = {'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'n_cells': len(rows), 'missing': missing,
                'definitions': {'gain_pct': 'mean across common seeds of 100*(random-arm)/random',
                                'error_pp': 'absolute difference of mean proxy and mean GREATS gains',
                                'seed_mae_pp': 'mean absolute paired-seed gain difference',
                                'good': 'direction agrees (neutral band zero_pct) and error_pp <= tolerance_pp',
                                'near_zero': 'all three mean gains within zero_pct of zero',
                                'representatives': 'largest absolute mean GREATS gain in each group'},
                'notes': ['Post-hoc test-outcome analysis; thresholds are descriptive, not significance tests.',
                          'Seed SD is not a confidence interval; one seed cannot establish stability.',
                          'Ordinary gain correlations share random runs; split diagnostics use disjoint seeds in both directions.',
                          'Rows and columns reuse sources/targets; cells are not independent replicates.',
                          'Missing seed matches are excluded; missing.csv lists existing files that could not be compared.',
                          'Entirely absent grid cells cannot be enumerated without the original sweep config.',
                          'The 8x8 proxy config was constructed using MMD distances to one test target; generalization needs fresh targets.']}
    (out / 'analysis.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')
    for s in summaries:
        if '/' not in s['subset']:
            print(f"{s['subset']}: {s['n_cells']} cells; W MAE={s['wasserstein_mae_pp']:.3f} pp; MMD MAE={s['mmd_mae_pp']:.3f} pp")
    print(f'{len(missing)} missing/incomplete entries. Outputs: {out}')
    print(f'Read the sample lists and overlap counts: {out / "report.md"}')


if __name__ == '__main__':
    main()
