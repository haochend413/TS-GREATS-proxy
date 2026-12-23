#!/usr/bin/env python3
"""Select an evenly spread train x validation grid from a candidate pool.

The default ``anchor`` strategy ranks every candidate by exact MMD² to one
anchor split, then chooses candidates evenly across the observed gap range.
When the anchor is also ``study.test`` this is deliberately test-informed and
the generated config is labeled accordingly. The older ``geometry`` strategy
does not use test samples and remains available as an alternative.
"""

import argparse
import copy
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DEFAULT_DATA_PATH = os.path.realpath(os.path.join(ROOT, '..', 'demos',
                                                  'local_data'))

from mmdproxy.config import DEFAULTS, _merge, load_doc
from mmdproxy.data.series import (_date_column, block_geometry, load_frame,
                                  resolve_channel)
from mmdproxy.data.windows import MultiSpanDataset, SpanDataset, pick_indices
from mmdproxy.distance import finite_rows, mmd2, represent, shared_gamma
from mmdproxy.spec import parse_sel, parse_train, resolve_span, sel_name


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--config', default='configs/wide_gap.json',
                   help='Candidate config: sweep.train + val_candidates.')
    p.add_argument('--data_path', default=DEFAULT_DATA_PATH,
                   help='Absolute dataset directory. Default is resolved from '
                        'this script: <TSF-DS-Proxy>/demos/local_data.')
    p.add_argument('--output', default='configs/grid_30x30_even.json')
    p.add_argument('--strategy', choices=('anchor', 'geometry'), default='anchor',
                   help='anchor: spread MMD-to-anchor values; geometry: cover '
                        'the candidate distribution manifold without test.')
    p.add_argument('--anchor', default=None,
                   help='Anchor selector, e.g. ETTh1:OT:9:10. Default: study.test.')
    p.add_argument('--allow_test_anchor', action='store_true',
                   help='Required when the anchor equals study.test; acknowledges '
                        'that the generated grid is test-informed.')
    p.add_argument('--baseline_config', default='configs/grid_31x31.json',
                   help='Existing grid to score on the same candidate geometry; '
                        'use an empty string to skip comparison.')
    p.add_argument('--n_train', type=int, default=30)
    p.add_argument('--n_val', type=int, default=30)
    p.add_argument('--windows', type=int, default=512,
                   help='Evenly spaced windows per candidate for its embedding.')
    p.add_argument('--rff', type=int, default=512,
                   help='Random Fourier features approximating the RBF kernel.')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--refine_passes', type=int, default=3,
                   help='Medoid-swap passes after farthest-first initialization.')
    p.add_argument('--report', default=None,
                   help='Selection report JSON; default beside output config.')
    return p.parse_args()


def _unique(specs, what):
    out, seen = [], set()
    for raw in specs:
        sels = parse_train(raw) if what == 'train' else [parse_sel(raw, what)]
        if what == 'train' and len(sels) != 1:
            raise SystemExit('candidate train entries must each be one selector; '
                             'mixtures cannot be embedded as one dataset candidate')
        sel = sels[0]
        key = (sel.data, str(sel.channel), sel.start, sel.end)
        if key not in seen:
            seen.add(key)
            out.append(sel)
    return out


def candidate_axes(doc):
    sweep = doc.get('sweep') or {}
    trains = _unique(sweep.get('train') or [], 'train')
    vals = _unique(doc.get('val_candidates') or sweep.get('val') or [], 'val')
    if not trains or not vals:
        raise SystemExit('the source config needs non-empty sweep.train and '
                         'val_candidates (or sweep.val) candidate lists')
    return trains, vals


def held_out_blocks(doc, vals):
    geom = _merge(DEFAULTS['data'], doc.get('data') or {})
    n_blocks = int(geom['n_blocks'])
    out = {str(k): {int(x) for x in v}
           for k, v in (geom.get('held_out') or {}).items()}
    for sel in vals:
        a, b = resolve_span(sel, n_blocks, 'val')
        out.setdefault(sel.data, set()).update(range(a, b))
    # Test coordinates define which blocks may not enter a training candidate.
    # Geometry mode never represents them; anchor mode explicitly does when the
    # user chooses study.test as the anchor.
    test_raw = (doc.get('study') or {}).get('test')
    if test_raw:
        test = parse_sel(test_raw, 'test')
        a, b = resolve_span(test, n_blocks, 'test')
        out.setdefault(test.data, set()).update(range(a, b))
    return out


def iter_representations(selectors, role, doc, held_out, pool):
    """Yield (candidate index, representation), reading each CSV only once."""
    if (doc.get('data') or {}).get('prepared_root'):
        from mmdproxy.data.prepared import prepared_representations
        yield from prepared_representations(selectors, role, doc, pool)
        return
    geom = _merge(DEFAULTS['data'], doc.get('data') or {})
    distance = _merge(DEFAULTS['distance'], doc.get('distance') or {})
    if distance['repr'] != 'revin':
        raise SystemExit('select_even_grid currently requires distance.repr="revin". '
                         'RevIN is scale-invariant and matches the shipped grids; '
                         'raw/stats would need the experiment scaler reconstructed.')
    groups = {}
    for i, sel in enumerate(selectors):
        groups.setdefault(sel.data, []).append((i, sel))
    for data, group in groups.items():
        frame = load_frame(data, geom['path'], geom['cache_dir'])
        date_col, _ = _date_column(frame)
        columns = [c for c in frame.columns if c != date_col]
        blocks = block_geometry(len(frame), geom['n_blocks'])
        stamps = np.zeros((len(frame), 4), dtype=np.float32)
        for index, sel in group:
            column = resolve_channel(sel.channel, columns)
            raw = pd.to_numeric(frame[column], errors='coerce').to_numpy(
                dtype=np.float64)[:, None]
            # Quota-controlled studies must use the same numeric windows as
            # Bundle, including its train-only series scaler before RevIN.
            quota_study = any(geom.get(k) is not None for k in ('val_budget', 'test_budget'))
            if quota_study and geom.get('scale', 'self') != 'none':
                from sklearn.preprocessing import StandardScaler
                fit_blocks = [k for k in range(len(blocks))
                              if k not in held_out.get(sel.data, set())]
                fit_blocks = fit_blocks or list(range(len(blocks)))
                fit_on = np.concatenate([raw[blocks[k][0]:blocks[k][1]] for k in fit_blocks])
                raw = StandardScaler().fit(fit_on).transform(raw)
            raw = raw.astype(np.float32)
            a, b = resolve_span(sel, geom['n_blocks'], role)
            block_ids = list(range(a, b))
            if role == 'train' and geom['overlap'] != 'allow':
                block_ids = [k for k in block_ids
                             if k not in held_out.get(sel.data, set())]
            spans = [SpanDataset(raw, stamps, blocks[k], geom['seq_len'],
                                 geom['label_len'], geom['pred_len'],
                                 geom['context']) for k in block_ids]
            ds = MultiSpanDataset(spans)
            indices = None
            # Match Bundle's split quotas before any distance-analysis pool.
            budget_key = {'train': 'budget', 'val': 'val_budget',
                          'test': 'test_budget', 'anchor': 'test_budget'}[role]
            budget = geom.get(budget_key)
            if budget not in (None, 'max', 'all'):
                asked = int(budget)
                if len(ds) < asked:
                    raise SystemExit(
                        f'{role} candidate {sel_name(sel)} has only {len(ds):,} '
                        f'windows after holdout truncation, below data.{budget_key} '
                        f'{asked:,}')
                rng = np.random.default_rng(int(geom.get('budget_seed', 0)))
                indices = pick_indices(len(ds), asked,
                                       geom.get('budget_mode', 'even'), rng)
            windows = ds.window_array(on=distance['on'], pool=pool,
                                      indices=indices)
            if windows is None or len(windows) < 4:
                raise SystemExit(f'{role} candidate {sel_name(sel)} has fewer '
                                 'than four valid windows after holdout truncation')
            rep, _ = finite_rows(represent(windows, distance['repr']))
            if len(rep) < 4:
                raise SystemExit(f'{role} candidate {sel_name(sel)} has fewer '
                                 'than four finite represented windows')
            yield index, rep
        del frame


def fit_gamma(doc, trains, vals, held_out, seed, anchor=None):
    configured = (doc.get('distance') or {}).get('gamma')
    if configured is not None:
        return float(configured), 'configured'
    samples = []
    for selectors, role in ((trains, 'train'), (vals, 'val')):
        for _, rep in iter_representations(selectors, role, doc, held_out, pool=8):
            samples.append(rep)
    if anchor is not None:
        for _, rep in iter_representations([anchor], 'anchor', doc, held_out,
                                           pool=32):
            samples.append(rep)
    pooled = np.concatenate(samples, axis=0)
    return float(shared_gamma([pooled], seed=seed, cap=800)), 'fitted from candidates'


def rank_to_anchor(doc, selectors, role, anchor_rep, held_out, pool, gamma):
    """[{index, name, mmd2}] using deterministic evenly spaced windows."""
    rows = []
    for index, rep in iter_representations(selectors, role, doc, held_out, pool):
        value = float(mmd2(rep, anchor_rep, gamma))
        rows.append({'index': index, 'name': sel_name(selectors[index]),
                     'mmd2': value})
        print(f'  {role:>5} gap {index + 1:>4}/{len(selectors)}  '
              f'{value:+.7f}  {sel_name(selectors[index])}', flush=True)
    return sorted(rows, key=lambda row: (row['mmd2'], row['name']))


def select_even_values(ranking, k):
    """Choose unique entries nearest k linearly spaced observed MMD values."""
    if not 1 <= k <= len(ranking):
        raise SystemExit(f'cannot select {k} candidates from {len(ranking)}')
    values = np.asarray([row['mmd2'] for row in ranking], dtype=float)
    targets = np.linspace(float(values.min()), float(values.max()), k)
    available, chosen = set(range(len(ranking))), []
    # Endpoints first guarantees full observed range; the remaining targets are
    # assigned nearest-first so a collision cannot consume a later extreme.
    target_order = sorted(range(k), key=lambda i: min(i, k - 1 - i))
    assigned = {}
    for ti in target_order:
        j = min(available, key=lambda x: (abs(values[x] - targets[ti]), x))
        available.remove(j)
        assigned[ti] = j
    for ti in range(k):
        row = dict(ranking[assigned[ti]])
        row['target_mmd2'] = float(targets[ti])
        row['spacing_error'] = float(row['mmd2'] - targets[ti])
        chosen.append(row)
    return chosen


def spacing_summary(ranking, chosen):
    full = np.asarray([row['mmd2'] for row in ranking], dtype=float)
    got = np.sort([row['mmd2'] for row in chosen])
    span = max(float(full.max() - full.min()), 1e-12)
    normalized = (got - full.min()) / span
    ideal = np.linspace(0.0, 1.0, len(got))
    return {
        'candidate_min': float(full.min()), 'candidate_max': float(full.max()),
        'selected_min': float(got.min()), 'selected_max': float(got.max()),
        'range_coverage': float((got.max() - got.min()) / span),
        'normalized_spacing_rmse': float(np.sqrt(np.mean((normalized - ideal) ** 2))),
        'largest_normalized_interval': (float(np.diff(normalized).max())
                                        if len(normalized) > 1 else 0.0),
    }


def plot_anchor_rankings(train_rank, val_rank, train_chosen, val_chosen,
                         anchor_name, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), layout='constrained')
    for ax, ranking, chosen, title, color in (
            (axes[0], train_rank, train_chosen, 'Training candidates', '#4C72B0'),
            (axes[1], val_rank, val_chosen, 'Validation candidates', '#DD8452')):
        x = np.arange(len(ranking))
        y = np.asarray([r['mmd2'] for r in ranking])
        lookup = {r['index']: i for i, r in enumerate(ranking)}
        cx = [lookup[r['index']] for r in chosen]
        cy = [r['mmd2'] for r in chosen]
        ax.plot(x, y, color='#AAAAAA', lw=1.2, label='all candidates')
        ax.scatter(cx, cy, color=color, s=28, zorder=3,
                   label=f'{len(chosen)} selected')
        ax.set(xlabel='Candidate rank', ylabel='MMD² to anchor', title=title)
        ax.grid(alpha=.2)
        ax.legend(frameon=False)
    fig.suptitle(f'Candidates ranked against {anchor_name}\n'
                 'Selected points are spaced across the observed MMD² range')
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    return os.path.abspath(path)


def embeddings(doc, selectors, role, held_out, pool, gamma, rff, seed):
    rng = np.random.default_rng(seed)
    first = next(iter_representations(selectors[:1], role, doc, held_out, pool))
    dim = first[1].shape[1]
    omega = rng.normal(0.0, np.sqrt(2.0 * gamma), size=(dim, rff))
    phase = rng.uniform(0.0, 2.0 * np.pi, size=rff)
    scale = np.sqrt(2.0 / rff)
    out = np.empty((len(selectors), rff), dtype=np.float64)
    for index, rep in iter_representations(selectors, role, doc, held_out, pool):
        if rep.shape[1] != dim:
            raise SystemExit(f'{sel_name(selectors[index])}: representation has '
                             f'{rep.shape[1]} features, expected {dim}')
        out[index] = (scale * np.cos(rep @ omega + phase)).mean(axis=0)
        print(f'  {role:>5} embedding {index + 1:>4}/{len(selectors)}  '
              f'{sel_name(selectors[index])}', flush=True)
    return out


def squared_distances(a, b=None):
    b = a if b is None else b
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :]
                      - 2.0 * a @ b.T, 0.0)


def select_medoids(embedding, k, passes):
    """Farthest-first coverage followed by deterministic facility-location swaps."""
    n = len(embedding)
    if not 1 <= k <= n:
        raise SystemExit(f'cannot select {k} candidates from {n}')
    distance = squared_distances(embedding)
    selected = [int(np.argmin(distance.mean(axis=1)))]
    nearest = distance[:, selected[0]].copy()
    while len(selected) < k:
        candidate = int(np.argmax(nearest))
        selected.append(candidate)
        nearest = np.minimum(nearest, distance[:, candidate])

    for _ in range(max(0, passes)):
        changed = False
        for slot in range(k):
            others = selected[:slot] + selected[slot + 1:]
            base = distance[:, others].min(axis=1) if others else \
                np.full(n, np.inf)
            covered = np.minimum(base[:, None], distance)
            # Preserve rare extremes as well as dense regions: minimizing only
            # the mean can discard an isolated distribution that is precisely
            # what "cover the whole area" asks us to retain.
            costs = covered.mean(axis=0) + covered.max(axis=0)
            costs[np.asarray(others, dtype=int)] = np.inf
            replacement = int(np.argmin(costs))
            current = np.minimum(base, distance[:, selected[slot]])
            current_cost = float(current.mean() + current.max())
            if costs[replacement] + 1e-15 < current_cost:
                selected[slot] = replacement
                changed = True
        if not changed:
            break
    selected = sorted(selected)
    nearest = distance[:, selected].min(axis=1)
    return selected, {
        'mean_nearest_mmd2_rff': float(nearest.mean()),
        'max_nearest_mmd2_rff': float(nearest.max()),
        'median_nearest_mmd2_rff': float(np.median(nearest)),
    }


def selector_json(sel):
    span = f'{"" if sel.start is None else sel.start}:' \
           f'{"" if sel.end is None else sel.end}'
    return [sel.data, str(sel.channel), span]


def current_coverage(candidates, selected_specs, embedding):
    lookup = {(s.data, str(s.channel), s.start, s.end): i
              for i, s in enumerate(candidates)}
    indices = []
    for sel in selected_specs:
        key = (sel.data, str(sel.channel), sel.start, sel.end)
        if key in lookup:
            indices.append(lookup[key])
    if not indices:
        return None
    d = squared_distances(embedding, embedding[indices]).min(axis=1)
    return {'n_matched': len(indices), 'mean_nearest_mmd2_rff': float(d.mean()),
            'max_nearest_mmd2_rff': float(d.max()),
            'median_nearest_mmd2_rff': float(np.median(d))}


def _baseline_doc(args, source_doc):
    if not args.baseline_config:
        return source_doc, args.config
    if not os.path.exists(args.baseline_config):
        raise SystemExit(f'baseline config {args.baseline_config!r} does not '
                         'exist; pass --baseline_config "" to skip it')
    return load_doc(args.baseline_config), args.baseline_config


def _matched_ranking(ranking, specs):
    by_name = {row['name']: row for row in ranking}
    return [dict(by_name[sel_name(sel)]) for sel in specs
            if sel_name(sel) in by_name]


def run_anchor(args, doc, trains, vals, held_out):
    raw_anchor = args.anchor or (doc.get('study') or {}).get('test')
    if not raw_anchor:
        raise SystemExit('--strategy anchor needs --anchor or study.test')
    anchor = parse_sel(raw_anchor, 'anchor')
    raw_test = (doc.get('study') or {}).get('test')
    same_as_test = bool(raw_test and sel_name(anchor) ==
                        sel_name(parse_sel(raw_test, 'test')))
    if same_as_test and not args.allow_test_anchor:
        raise SystemExit(
            f'anchor {sel_name(anchor)} is also study.test. This makes dataset '
            'selection test-informed. Re-run with --allow_test_anchor to create '
            'that diagnostic config intentionally.')

    gamma, gamma_source = fit_gamma(doc, trains, vals, held_out, args.seed,
                                    anchor=anchor)
    print(f'shared gamma={gamma:.8g} ({gamma_source})', flush=True)
    _, anchor_rep = next(iter_representations(
        [anchor], 'anchor', doc, held_out, args.windows))
    print(f'anchor: {sel_name(anchor)}  ({len(anchor_rep)} windows)', flush=True)
    train_rank = rank_to_anchor(doc, trains, 'train', anchor_rep, held_out,
                                args.windows, gamma)
    val_rank = rank_to_anchor(doc, vals, 'val', anchor_rep, held_out,
                              args.windows, gamma)
    train_chosen = select_even_values(train_rank, args.n_train)
    val_chosen = select_even_values(val_rank, args.n_val)
    chosen_train = [trains[row['index']] for row in train_chosen]
    chosen_val = [vals[row['index']] for row in val_chosen]

    baseline_doc, baseline_source = _baseline_doc(args, doc)
    baseline_train_specs = _unique(
        (baseline_doc.get('sweep') or {}).get('train') or [], 'train')
    baseline_val_specs = _unique(
        (baseline_doc.get('sweep') or {}).get('val') or [], 'val')
    baseline_train = _matched_ranking(train_rank, baseline_train_specs)
    baseline_val = _matched_ranking(val_rank, baseline_val_specs)
    coverage = {
        'selected_train': spacing_summary(train_rank, train_chosen),
        'selected_val': spacing_summary(val_rank, val_chosen),
        'baseline': {
            'config': os.path.abspath(baseline_source),
            'train_n_matched': len(baseline_train),
            'val_n_matched': len(baseline_val),
            'train': (spacing_summary(train_rank, baseline_train)
                      if baseline_train else None),
            'val': (spacing_summary(val_rank, baseline_val)
                    if baseline_val else None),
        },
    }
    warning = (
        f'TEST-INFORMED DESIGN: {sel_name(anchor)} is both the ranking anchor '
        'and study.test. The resulting experiment is descriptive for this '
        'target and is not an untouched-test estimate.' if same_as_test else
        f'Anchor-informed design using {sel_name(anchor)}; study.test is distinct.')
    selection = {
        'strategy': 'anchor_mmd_even_value_spacing',
        'warning': warning,
        'source_config': os.path.abspath(args.config),
        'anchor': sel_name(anchor), 'anchor_is_study_test': same_as_test,
        'candidate_counts': {'train': len(trains), 'val': len(vals)},
        'selected_counts': {'train': len(chosen_train), 'val': len(chosen_val)},
        'windows_per_candidate': args.windows, 'seed': args.seed,
        'gamma': gamma, 'gamma_source': gamma_source,
        'coverage': coverage,
    }
    output = copy.deepcopy(doc)
    output['name'] = f'anchor-even-grid-{args.n_train}x{args.n_val}'
    output['_comment'] = warning
    output['_grid_selection'] = selection
    output['sweep'] = {
        'train': [selector_json(s) for s in chosen_train],
        'val': [selector_json(s) for s in chosen_val],
    }
    output.setdefault('distance', {})['gamma'] = gamma
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)

    stem = os.path.splitext(args.output)[0]
    figure_path = plot_anchor_rankings(
        train_rank, val_rank, train_chosen, val_chosen, sel_name(anchor),
        stem + '__selection.png')
    report_path = args.report or stem + '__selection.json'
    report = copy.deepcopy(selection)
    report.update({
        'output_config': os.path.abspath(args.output),
        'figure': figure_path,
        'selected_train': train_chosen,
        'selected_val': val_chosen,
        'all_train_ranked': train_rank,
        'all_val_ranked': val_rank,
    })
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f'\n{warning}', flush=True)
    print(f'config -> {os.path.abspath(args.output)}\n'
          f'report -> {os.path.abspath(report_path)}\n'
          f'figure -> {figure_path}', flush=True)


def main():
    args = parse_args()
    doc = load_doc(args.config)
    data_path = os.path.realpath(os.path.abspath(os.path.expanduser(
        args.data_path)))
    if not os.path.isdir(data_path):
        raise SystemExit(f'--data_path is not a directory: {data_path}')
    doc.setdefault('data', {})['path'] = data_path
    print(f'data path: {data_path}', flush=True)
    trains, vals = candidate_axes(doc)
    needed = sorted({sel.data for sel in trains + vals})
    raw_anchor = args.anchor or (doc.get('study') or {}).get('test')
    if raw_anchor:
        needed.append(parse_sel(raw_anchor, 'anchor').data)
    missing_files = sorted({name for name in needed
                            if not os.path.isfile(os.path.join(
                                data_path, f'{name}.csv'))})
    if missing_files:
        raise SystemExit(f'{len(missing_files)} required CSV file(s) are missing '
                         f'from {data_path}: {missing_files[:12]}'
                         + (' ...' if len(missing_files) > 12 else ''))
    if args.n_train > len(trains) or args.n_val > len(vals):
        raise SystemExit(f'asked for {args.n_train}×{args.n_val}, but the source '
                         f'contains only {len(trains)} train and {len(vals)} val '
                         'candidates')
    print(f'candidate pool: {len(trains)} train × {len(vals)} val', flush=True)
    held_out = held_out_blocks(doc, vals)
    if args.strategy == 'anchor':
        run_anchor(args, doc, trains, vals, held_out)
        return
    gamma, gamma_source = fit_gamma(doc, trains, vals, held_out, args.seed)
    print(f'shared gamma={gamma:.8g} ({gamma_source})', flush=True)
    train_embedding = embeddings(doc, trains, 'train', held_out, args.windows,
                                 gamma, args.rff, args.seed + 11)
    val_embedding = embeddings(doc, vals, 'val', held_out, args.windows,
                               gamma, args.rff, args.seed + 11)
    train_idx, train_score = select_medoids(train_embedding, args.n_train,
                                            args.refine_passes)
    val_idx, val_score = select_medoids(val_embedding, args.n_val,
                                        args.refine_passes)

    baseline_doc, baseline_source = _baseline_doc(args, doc)
    old_train = _unique((baseline_doc.get('sweep') or {}).get('train') or [],
                        'train')
    old_val = _unique((baseline_doc.get('sweep') or {}).get('val') or [], 'val')
    baseline = {
        'config': os.path.abspath(baseline_source),
        'train': current_coverage(trains, old_train, train_embedding),
        'val': current_coverage(vals, old_val, val_embedding),
    }
    chosen_train = [trains[i] for i in train_idx]
    chosen_val = [vals[i] for i in val_idx]
    output = copy.deepcopy(doc)
    output['name'] = f'even-grid-{args.n_train}x{args.n_val}'
    output['_comment'] = (
        f'Selected by tools/select_even_grid.py from {len(trains)} train and '
        f'{len(vals)} validation candidates using RevIN RBF mean-embedding '
        f'coverage (RFF={args.rff}, windows={args.windows}, seed={args.seed}). '
        'Test coordinates were used only to exclude held-out blocks; test-block '
        'samples never entered gamma fitting or embeddings. No per-dataset '
        'channel cap was searched.')
    output['sweep'] = {
        'train': [selector_json(s) for s in chosen_train],
        'val': [selector_json(s) for s in chosen_val],
    }
    output.setdefault('distance', {})['gamma'] = gamma
    output['_grid_selection'] = {
        'source_config': os.path.abspath(args.config),
        'candidate_counts': {'train': len(trains), 'val': len(vals)},
        'selected_counts': {'train': len(chosen_train), 'val': len(chosen_val)},
        'method': ('RBF random-feature mean embedding; farthest-first k-center; '
                   'mean-plus-worst-case coverage swaps'),
        'rff': args.rff, 'windows_per_candidate': args.windows,
        'seed': args.seed, 'gamma': gamma, 'gamma_source': gamma_source,
        'coverage': {'selected_train': train_score, 'selected_val': val_score,
                     'baseline_grid_if_matched': baseline},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)

    cross = squared_distances(train_embedding[train_idx], val_embedding[val_idx])
    report_path = args.report or os.path.splitext(args.output)[0] + '__selection.json'
    report = copy.deepcopy(output['_grid_selection'])
    report.update({
        'output_config': os.path.abspath(args.output),
        'selected_train': [sel_name(s) for s in chosen_train],
        'selected_val': [sel_name(s) for s in chosen_val],
        'selected_cross_gap_rff': {
            'min': float(cross.min()), 'median': float(np.median(cross)),
            'mean': float(cross.mean()), 'max': float(cross.max()),
            'q10': float(np.quantile(cross, .1)),
            'q90': float(np.quantile(cross, .9)),
        },
    })
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f'\nselected train coverage: mean={train_score["mean_nearest_mmd2_rff"]:.6g} '
          f'max={train_score["max_nearest_mmd2_rff"]:.6g}', flush=True)
    print(f'selected val coverage:   mean={val_score["mean_nearest_mmd2_rff"]:.6g} '
          f'max={val_score["max_nearest_mmd2_rff"]:.6g}', flush=True)
    print(f'config -> {os.path.abspath(args.output)}\n'
          f'report -> {os.path.abspath(report_path)}', flush=True)


if __name__ == '__main__':
    main()
