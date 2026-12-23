"""The grid read as panels: every cell's test loss, one arm per line.

`sweep.json` reduces the grid to correlations and `sweep_proxy.png` to one
scatter. Both throw away what a grid is for — the shape of each row and each
column — so a corpus that only helps against certain val blocks, or a val block
that ruins every corpus, is invisible in them.

This stage draws the grid itself. Nothing is trained: it ranks sources by
full-window distance to the fixed test, then reads the `results.json` each cell
already wrote and plots the number every arm is judged by.

    matrix_by_train.png   one panel per training corpus, x = the val blocks
    matrix_by_val.png     one panel per val block,       x = the corpora

The same numbers both times, panelled the two ways round — a row of the grid is
"this corpus, against every val", a column is "this val, over every corpus".

The number
----------
Per cell and per arm: the **test** loss measured once under the checkpoint
policy committed before training. ``selected`` uses the epoch selected by that
cell's validation block; ``last`` uses the final epoch and therefore removes
checkpoint selection from the val-axis comparison. Seeds are averaged inside a
cell, with their spread as the band.

Every panel of both figures is in the same units — one fixed test block for the
whole grid — so the y-axis is shared and a panel sitting higher than its
neighbour is a real statement rather than a difference of scaling.
"""

import os
import csv

import numpy as np

from ..config import Config
from ..spec import sel_name, slug
from . import io
from . import sweep as sweep_stage
from . import matrix_order
from .plots import _color

# Drawn in this order when present, so `random` — the null every other arm is
# read against — is underneath the arms being judged.
ARM_ORDER = ['full', 'random', 'greats', 'mmd_batch', 'mmd_val',
             'mmd_val_history_norm', 'wasserstein_val_history_norm',
             'mmd_val_no_window_norm', 'wasserstein_val',
             'wasserstein_val_no_window_norm', 'wasserstein_batch', 'attr_val']


# ---------------------------------------------------------------------------
# Reading the grid off disk
# ---------------------------------------------------------------------------

def summary_key(summary, metric):
    """Which field of a run's summary the figures read."""
    if summary not in ('selected', 'last'):
        raise SystemExit('--summary must be selected or last; each is a '
                         'precommitted one-checkpoint holdout policy')
    return f'{summary}_test_{metric}'


def read_grid(doc, trains=None, vals=None, max_trains=None, max_vals=None,
              summary='selected', seeds=None):
    """({train names}, {val names}, {(train, val): runs}, [cells with nothing]).

    Cells are enumerated exactly as `sweep` enumerates them — same cross
    product, same directory per cell — so this reads whatever the sweep wrote,
    and a cell that has not run yet is reported as a hole rather than invented.
    """
    train_names, val_names, rows, missing = [], [], {}, []
    for i, name, cell in sweep_stage.cells(doc):
        tn, _, vn = name.partition(' | val ')
        if trains and not any(t in tn for t in trains):
            continue
        if vals and not any(v in vn for v in vals):
            continue
        if tn not in train_names:
            train_names.append(tn)
        if vn not in val_names:
            val_names.append(vn)
        try:
            cfg = Config(cell)
        except SystemExit as e:
            missing.append({'cell': i, 'train': tn, 'val': vn,
                            'why': str(e).splitlines()[0]})
            continue
        artifact = 'results_last.json' if summary == 'last' else 'results.json'
        res = io.read(cfg.out_dir, artifact)
        if not res or not res.get('runs'):
            missing.append({'cell': i, 'train': tn, 'val': vn,
                            'why': f'no {artifact} in {cfg.out_dir}'})
            continue
        selected = (res['runs'] if seeds is None else
                    [r for r in res['runs'] if r.get('seed', 0) in seeds])
        if not selected:
            missing.append({'cell': i, 'train': tn, 'val': vn,
                            'why': f'no runs for seeds {seeds} in {cfg.out_dir}'})
            continue
        rows[(tn, vn)] = {'cell': i, 'out_dir': cfg.out_dir, 'runs': selected}

    if max_trains:
        train_names = train_names[:int(max_trains)]
    if max_vals:
        val_names = val_names[:int(max_vals)]
    keep_t, keep_v = set(train_names), set(val_names)
    rows = {k: v for k, v in rows.items() if k[0] in keep_t and k[1] in keep_v}
    # The holes are reported for the grid that is *drawn*, not for the one the
    # config enumerates: --max_trains cutting the grid down must not leave 26
    # missing cells in the summary of a 24-cell figure.
    missing = [m for m in missing
               if m['train'] in keep_t and m['val'] in keep_v]
    if not rows:
        raise SystemExit(
            f'no cell of this grid has a '
            f'{"results_last.json" if summary == "last" else "results.json"}. '
            '`run.py sweep_status '
            '--config <config>` lists what each cell has on disk, and '
            '--out_dir has to be the same results root the sweep wrote to.')
    return train_names, val_names, rows, missing


def _nan(fn, a, axis):
    """nanmean/nanstd without the all-NaN RuntimeWarning — a hole is a hole."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return fn(a, axis=axis)


def tabulate(train_names, val_names, rows, key, arms=None):
    """{arm: {cube, mean, std, n}} over the grid.

    `cube` is [n_train, n_val, n_seed] and is kept, not collapsed, because the
    figures below subtract one arm from another: the arms share their seeds, so
    the difference is a *paired* one and its error bar has to be computed from
    the pairs rather than from two independent spreads.

    A cell with no run of that arm stays NaN and is left as a hole in the line
    rather than interpolated over.
    """
    found, seeds = [], set()
    for got in rows.values():
        for r in got['runs']:
            if r['arm'] not in found:
                found.append(r['arm'])
            seeds.add(r.get('seed', 0))
    use = [a for a in (arms or ARM_ORDER) if a in found]
    if not arms:
        use += [a for a in found if a not in use]
    if not use:
        raise SystemExit(f'none of {list(arms)} was run in these cells; '
                         f'they have {found}')

    seeds = sorted(seeds)
    ti = {t: i for i, t in enumerate(train_names)}
    vi = {v: j for j, v in enumerate(val_names)}
    si = {s: k for k, s in enumerate(seeds)}
    shape = (len(train_names), len(val_names), len(seeds))
    out = {}
    for arm in use:
        cube = np.full(shape, np.nan)
        for (t, v), got in rows.items():
            for r in got['runs']:
                if r['arm'] != arm:
                    continue
                x = (r.get('summary') or {}).get(key)
                if x is None or not np.isfinite(x):
                    continue
                cube[ti[t], vi[v], si[r.get('seed', 0)]] = float(x)
        out[arm] = {'cube': cube, 'seeds': seeds,
                    'mean': _nan(np.nanmean, cube, 2),
                    'std': _nan(np.nanstd, cube, 2),
                    'n': np.isfinite(cube).sum(axis=2)}
    return out


def delta_table(table, base, arms=None):
    """{arm: {mean, std, n}} of `arm - base`, differenced seed by seed.

    The quantity the guided arms are actually about: not "how hard is this test
    block" — which is most of a raw test loss and is shared by every arm in the
    cell — but "what did guiding buy over the null selector, here". Negative is
    better than baseline.

    Paired: seed 0 of `greats` is compared with seed 0 of `random`, which cancels
    the part of the seed's effect the two arms share. Averaging each arm over
    seeds first and subtracting afterwards gives the same centre and a wider,
    wronger error bar.
    """
    if base not in table:
        return {}
    b = table[base]['cube']
    out = {}
    for arm in (arms or [a for a in table if a != base]):
        if arm == base or arm not in table:
            continue
        d = table[arm]['cube'] - b
        out[arm] = {'cube': d, 'mean': _nan(np.nanmean, d, 2),
                    'std': _nan(np.nanstd, d, 2),
                    'n': np.isfinite(d).sum(axis=2)}
    return out


def wins(table, arm, base):
    """(cells where `arm` beats `base`, cells where both ran)."""
    if arm == base or base not in table or arm not in table:
        return None
    a, b = table[arm]['mean'], table[base]['mean']
    ok = np.isfinite(a) & np.isfinite(b)
    return [int(np.sum(a[ok] < b[ok])), int(ok.sum())]


def gain(table, arm, base, axis=None):
    """Percent improvement on `base`, cell by cell, averaged over `axis`."""
    if base not in table or arm not in table:
        return None
    a, b = table[arm]['mean'], table[base]['mean']
    with np.errstate(invalid='ignore', divide='ignore'):
        g = (b - a) / b * 100.0
    g = np.where(np.isfinite(g), g, np.nan)
    if not np.isfinite(g).any():
        return None
    with np.errstate(invalid='ignore'):
        return float(np.nanmean(g)) if axis is None else np.nanmean(g, axis=axis)


# ---------------------------------------------------------------------------
# The figures
# ---------------------------------------------------------------------------

def _grid_shape(n):
    """(rows, cols) for `n` panels, kept near 3:2 and never taller than wide."""
    cols = max(1, int(np.ceil(np.sqrt(n * 1.5))))
    return int(np.ceil(n / cols)), cols


def _panels(table, panel_names, x_names, path, panel_axis, base, title, xlabel,
            ylabel, sharey=True, dpi=130, hline=None):
    """One panel per `panel_names` entry, every arm a line over `x_names`.

    `panel_axis=0` panels over the rows of the grid (one corpus, every val);
    `panel_axis=1` over its columns (one val, every corpus).

    `base` in the table means the panel subtitle counts cells where each arm
    beats it. When the table holds differences instead, `base` is absent and
    `hline` (0.0) is drawn and counted against: cells below the line are the
    cells where guiding helped.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n = len(panel_names)
    nrow, ncol = _grid_shape(n)
    fig, axes = plt.subplots(nrow, ncol,
                             figsize=(3.05 * ncol, 2.3 * nrow + 1.0),
                             squeeze=False, sharex=True, sharey=sharey,
                             layout='constrained')
    x = np.arange(len(x_names))
    arms = list(table)
    for k, name in enumerate(panel_names):
        ax = axes[k // ncol][k % ncol]
        drew, sub = False, []
        if hline is not None:
            ax.axhline(hline, ls='--', lw=1.0, color='#333333', zorder=1)
        for arm in arms:
            m, e = table[arm]['mean'], table[arm]['std']
            y = m[k, :] if panel_axis == 0 else m[:, k]
            s = e[k, :] if panel_axis == 0 else e[:, k]
            ok = np.isfinite(y)
            if not ok.any():
                continue
            drew = True
            c = _color(arm)
            ax.plot(x[ok], y[ok], marker='o', ms=2.6, lw=1.1, color=c, label=arm,
                    alpha=.95 if arm != base else .8,
                    zorder=3 if arm != base else 2)
            if (s[ok] > 0).any():
                ax.fill_between(x[ok], (y - s)[ok], (y + s)[ok], color=c,
                                alpha=.13, lw=0, zorder=1)
            if base in table and arm != base:
                b = table[base]['mean']
                yb = b[k, :] if panel_axis == 0 else b[:, k]
                both = ok & np.isfinite(yb)
                if both.any():
                    sub.append(f'{arm} {int(np.sum(y[both] < yb[both]))}'
                               f'/{int(both.sum())}')
            elif hline is not None:
                sub.append(f'{arm} {int(np.sum(y[ok] < hline))}/{int(ok.sum())}')
        head = (f'beats {base}:  ' if base in table else 'below 0:  ')
        ax.set_title(name + (f'\n{head}{"   ".join(sub)}' if sub else ''),
                     fontsize=6.5)
        ax.grid(alpha=.22)
        ax.tick_params(labelsize=6)
        if not drew:
            ax.text(.5, .5, 'no runs', ha='center', va='center', fontsize=7,
                    color='#999999', transform=ax.transAxes)
    for k in range(n, nrow * ncol):
        axes[k // ncol][k % ncol].set_visible(False)

    # Tick labels once, along the bottom edge: the categories are identical in
    # every panel, and 31 of them repeated 31 times is not a figure.
    for k in range(n):
        r, c = k // ncol, k % ncol
        if r == nrow - 1 or k + ncol >= n:
            ax = axes[r][c]
            ax.set_xticks(x)
            ax.set_xticklabels(x_names, rotation=90, fontsize=4.6)
            # sharex hides tick labels on every axis but the literal bottom row;
            # the bottom *edge* of a ragged grid is not that row, so the panels
            # above the gap have to be told to show theirs.
            ax.tick_params(axis='x', labelbottom=True, labelsize=4.6)
            ax.set_xlabel(xlabel, fontsize=7)
    for r in range(nrow):
        axes[r][0].set_ylabel(ylabel, fontsize=7)

    h, l = axes[0][0].get_legend_handles_labels()
    if h:
        fig.legend(h, l, loc='outside lower center', ncol=len(l), fontsize=9,
                   frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return os.path.basename(path)


def spearman(a, b, least=4):
    """Spearman between two arrays, over the entries where both are finite."""
    from scipy import stats
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < least or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return None
    r = stats.spearmanr(a[ok], b[ok])
    return {'spearman': float(r.statistic), 'p': float(r.pvalue),
            'pearson': float(stats.pearsonr(a[ok], b[ok]).statistic),
            'n': int(ok.sum())}


def _split_baseline(table, base, pair):
    """The same correlation with the two deltas measured on *disjoint* seeds.

    `x - base` and `y - base` share their baseline, so whatever noise is in the
    baseline of a cell lands in both differences with the same sign, and that
    alone correlates them. On a synthetic grid whose three arms are drawn
    independently at 3 seeds, the shared-baseline correlation comes out at about
    +0.5 — entirely an artefact, and large enough to be mistaken for the finding.

    So the baseline's seeds are split in two, one half subtracted from each arm.
    The result is noisier — half the seeds per estimate — but the shared term is
    gone, and the gap between the two numbers is the size of the artefact.
    Reported beside the shared-baseline number, never instead of it.
    """
    b = table[base]['cube']
    n = b.shape[2]
    if n < 2:
        return None
    A, B = list(range(0, n, 2)), list(range(1, n, 2))
    da = _nan(np.nanmean, table[pair[0]]['cube'][:, :, A], 2) \
        - _nan(np.nanmean, b[:, :, A], 2)
    db = _nan(np.nanmean, table[pair[1]]['cube'][:, :, B], 2) \
        - _nan(np.nanmean, b[:, :, B], 2)
    got = spearman(da, db)
    if got:
        got['baseline_seeds'] = {pair[0]: A, pair[1]: B}
    return got


def delta_agreement(delta, pair, train_names, val_names, table=None, base=None):
    """Does the gain one arm delivers track the gain the other delivers?

    Cell by cell over the whole grid, then within each corpus (across its val
    blocks) and within each val block (across the corpora). The overall number
    is the grid-level proxy claim; the per-row and per-column ones say whether
    it holds everywhere or is carried by a few settings.

    `overall_split_baseline` is the same question with the shared baseline
    removed — see `_split_baseline`, and read the two together.
    """
    a, b = (delta[pair[0]]['mean'], delta[pair[1]]['mean'])
    def case(name, x, y):
        ok = np.isfinite(x) & np.isfinite(y)
        n = int(ok.sum())
        result = spearman(x, y)
        if result is not None:
            return {'name': name, 'reason': None, **result}
        reason = ('fewer than 4 paired cells' if n < 4 else
                  'constant gains for one or both methods')
        return {'name': name, 'n': n, 'spearman': None, 'p': None,
                'pearson': None, 'reason': reason}
    out = {
        'arms': list(pair),
        'overall': spearman(a, b),
        'per_train': [case(t, a[i], b[i])
                      for i, t in enumerate(train_names)],
        'per_val': [case(v, a[:, j], b[:, j])
                    for j, v in enumerate(val_names)],
    }
    if table is not None and base is not None:
        out['overall_split_baseline'] = _split_baseline(table, base, pair)
    return out


def plot_delta_spearman(doc, path, pair, dpi=130):
    """The agreement figure: one scatter, then a bar per corpus and per val.

    x and y are both `arm - baseline`, so the origin is "neither helped" and the
    lower-left quadrant is "both helped". A positive correlation means the two
    selectors are good and bad in the same *places* — which is the claim that
    would let the cheap one stand in for the expensive one — and it is a claim
    about the gains, not about the losses, because a raw test loss is dominated
    by the cell rather than by the selector.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    agr = doc['delta_spearman']
    delta = doc['_delta']
    a, b = delta[pair[0]]['mean'], delta[pair[1]]['mean']
    rows, cols = agr['per_train'], agr['per_val']

    h = max(4.6, 0.19 * max(len(rows), len(cols)) + 2.4)
    fig, axes = plt.subplots(1, 3, figsize=(15.2, h),
                             gridspec_kw={'width_ratios': [1.35, 1, 1]},
                             layout='constrained')

    ax = axes[0]
    ok = np.isfinite(a) & np.isfinite(b)
    ax.axhline(0, lw=.9, color='#999999')
    ax.axvline(0, lw=.9, color='#999999')
    ax.scatter(a[ok], b[ok], s=16, c='#2E7D32', alpha=.6, linewidths=0)
    if ok.any():
        lim = float(np.nanmax(np.abs(np.concatenate([a[ok], b[ok]])))) * 1.1
        ax.plot([-lim, lim], [-lim, lim], ls='--', lw=1, color='#333333')
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
    o, sp = agr['overall'], agr.get('overall_split_baseline')
    ax.set_title('every cell'
                 + (f'\nspearman {o["spearman"]:+.3f}   pearson '
                    f'{o["pearson"]:+.3f}   n={o["n"]}' if o
                    else '\nnot enough cells')
                 + (f'\nwith a disjoint baseline: {sp["spearman"]:+.3f}  '
                    '(the shared baseline inflates the number above)'
                    if sp else ''), fontsize=9)
    ax.set_xlabel(f'{pair[0]} − {doc["baseline"]}   (negative = helped)',
                  fontsize=8)
    ax.set_ylabel(f'{pair[1]} − {doc["baseline"]}   (negative = helped)',
                  fontsize=8)
    ax.grid(alpha=.22)

    for ax, got, what in ((axes[1], rows, 'training corpus'),
                          (axes[2], cols, 'validation block')):
        y = np.arange(len(got))
        v = np.array([g.get('spearman', np.nan) for g in got], float)
        c = ['#4C72B0' if np.isfinite(x) and x >= 0 else '#C44E52' for x in v]
        ax.barh(y, np.nan_to_num(v), height=.72, color=c, alpha=.9)
        ax.axvline(0, lw=.9, color='#333333')
        ax.set_yticks(y)
        ax.set_yticklabels([g['name'] for g in got], fontsize=5.4)
        ax.invert_yaxis()
        ax.set_xlim(-1, 1)
        ax.set_xlabel('spearman', fontsize=8)
        fin = v[np.isfinite(v)]
        ax.set_title(f'within each {what}'
                     + (f'\nmedian {np.median(fin):+.2f}  '
                        f'({int((fin > 0).sum())}/{len(fin)} positive)'
                        if len(fin) else '\nnot enough cells per row'),
                     fontsize=9)
        ax.grid(axis='x', alpha=.22)

    fig.suptitle(f'do {pair[0]} and {pair[1]} help in the same places?   |   '
                 f'model {doc["model"]}   |   both measured as '
                 f'(arm − {doc["baseline"]}) on test {doc["metric"]}'
                 + (f'   |   seeds {doc["seeds"]}'
                    if doc.get('seeds') is not None else ''),
                 fontsize=11)
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return os.path.basename(path)


def plot_case_spearman(doc, path, panel_axis, dpi=130):
    """One paired-gain scatter per fixed train (0) or fixed validation (1)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    agreement = doc['delta_spearman']
    pair = agreement['arms']
    a, b = (doc['_delta'][arm]['mean'] for arm in pair)
    rows = agreement['per_train' if panel_axis == 0 else 'per_val']
    nrow, ncol = _grid_shape(len(rows))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.5*ncol, 3.0*nrow+1),
                             squeeze=False, layout='constrained')
    for i, row in enumerate(rows):
        ax = axes.flat[i]
        x = a[i, :] if panel_axis == 0 else a[:, i]
        y = b[i, :] if panel_axis == 0 else b[:, i]
        ok = np.isfinite(x) & np.isfinite(y)
        ax.axhline(0, color='#aaaaaa', lw=.7)
        ax.axvline(0, color='#aaaaaa', lw=.7)
        ax.scatter(x[ok], y[ok], s=26, color='#2E7D32', alpha=.8)
        if ok.any():
            lim = max(1e-12, float(np.max(np.abs(np.r_[x[ok], y[ok]])))*1.15)
            ax.plot([-lim, lim], [-lim, lim], '--', color='#777777', lw=.8)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
        if row.get('spearman') is None:
            note = f"Spearman undefined | n={row['n']}\n{row['reason']}"
        else:
            note = f"Spearman {row['spearman']:+.3f} | p={row['p']:.3g} | n={row['n']}"
        ax.set_title(row['name']+'\n'+note, fontsize=7)
        ax.set_xlabel(f"{pair[0]} − {doc['baseline']} test {doc['metric']}", fontsize=7)
        ax.set_ylabel(f"{pair[1]} − {doc['baseline']} test {doc['metric']}", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(rows):]:
        ax.set_visible(False)
    setting = 'one training source, all validation sources' if panel_axis == 0 else 'one validation source, all training sources'
    fig.suptitle(f"{setting}\n{doc['model']} | {doc['summary']} checkpoint | "
                 f"{pair[0]} vs {pair[1]} | negative delta = improvement", fontsize=11)
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return os.path.basename(path)


def write_case_spearman(doc, root):
    """Export overall and per-case statistics beside the matrix JSON."""
    agreement = doc.get('delta_spearman')
    if not agreement:
        return None
    pair = agreement['arms']
    fields = ['model', 'summary', 'test_metric', 'baseline', 'x_arm', 'y_arm',
              'scope', 'name', 'spearman', 'p', 'pearson', 'n', 'reason']
    path = os.path.join(root, f"matrix_spearman_cases__{doc['tag']}.csv")
    with open(path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        overall = agreement['overall']
        if overall is None:
            x, y = (np.asarray(doc['delta'][arm], dtype=float) for arm in pair)
            n = int((np.isfinite(x) & np.isfinite(y)).sum())
            overall = {'n': n, 'reason': 'fewer than 4 paired cells' if n < 4 else
                       'constant gains for one or both methods'}
        for scope, rows in [('overall', [dict(name='all cells', **overall)]),
                            ('fixed_train', agreement['per_train']),
                            ('fixed_val', agreement['per_val'])]:
            for row in rows:
                writer.writerow({'model': doc['model'], 'summary': doc['summary'],
                                 'test_metric': doc['metric'], 'baseline': doc['baseline'],
                                 'x_arm': pair[0], 'y_arm': pair[1], 'scope': scope, **row})
    return path


def plot_delta_spearman_overall(doc, path, pair, dpi=150):
    """Only the overall cell-level agreement scatter, with no side panels."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    agr = doc['delta_spearman']
    delta = doc['_delta']
    a, b = delta[pair[0]]['mean'], delta[pair[1]]['mean']
    ok = np.isfinite(a) & np.isfinite(b)

    fig, ax = plt.subplots(figsize=(6.6, 6.2), layout='constrained')
    ax.axhline(0, lw=.9, color='#999999')
    ax.axvline(0, lw=.9, color='#999999')
    ax.scatter(a[ok], b[ok], s=32, c='#2E7D32', alpha=.75, linewidths=0)
    if ok.any():
        lim = max(1e-12, float(np.nanmax(
            np.abs(np.concatenate([a[ok], b[ok]])))) * 1.1)
        ax.plot([-lim, lim], [-lim, lim], ls='--', lw=1,
                color='#333333')
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)

    overall = agr.get('overall')
    split = agr.get('overall_split_baseline')
    subtitle = ('not enough cells' if not overall else
                f'spearman {overall["spearman"]:+.3f}   '
                f'pearson {overall["pearson"]:+.3f}   n={overall["n"]}')
    if split:
        subtitle += (f'\ndisjoint-baseline spearman '
                     f'{split["spearman"]:+.3f}   n={split["n"]}')
    ax.set_title('Do the proxy and selector help in the same cells?\n' + subtitle,
                 fontsize=11)
    ax.set_xlabel(f'{pair[0]} − {doc["baseline"]} test {doc["metric"]}\n'
                  '(negative = improved)', fontsize=9)
    ax.set_ylabel(f'{pair[1]} − {doc["baseline"]} test {doc["metric"]}\n'
                  '(negative = improved)', fontsize=9)
    ax.grid(alpha=.22)
    fig.suptitle(f'{doc["summary"]} checkpoint   |   model {doc["model"]}   |   '
                 f'test {doc["test"]}', fontsize=10)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return os.path.abspath(path)


def draw(doc, root, dpi=130, free_y=False):
    """All five figures, named after the backbone they describe.

    The model is a directory level *inside* each cell, so one grid holds one set
    of results per backbone and `matrix` is run once per backbone. The figures
    therefore carry the model in their filename and in their title: a test MSE
    is not comparable across architectures, and seven files called
    `matrix_by_train.png` would be seven overwrites of each other.
    """
    table, delta = doc['_table'], doc['_delta']
    fig_dir = os.path.join(root, 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    tn, vn = doc['trains'], doc['vals']
    base, metric, t, m = (doc['baseline'], doc['metric'], doc['test'],
                          doc['model'])
    # Keep the summary in the name so the artifact states exactly what it plots.
    tag = doc['tag']
    seed_note = (f'   |   seeds {doc["seeds"]}'
                 if doc.get('seeds') is not None else '')
    what = (f'model {m}   |   test {metric} of the {doc["summary"]}-epoch '
            f'model   |   test {t}{seed_note}')
    ordering = doc.get('ordering', {}).get('metric', 'config')
    order_note = ('' if ordering == 'config' else
                  f' (increasing {"MMD²" if ordering == "mmd" else "Wasserstein W₂"} to test)')
    what += order_note
    made = [
        _panels(table, tn, vn,
                os.path.join(fig_dir, f'matrix_by_train__{tag}.png'),
                0, base,
                'one panel per TRAINING CORPUS — every validation block along x'
                f'\n{what}   |   {len(tn)} corpora × {len(vn)} vals',
                'validation block' + order_note, f'test {metric}', not free_y, dpi),
        _panels(table, vn, tn,
                os.path.join(fig_dir, f'matrix_by_val__{tag}.png'),
                1, base,
                'one panel per VALIDATION BLOCK — every training corpus along x'
                f'\n{what}   |   {len(vn)} vals × {len(tn)} corpora',
                'training corpus' + order_note, f'test {metric}', not free_y, dpi),
    ]
    if not delta:
        return made

    # The same two layouts, on the quantity the guided arms are about: what
    # guiding bought over the null selector in that cell. The raw loss is mostly
    # the cell — how hard this corpus and this test block are together — and
    # every arm in the cell pays it, so a 2% selection effect is a wiggle on a
    # line whose shape is something else entirely. Subtracting the baseline
    # leaves the effect and nothing else, and puts every panel on one axis
    # around zero.
    dwhat = (f'model {m}   |   (arm − {base}) on test {metric}, '
             f'{doc["summary"]} epoch   |   test {t}{seed_note}')
    made += [
        _panels(delta, tn, vn,
                os.path.join(fig_dir, f'matrix_delta_by_train__{tag}.png'),
                0, base,
                'GAIN OVER BASELINE, one panel per TRAINING CORPUS — every '
                f'validation block along x\n{dwhat}   |   below 0 = guiding '
                f'beat {base}',
                'validation block' + order_note, f'test {metric} − {base}', not free_y, dpi,
                hline=0.0),
        _panels(delta, vn, tn,
                os.path.join(fig_dir, f'matrix_delta_by_val__{tag}.png'),
                1, base,
                'GAIN OVER BASELINE, one panel per VALIDATION BLOCK — every '
                f'training corpus along x\n{dwhat}   |   below 0 = guiding '
                f'beat {base}',
                'training corpus' + order_note, f'test {metric} − {base}', not free_y, dpi,
                hline=0.0),
    ]
    if doc.get('delta_spearman'):
        made.append(plot_delta_spearman(
            doc, os.path.join(fig_dir, f'matrix_delta_spearman__{tag}.png'),
            doc['delta_spearman']['arms'], dpi))
        for axis, suffix in [(0, 'by_train'), (1, 'by_val')]:
            made.append(plot_case_spearman(
                doc, os.path.join(fig_dir, f'matrix_spearman_{suffix}__{tag}.png'), axis, dpi))
    return made


# ---------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------

def print_summary(doc):
    table, base = doc['_table'], doc['baseline']
    line = '=' * 78
    n_t, n_v = len(doc['trains']), len(doc['vals'])
    print(f'\n{line}\nGRID: {n_t} corpora x {n_v} val blocks   '
          f'model {doc["model"]}   {doc["key"]}\n{line}', flush=True)
    filled = int(np.isfinite(table[base]['mean']).sum()) if base in table else 0
    print(f'  {doc["n_cells_read"]} of {n_t * n_v} cells read'
          f'   ({filled} with a {base} run)'
          + (f'   {len(doc["holes"])} with nothing on disk'
             if doc['holes'] else ''), flush=True)
    print(f'\n  {"arm":<12}{"mean loss":>12}{"vs " + base:>11}'
          f'{"cells won":>12}', flush=True)
    for arm in table:
        g, w = gain(table, arm, base), wins(table, arm, base)
        print(f'  {arm:<12}{np.nanmean(table[arm]["mean"]):>12.5f}'
              f'{(f"{g:+.2f}%" if g is not None else "-"):>11}'
              f'{(f"{w[0]}/{w[1]}" if w else "-"):>12}', flush=True)
    agr = doc.get('delta_spearman')
    if agr and agr.get('overall'):
        o, (x, y) = agr['overall'], agr['arms']
        pos = [g['spearman'] for g in agr['per_train'] if g.get('spearman') is not None]
        sp = agr.get('overall_split_baseline')
        print(f'\n  do ({x} − {base}) and ({y} − {base}) agree cell by cell?'
              f'\n    spearman {o["spearman"]:+.3f}   pearson '
              f'{o["pearson"]:+.3f}   (n={o["n"]} cells)'
              + (f'\n    on a disjoint baseline: {sp["spearman"]:+.3f}  '
                 f'(n={sp["n"]}) — the gap is the shared-baseline artefact'
                 if sp else '')
              + (f'\n    within a corpus: median {np.median(pos):+.3f}, '
                 f'{sum(1 for v in pos if v > 0)}/{len(pos)} positive'
                 if pos else ''), flush=True)
    print(line, flush=True)


def run(doc, cfg, out_dir=None, trains=None, vals=None, arms=None, seeds=None,
        summary=None, baseline='random', delta_arms=None, max_trains=None,
        max_vals=None, dpi=130, free_y=False, sort_by='auto'):
    """Read every cell of the grid, then draw it panelled both ways round."""
    root = out_dir or os.path.join(os.path.dirname(cfg.shared_dir), '_sweep')
    io.ensure(root)
    metric = cfg.report['metric']
    summary = summary or cfg.report.get('summary', 'selected')
    key = summary_key(summary, metric)

    seeds = sorted(set(int(s) for s in seeds)) if seeds is not None else None
    tn, vn, rows, missing = read_grid(doc, trains, vals, max_trains, max_vals,
                                      summary, seeds)
    available = {r['arm'] for got in rows.values() for r in got['runs']}
    use = set(arms) if arms else available
    if sort_by == 'auto':
        # An explicit agreement pair identifies the comparison being plotted.
        comparison = set(delta_arms) if delta_arms else use
        metrics = [metric for metric in ('mmd', 'wasserstein')
                   if any(proxy in comparison for proxy in
                          (metric + '_val', metric + '_val_no_window_norm',
                           metric + '_val_history_norm'))]
        if not metrics and 'mmd_batch' in comparison:
            metrics = ['mmd']
    elif sort_by == 'config':
        metrics = []
    elif sort_by in ('mmd', 'wasserstein'):
        metrics = [sort_by]
    else:
        raise ValueError('sort_by must be auto, config, mmd, or wasserstein')
    scores, definition = (matrix_order.measure(doc, cfg, tn, vn, metrics, root)
                          if metrics else ({}, {}))
    made = {}
    for ordering in metrics or [None]:
        trains_ordered = matrix_order.ordered(tn, 'train', ordering, scores) if ordering else tn
        vals_ordered = matrix_order.ordered(vn, 'val', ordering, scores) if ordering else vn
        ordering_info = {'metric': ordering or 'config', 'direction': 'ascending',
                         **definition,
                         'train_distances': {t: scores[('train', t)][ordering] for t in trains_ordered}
                                            if ordering else {},
                         'val_distances': {v: scores[('val', v)][ordering] for v in vals_ordered}
                                          if ordering else {}}
        destination = (os.path.join(root, 'comparisons', ordering + '_val',
                                   slug(str(cfg.model.get('name', 'cats'))))
                       if len(metrics) > 1 else root)
        pair = delta_arms
        if pair is None and ordering:
            proxy = ordering + '_val'
            if proxy not in use and proxy + '_no_window_norm' in use:
                proxy += '_no_window_norm'
            elif proxy not in use and proxy + '_history_norm' in use:
                proxy += '_history_norm'
            if 'greats' in use and proxy in use:
                pair = ['greats', proxy]
        made[ordering or 'config'] = _write_matrix(
            cfg, destination, trains_ordered, vals_ordered, rows, missing,
            key, arms, seeds, summary, baseline, pair, dpi, free_y, ordering_info)
    return next(iter(made.values())) if len(made) == 1 else made


def _write_matrix(cfg, root, tn, vn, rows, missing, key, arms, seeds, summary,
                  baseline, delta_arms, dpi, free_y, ordering):
    io.ensure(root)
    metric = cfg.report['metric']
    table = tabulate(tn, vn, rows, key, arms)
    if baseline not in table:
        baseline = list(table)[0]
        print(f'  note: no `random` arm in these cells — everything is read '
              f'against `{baseline}` instead', flush=True)
    delta = delta_table(table, baseline)
    # The pair the agreement figure is about: the proxy and the selector it is
    # a proxy for, when both are there; otherwise the first two guided arms.
    pair = [a for a in ('greats', 'mmd_val') if a in delta] \
        if all(a in delta for a in ('greats', 'mmd_val')) else list(delta)[:2]
    if delta_arms:
        miss = [a for a in delta_arms if a not in delta]
        if miss:
            raise SystemExit(f'--delta_arms {miss}: not in these results '
                             f'(have {list(delta)})')
        pair = list(delta_arms)[:2]
    agreement = (delta_agreement(delta, pair, tn, vn, table, baseline)
                 if len(pair) == 2 else None)

    model = str(cfg.model.get('name', 'cats'))
    tag = f'{slug(model)}__{summary}'
    if seeds is not None:
        tag += '__seeds' + '-'.join(map(str, seeds))
    out = {
        'model': model,
        'metric': metric, 'summary': summary, 'key': key,
        'seeds': seeds, 'tag': tag,
        'baseline': baseline, 'arms': list(table),
        'test': sel_name(cfg.test_sel),
        'trains': tn, 'vals': vn, 'ordering': ordering,
        'n_cells_read': len(rows),
        'holes': missing,
        'loss': {a: table[a]['mean'].tolist() for a in table},
        'std': {a: table[a]['std'].tolist() for a in table},
        'n_seeds': {a: table[a]['n'].tolist() for a in table},
        'delta': {a: delta[a]['mean'].tolist() for a in delta},
        'delta_std': {a: delta[a]['std'].tolist() for a in delta},
        'delta_spearman': agreement,
        'gain_vs_baseline_pct': {
            a: {'overall': gain(table, a, baseline),
                'per_train': _list(gain(table, a, baseline, axis=1)),
                'per_val': _list(gain(table, a, baseline, axis=0)),
                'cells_won': wins(table, a, baseline)}
            for a in table if a != baseline},
    }
    p = io.write(root, f'matrix__{tag}.json', out)
    write_case_spearman(out, root)
    out['_table'] = table          # arrays for the figures; not part of the file
    out['_delta'] = delta
    print_summary(out)
    if missing:
        print(f'\n  {len(missing)} cell(s) with nothing to read:', flush=True)
        for m in missing[:10]:
            print(f'    [{m["cell"]}] {m["train"]} | val {m["val"]}\n'
                  f'        {m["why"]}', flush=True)
        if len(missing) > 10:
            print(f'    ... {len(missing) - 10} more, listed in matrix.json',
                  flush=True)
    try:
        made = draw(out, root, dpi, free_y)
        print('\nfigures: ' + ', '.join(os.path.join(root, 'figures', m)
                                        for m in made), flush=True)
    except ImportError as e:
        print(f'(no figures: {e})', flush=True)
    print(f'matrix -> {p}', flush=True)
    return out


def _list(a):
    if a is None:
        return None
    return [None if not np.isfinite(v) else float(v) for v in np.atleast_1d(a)]
