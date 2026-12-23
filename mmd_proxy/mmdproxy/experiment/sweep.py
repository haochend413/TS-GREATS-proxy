"""A grid of experiments, and the question only a grid can answer.

One experiment answers "is the MMD subset the same choice as GREATS *here*".
That is one corpus, one val block, one number per arm — and a single cell can
agree by luck, or disagree because of one awkward corpus. The claim worth making
is about the relationship holding *across* settings, and that needs a grid:

    sweep.train = [corpus, corpus, ...]      each cell is one (train, val) pair
    sweep.val   = [val block, val block,...] on the one fixed test block
    study.test  = the target

Every cell is an ordinary single-triple experiment — same stages, same files,
its own directory named after its own triple — so nothing here duplicates the
per-cell logic. What this adds is the enumeration, and an aggregate that reads
the cells against each other:

    across cells, does the gain mmd_val delivers track the gain greats delivers?

That correlation is the proxy hypothesis stated at the level anyone would act
on. A cell-level agreement of +2% vs +2% is an anecdote; forty cells whose gains
line up on a diagonal is a finding, and forty cells scattered around zero is the
opposite finding — which is equally worth having, and is invisible from any
single cell.

Cost, and the cheap half
------------------------
Cells multiply: 10 corpora x 10 vals is 100 cells, and at 6 arms x 3 seeds that
is 1,800 training runs. The `gap` and `subset` stages are not in that budget —
they build no model — so the recommended order is to sweep those over the whole
grid first (cheap, no GPU), read `sweep_offline.png`, and then spend the GPU on
the cells that turned out to have something to measure:

    run.py sweep --config configs/grid_study.json --stages gap subset
    run.py sweep --config configs/grid_study.json --stages train report \\
        --cells 0 7 12 31 --arms random greats mmd_val
"""

import copy
import itertools
import os
import time
from datetime import datetime, timezone

import numpy as np

from ..config import Config
from ..data import build_bundle
from ..spec import parse_sel, parse_train, resolve_span, sel_name
from . import gap as gap_stage
from . import io
from . import last_eval as last_eval_stage
from . import probe as probe_stage
from . import report as report_stage
from . import subset as subset_stage
from . import train as train_stage


# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------

def _axis(doc, key):
    """One sweep axis as a list of raw selector specs.

    `sweep.train` entries are each a *whole corpus* for one cell — which may
    itself be a list, when a cell trains on a mixture. `study.train` cannot be
    reused for this: there a list already means "one mixed corpus", and
    overloading it would make `[["ETTh1","OT"],["ETTh2","OT"]]` ambiguous
    between two cells and one two-source cell.
    """
    got = (doc.get('sweep') or {}).get(key)
    if got is None:
        got = (doc.get('study') or {}).get(key)
        if got is None:
            raise SystemExit(
                f'no sweep.{key} and no study.{key}. A sweep file declares '
                f'"sweep": {{"train": [...], "val": [...]}} — one entry per cell '
                '— and "study": {"test": [...]} for the fixed target.')
        return [got]
    if not isinstance(got, (list, tuple)) or not got:
        raise SystemExit(f'sweep.{key} must be a non-empty list, one entry per cell')
    return list(got)


def cells(doc):
    """[(index, name, cell doc)] for the full cross product of the sweep axes."""
    trains, vals = _axis(doc, 'train'), _axis(doc, 'val')
    out = []
    for i, (t, v) in enumerate(itertools.product(trains, vals)):
        cell = copy.deepcopy(doc)
        cell.pop('sweep', None)
        cell.setdefault('study', {})
        cell['study']['train'] = t
        cell['study']['val'] = v
        # The cell's own name, so a per-cell log line says which cell it is
        # without the reader decoding a directory slug.
        tn = '+'.join(sel_name(s) for s in parse_train(t))
        vn = sel_name(parse_sel(v, 'val'))
        cell['name'] = f'{tn} | val {vn}'
        out.append((i, cell['name'], cell))
    return out


def select_cells(all_cells, indices=None, trains=None, vals=None, limit=None):
    """The subset of the grid this invocation runs.

    Three filters, because a grid is split three ways in practice: by index (to
    hand a list of cells to one GPU), by corpus, and by val block.
    """
    got = list(all_cells)
    if indices:
        want = set(int(i) for i in indices)
        bad = want - {i for i, _, _ in got}
        if bad:
            raise SystemExit(f'--cells {sorted(bad)}: out of range '
                             f'(0..{len(got) - 1})')
        got = [c for c in got if c[0] in want]
    if trains:
        got = [c for c in got if any(t in c[1].split(' | ')[0] for t in trains)]
    if vals:
        got = [c for c in got if any(v in c[1].split('val ')[-1] for v in vals)]
    if limit:
        got = got[:int(limit)]
    if not got:
        raise SystemExit('no cells left after filtering')
    return got


# ---------------------------------------------------------------------------
# One kernel for the whole grid
# ---------------------------------------------------------------------------

def _axis_sels(doc):
    """(train selectors, val selectors, test selector) over the *whole* grid."""
    trains = [s for spec in _axis(doc, 'train') for s in parse_train(spec)]
    vals = [parse_sel(spec, 'val') for spec in _axis(doc, 'val')]
    test = parse_sel((doc.get('study') or {}).get('test'), 'test')
    return trains, vals, test


def grid_held_out(doc):
    """{dataset: [block, ...]} — every block any cell of the grid scores on.

    The scaler for a series is fit on the blocks that series is *not* evaluated
    on, which is the leakage guard. Left to the cell, that set depends on which
    val the cell drew: a cell whose val lands on the test dataset holds out one
    block more than its neighbours, fits a different mean and variance, and
    reports a different MSE for identical weights — measured at +0.53% on the
    shipped grid, applied uniformly to one whole column of it.

    Computing the union here makes the excluded set a property of the study
    rather than of the cell, so a series has one scaler everywhere and the cells
    are comparable. Nothing is leaked that was not already held out somewhere:
    a block that is some cell's val simply stops informing the units in the
    other cells too.
    """
    trains, vals, test = _axis_sels(doc)
    from ..config import DEFAULTS, _merge
    n_blocks = _merge(DEFAULTS['data'], doc.get('data') or {})['n_blocks']
    out = {}
    for sel, what in [(v, 'val') for v in vals] + [(test, 'test')]:
        a, b = resolve_span(sel, n_blocks, what)
        out.setdefault(sel.data, set()).update(range(a, b))
    # Whatever the config already asks for is kept: a study can hold out more.
    for k, v in ((doc.get('data') or {}).get('held_out') or {}).items():
        out.setdefault(str(k), set()).update(int(b) for b in v)
    return {k: sorted(v) for k, v in sorted(out.items())}


def grid_gamma(doc, root, force=False):
    """The RBF bandwidth for every cell of the grid, fitted once over all of it.

    `gap` fits a bandwidth per cell when `distance.gamma` is unset — from that
    cell's corpus and validation alone. Across a grid that is the one thing the
    package's own conventions forbid: every MMD in the study is then measured
    with a different ruler, `sweep_gap.png` ranks corpora partly by their own
    bandwidths, and — worse than any figure — the subset `mmd_val` trains on is
    chosen under a kernel that differs from cell to cell, so the arm is not the
    same method in two cells of one grid.

    So it is fitted here instead, over the pooled windows of every corpus and
    candidate validation block, and written into each cell's config. Test is not
    loaded. Two
    properties make it safe to run this in eight shards at once:

      * it is deterministic — the same selectors in the same order, one seed —
        so every shard computes the same number whether or not they share a file;
      * it is cached in `_sweep/kernel.json` and reused, so the cost is paid
        once per results directory rather than once per cell.

    A config that pins `distance.gamma` skips all of this, which is what the
    thin grid configs do: a bandwidth fitted over a *larger* corpus pool than
    this grid is strictly better, and pinning it is how you carry one ruler
    across several studies.
    """
    d = doc.get('distance') or {}
    if d.get('gamma') is not None:
        return float(d['gamma']), 'pinned in the config'
    if (doc.get('data') or {}).get('prepared_root'):
        import json
        from pathlib import Path
        from ..data.prepared import load_manifest, prepared_representations
        manifest = load_manifest(doc['data']['prepared_root'])
        saved = json.loads((Path(doc['data']['prepared_root']) / manifest['config_file']).read_text())
        if all(d.get(k, default) == saved['distance'].get(k, default)
               for k, default in (('repr', 'revin'), ('on', 'xy'))):
            return float(manifest['gamma']), 'fitted during data generation'
        # Prepared arrays contain dataset-scaled values, not representations.
        # A representation change can reuse the arrays, but not their old
        # automatically fitted kernel bandwidth.
        from ..distance import shared_gamma
        trains, vals, _ = _axis_sels(doc)
        key = {'prepared_id': manifest['dataset_id'],
               'repr': d.get('repr', 'revin'), 'on': d.get('on', 'xy'),
               'pool': d.get('pool', 2000), 'seed': d.get('seed', 0), 'cap': 4000,
               'selectors': [sel_name(x) for x in trains + vals]}
        cached = io.read(root, 'kernel.json')
        if cached and not force and cached.get('key') == key:
            return float(cached['gamma']), f'cached in {io.path(root, "kernel.json")}'
        reps = [R for selectors, role in ((trains, 'train'), (vals, 'val'))
                for _, R in prepared_representations(selectors, role, doc, key['pool'])]
        gamma = float(shared_gamma(reps, key['seed'], cap=key['cap']))
        io.ensure(root)
        io.write(root, 'kernel.json', {'gamma': gamma, 'key': key,
                                     'n_fitted_on': len(reps), 'skipped': []})
        return gamma, 'fitted on prepared train + validation with the new representation'

    from ..data.series import load_series
    from ..data.windows import MultiSpanDataset, SpanDataset
    from ..distance import finite_rows, represent, shared_gamma

    from ..config import DEFAULTS, _merge

    trains, vals, test = _axis_sels(doc)
    # The geometry straight from the document, not through a Config: a Config
    # needs a resolved study.train/val, and this runs before there are cells.
    geom = _merge(DEFAULTS['data'], doc.get('data') or {})
    key = {
        'repr': d.get('repr', 'revin'), 'on': d.get('on', 'xy'),
        'pool': d.get('pool', 2000), 'seed': d.get('seed', 0), 'cap': 4000,
        'geometry': {k: geom[k] for k in ('n_blocks', 'seq_len', 'pred_len',
                                          'scale', 'context')},
        'selectors': [sel_name(x) for x in trains + vals],
    }
    cached = io.read(root, 'kernel.json')
    if cached and not force and cached.get('key') == key:
        return float(cached['gamma']), f'cached in {io.path(root, "kernel.json")}'

    # Blocks anything in the grid is evaluated on, held out of every scaler, so
    # the kernel is fitted on the same units training will use.
    held = {}
    for sel, what in [(v, 'val') for v in vals] + [(test, 'test')]:
        a, b = resolve_span(sel, geom['n_blocks'], what)
        held.setdefault(sel.data, set()).update(range(a, b))

    print(f'  fitting one kernel over {len(trains)} corpora + {len(vals)} vals '
          '(test remains unopened) ...', flush=True)
    reps, skipped = [], []
    for sel, what in ([(x, 'train') for x in trains] +
                      [(v, 'val') for v in vals]):
        name = sel_name(sel)
        try:
            ser = load_series(sel.data, sel.channel, geom['path'],
                              geom['cache_dir'], n_blocks=geom['n_blocks'],
                              exclude=held.get(sel.data, ()),
                              scale=(geom['scale'] != 'none'))
            a, b = resolve_span(sel, len(ser['blocks']), what)
            ds = MultiSpanDataset([
                SpanDataset(ser['values'], ser['stamps'], ser['blocks'][i],
                            geom['seq_len'], geom['label_len'], geom['pred_len'],
                            geom['context'])
                for i in range(a, b)])
            W = ds.window_array(on=key['on'], pool=key['pool'])
            R, _ = finite_rows(represent(W, key['repr']))
            if len(R) < 8:
                raise SystemExit(f'only {len(R)} usable windows')
            reps.append(R)
        except (SystemExit, Exception) as e:
            skipped.append({'name': name, 'why': str(e).splitlines()[0]})
    if not reps:
        raise SystemExit('could not fit a grid kernel: no axis entry loaded')
    # `shared_gamma`'s default cap is 400 pooled windows *in total*, which a
    # three-way per-cell fit spends well and a 63-way grid fit does not: it
    # leaves 6 windows per series, and the median heuristic then moves +-7.7%
    # with the seed. The kernel is deterministic either way — every cell gets
    # the same number — but it should not be a coin flip which number. 4,000
    # points brings the seed spread under 2% and keeps the pairwise matrix
    # (4000 x 4000, float64) at ~128 MB.
    gamma = float(shared_gamma(reps, key['seed'], cap=max(400, 4000)))
    io.ensure(root)
    io.write(root, 'kernel.json', {'gamma': gamma, 'key': key,
                                   'n_fitted_on': len(reps), 'skipped': skipped})
    if skipped:
        print(f'  ({len(skipped)} axis entries could not be loaded and are not '
              'in the kernel fit; they are listed in kernel.json)', flush=True)
    return gamma, f'fitted over {len(reps)} of {len(trains) + len(vals)} train/val entries'


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

STAGES = ('gap', 'subset', 'train', 'last_eval', 'probe', 'report')


def _results_root(cell_doc):
    """The results root a cell lands under, without building its Bundle."""
    return os.path.dirname(Config(cell_doc).shared_dir)


def run(doc, stages=('gap', 'subset'), indices=None, trains=None, vals=None,
        limit=None, dry_run=False, arms=None, seeds=None, states=('init', 1, 5),
        probe_batches=40, force=False, log_every=0, no_distribution=False,
        keep_going=True, plot_every=1, resume=False):
    """Run a sweep with an automatic append-only console log."""
    chosen = select_cells(cells(doc), indices, trains, vals, limit)
    if not chosen:
        raise SystemExit('no sweep cells matched the requested filters')
    root = os.path.join(_results_root(chosen[0][2]), '_sweep')
    io.ensure(root)
    log_path = io.path(root, 'run.log')
    try:
        with io.tee_output(log_path):
            print(f'\n--- sweep invocation {datetime.now(timezone.utc).isoformat()} ---',
                  flush=True)
            print(f'live log -> {log_path}', flush=True)
            return _run(doc, stages, indices, trains, vals, limit, dry_run,
                        arms, seeds, states, probe_batches, force, log_every,
                        no_distribution, keep_going, plot_every, resume,
                        chosen, root)
    except BaseException as e:
        # KeyboardInterrupt is deliberately included: a monitor should say the
        # run stopped instead of leaving a permanently "running" status file.
        status = io.read(root, 'status.json') or {}
        if status.get('state') == 'running':
            state = 'interrupted' if isinstance(e, KeyboardInterrupt) else 'failed'
            status.update(state=state, updated_at=_now(),
                          error=f'{type(e).__name__}: {e}')
            io.write(root, 'status.json', status)
        raise


def _now():
    return datetime.now(timezone.utc).isoformat()


def _run(doc, stages=('gap', 'subset'), indices=None, trains=None, vals=None,
         limit=None, dry_run=False, arms=None, seeds=None, states=('init', 1, 5),
         probe_batches=40, force=False, log_every=0, no_distribution=False,
         keep_going=True, plot_every=1, resume=False, chosen=None, root=None):
    """Run `stages` over the selected cells, then write the aggregate."""
    bad = [s for s in stages if s not in STAGES]
    if bad:
        raise SystemExit(f'unknown stage(s) {bad}; have {list(STAGES)}')
    chosen = chosen or select_cells(cells(doc), indices, trains, vals, limit)

    n_arms = len(arms or (doc.get('selection') or {}).get('arms') or [])
    n_seeds = len(seeds or (doc.get('training') or {}).get('seeds') or [0])
    print(f'{len(chosen)} cell(s)   stages {list(stages)}', flush=True)
    if 'train' in stages:
        print(f'  -> {len(chosen) * n_arms * n_seeds} training runs '
              f'({n_arms} arms x {n_seeds} seeds x {len(chosen)} cells)',
              flush=True)
    for i, name, _ in chosen:
        print(f'  [{i:>3}] {name}', flush=True)
    if dry_run:
        return None

    # One kernel for the grid, before any cell is measured. Every stage that
    # scores anything reads `distance.gamma`, so setting it here is what makes
    # two cells of this grid comparable — and what makes `mmd_val` the same
    # method in all of them.
    root = root or os.path.join(_results_root(chosen[0][2]), '_sweep')
    started = time.time()
    live = {
        'state': 'running', 'started_at': _now(), 'updated_at': _now(),
        'pid': os.getpid(), 'stages': list(stages),
        'arms': list(arms or (doc.get('selection') or {}).get('arms') or []),
        'seeds': list(seeds or (doc.get('training') or {}).get('seeds') or [0]),
        'cells_requested': [i for i, _, _ in chosen],
        'cells_total': len(chosen), 'cells_completed': 0, 'cells_failed': 0,
        'training_runs_total': (len(chosen) * n_arms * n_seeds
                                if 'train' in stages else 0),
        'training_runs_completed': 0, 'current': None,
        'failures': [], 'log': io.path(root, 'run.log'),
        'sweep_json': io.path(root, 'sweep.json'),
        'figures_dir': io.path(root, 'figures'),
    }

    def save_live(**updates):
        live.update(updates)
        live['updated_at'] = _now()
        live['elapsed_seconds'] = round(time.time() - started, 1)
        io.write(root, 'status.json', live)

    save_live()
    gamma, how = grid_gamma(doc, root, force=force)
    print(f'  gamma = {gamma:.6g}   [{how}]', flush=True)
    # One scaler per series for the whole grid, for the same reason.
    held = grid_held_out(doc)
    print('  held out of every scaler: '
          + ', '.join(f'{k} {v}' for k, v in held.items()), flush=True)
    for _, _, cell in chosen:
        cell.setdefault('distance', {})['gamma'] = gamma
        cell.setdefault('data', {})['held_out'] = held

    done, failed = [], []
    t0 = time.time()
    for n, (i, name, cell) in enumerate(chosen, 1):
        print(f'\n{"=" * 74}\n[cell {i}]  {name}   ({n}/{len(chosen)})\n{"=" * 74}',
              flush=True)
        try:
            save_live(current={'cell': i, 'name': name, 'stage': 'setup'})
            cfg = Config(cell)
            io.ensure(cfg.out_dir)
            io.ensure(cfg.shared_dir)
            cfg.save(io.path(cfg.out_dir, 'config.json'))
            bundle = build_bundle(cfg)
            bundle.describe()
            if 'gap' in stages:
                save_live(current={'cell': i, 'name': name, 'stage': 'gap'})
                gap_stage.run(cfg, bundle, force=force)
            if 'subset' in stages:
                save_live(current={'cell': i, 'name': name, 'stage': 'subset'})
                subset_stage.run(cfg, bundle, log_every=log_every, force=force)
            if 'train' in stages:
                def training_progress(event):
                    current = {'cell': i, 'name': name, 'stage': 'train'}
                    current.update(event)
                    if event.get('event') in ('run_completed', 'run_skipped'):
                        live['training_runs_completed'] += 1
                    save_live(current=current)
                train_stage.run(cfg, bundle, cfg.out_dir, arms, seeds,
                                progress=training_progress, resume=resume)
            if 'last_eval' in stages:
                save_live(current={'cell': i, 'name': name,
                                   'stage': 'last_eval'})
                last_eval_stage.run(cfg, bundle, cfg.out_dir, arms, seeds)
            if 'probe' in stages:
                save_live(current={'cell': i, 'name': name, 'stage': 'probe'})
                probe_stage.run(cfg, bundle, cfg.out_dir, None, list(states),
                                probe_batches)
            if 'report' in stages:
                save_live(current={'cell': i, 'name': name, 'stage': 'report'})
                report_stage.run(cfg, bundle, cfg.out_dir, no_distribution)
            done.append((i, name, cfg))
            save_live(cells_completed=len(done), cells_failed=len(failed),
                      current=None)
            if plot_every and len(done) % int(plot_every) == 0:
                aggregate(doc, _done_on_disk(doc), failed, quiet=True)
        except (SystemExit, Exception) as e:
            # One bad cell must not cost the grid — and `Exception`, not just
            # `SystemExit`, because the expensive failures are the unanticipated
            # ones. A sweep is hours of GPU time and the cells are independent;
            # letting a TypeError in one cell's diagnostic discard every cell
            # after it is the worst possible trade. The traceback is printed in
            # full so the bug is still debuggable, and the cell is recorded as
            # failed rather than quietly skipped.
            import traceback
            failed.append((i, name, f'{type(e).__name__}: {e}'))
            live['failures'] = [
                {'cell': ci, 'name': cn, 'error': ce.splitlines()[0]}
                for ci, cn, ce in failed]
            save_live(cells_completed=len(done), cells_failed=len(failed),
                      current=None)
            print(f'\n  CELL {i} FAILED: {type(e).__name__}: {e}', flush=True)
            if not isinstance(e, SystemExit):
                traceback.print_exc()
            if not keep_going:
                raise
    print(f'\n{len(done)} cell(s) done in {(time.time() - t0) / 60:.1f} min'
          + (f', {len(failed)} failed' if failed else ''), flush=True)
    for i, name, why in failed:
        print(f'  [{i}] {name}\n      {why.splitlines()[0]}', flush=True)
    summary = aggregate(doc, _done_on_disk(doc), failed)
    save_live(state=('completed_with_errors' if failed else 'completed'),
              cells_completed=len(done), cells_failed=len(failed), current=None)
    print(f'live status -> {io.path(root, "status.json")}', flush=True)
    return summary


# ---------------------------------------------------------------------------
# The aggregate
# ---------------------------------------------------------------------------

def _cell_row(i, name, cfg):
    """One row of the grid summary, from whichever stage files exist."""
    row = {'cell': i, 'name': name, 'out_dir': cfg.out_dir,
           'shared_dir': cfg.shared_dir}
    g = io.read(cfg.shared_dir, 'gap.json')
    if g:
        m = cfg.distance.get('metric', 'mmd2')
        d = g['distances']
        row['corpus_to_val'] = d['corpus_to_val'][m]['mean']
        # Every metric, with its bootstrap spread, because the gap figure draws
        # one panel per metric and a bar without its error bar invites an
        # ordering the data does not support.
        row['dist'] = {k: {mm: dict(v[mm]) for mm in v}
                       for k, v in d.items() if isinstance(v, dict)}
        row['corpus'] = ((g.get('meta') or {}).get('train') or {}).get('selectors', [None])[0]
        row['test_label'] = (g.get('meta') or {}).get('test')
        row['val_label'] = (g.get('meta') or {}).get('val')
    s = io.read(cfg.shared_dir, 'subsets.json')
    if s:
        for k in ('mmd_val',):
            got = (s.get('subsets') or {}).get(k) or {}
            row[f'{k}_closed_to_val'] = got.get('closed_to_val')
    rep = io.read(cfg.out_dir, 'report.json')
    # Training writes results after every (arm, seed). Prefer their current
    # outcomes over a report that may predate newly trained arms.
    results = io.read(cfg.out_dir, 'results.json')
    outcome = report_stage.outcomes(cfg, results) if results else None
    if outcome:
        rep = dict(rep or {}, outcome=outcome)
    if rep:
        o = rep.get('outcome') or {}
        for arm, cell in (o.get('arms') or {}).items():
            row[f'gain_{arm}'] = cell.get('vs_random_pct')
            row[f'{arm}_mean'] = cell.get('mean')
        p = o.get('proxy') or {}
        row['agree_in_sign'] = p.get('agree_in_sign')
        w = rep.get('windows') or {}
        for run, rows in w.items():
            if run.startswith('greats') and rows:
                last = rows[max(rows)]
                if last.get('mmd_val'):
                    row['window_lift_greats_vs_mmd_val'] = last['mmd_val']['lift']
                if last.get('attr_val'):
                    row['window_lift_greats_vs_attr_val'] = last['attr_val']['lift']
        sb = (rep.get('scores_per_batch') or {})
        for state, cellv in sb.items():
            v = (cellv.get('val') or {}).get('spearman')
            if v:
                row[f'spearman_{state}'] = v['mean']
    return row


def _done_on_disk(doc):
    """All cells with any durable artifact, including earlier invocations."""
    done = []
    for i, name, cell in cells(doc):
        try:
            cfg = Config(cell)
        except SystemExit:
            continue
        present = (io.read(cfg.shared_dir, 'gap.json') is not None
                   or io.read(cfg.shared_dir, 'subsets.json') is not None
                   or io.read(cfg.out_dir, 'results.json') is not None
                   or io.read(cfg.out_dir, 'report.json') is not None)
        if present:
            done.append((i, name, cfg))
    return done


def _corr(rows, a, b):
    """Correlation across cells of two per-cell quantities, when both exist."""
    from scipy import stats
    xy = [(r[a], r[b]) for r in rows
          if r.get(a) is not None and r.get(b) is not None
          and np.isfinite(r[a]) and np.isfinite(r[b])]
    if len(xy) < 4:
        return None
    x, y = np.array([p[0] for p in xy]), np.array([p[1] for p in xy])
    return {'n_cells': len(xy),
            'pearson': float(stats.pearsonr(x, y).statistic),
            'spearman': float(stats.spearmanr(x, y).statistic)}


def aggregate(doc, done, failed=(), out_dir=None, quiet=False):
    """Read every finished cell and write the grid-level answer."""
    if not done:
        return None
    rows = [_cell_row(i, name, cfg) for i, name, cfg in done]
    # shared_dir is <results>/<cell slug>, so one dirname reaches <results> and
    # the grid summary sits beside the cells it summarises.
    root = out_dir or os.path.dirname(done[0][2].shared_dir)
    root = os.path.join(root, '_sweep')
    io.ensure(root)

    d0 = done[0][2].distance
    summary = {
        'n_cells': len(rows),
        # What the figures panel over. `metric` alone by default — the others
        # exist to catch a kernel-specific ranking, which is a one-off check,
        # not something every figure should carry.
        'plot_metrics': (d0.get('plot_metrics')
                         or [d0.get('metric', 'mmd2')]),
        'failed': [{'cell': i, 'name': n, 'error': e.splitlines()[0]}
                   for i, n, e in failed],
        'cells': rows,
        # The grid-level question. `gain_mmd_val` vs `gain_greats` is the one
        # that licenses replacing a GPU run with a numpy computation; the others
        # say whether the offline stages alone could have predicted it, which is
        # what would make the whole grid unnecessary next time.
        'correlations': {
            'mmd_val_gain_vs_greats_gain': _corr(rows, 'gain_mmd_val', 'gain_greats'),
            'mmd_val_no_window_norm_gain_vs_greats_gain': _corr(
                rows, 'gain_mmd_val_no_window_norm', 'gain_greats'),
            'wasserstein_val_no_window_norm_gain_vs_greats_gain': _corr(
                rows, 'gain_wasserstein_val_no_window_norm', 'gain_greats'),
        },
    }
    io.write(root, 'sweep.json', summary)
    if not quiet:
        print_summary(summary)
    try:
        made = draw(summary, root)
        if made and not quiet:
            print('\nfigures: ' + ', '.join(made), flush=True)
    except Exception as e:
        # sweep.json is already written. A grid is hours of GPU and the cells
        # are all on disk; a broken figure must not be what the run exits on.
        import traceback
        print(f'(no figures: {type(e).__name__}: {e})', flush=True)
        traceback.print_exc()
    if not quiet:
        print(f'\nsweep -> {io.path(root, "sweep.json")}', flush=True)
    return summary


def print_summary(s):
    line = '=' * 78
    print(f'\n{line}\nGRID: {s["n_cells"]} cell(s)\n{line}', flush=True)
    rows = s['cells']
    trained = [r for r in rows if r.get('gain_greats') is not None]

    print(f'\n{"cell":>4}  {"setting":<42}{"train→val":>12}', flush=True)
    for r in rows[:40]:
        h = r.get('corpus_to_val')
        print(f'{r["cell"]:>4}  {r["name"][:42]:<42}'
              f'{(f"{h:.5g}" if h is not None else "-"):>12}', flush=True)
    if len(rows) > 40:
        print(f'      ... {len(rows) - 40} more in sweep.json', flush=True)

    if trained:
        print(f'\n{"cell":>4}  {"setting":<42}{"greats":>9}{"mmd_val":>9}'
              f'{"agree":>7}', flush=True)
        for r in trained[:40]:
            print(f'{r["cell"]:>4}  {r["name"][:42]:<42}'
                  f'{r["gain_greats"]:>+8.2f}%'
                  f'{r.get("gain_mmd_val", float("nan")):>+8.2f}%'
                  f'{"  yes" if r.get("agree_in_sign") else "   no":>7}',
                  flush=True)
        agree = sum(1 for r in trained if r.get('agree_in_sign'))
        print(f'\n  {agree}/{len(trained)} cells where the proxy and the '
              'selector move the metric the same way', flush=True)

    print('\nACROSS CELLS', flush=True)
    for k, v in s['correlations'].items():
        if v:
            print(f'  {k:<34} pearson {v["pearson"]:+.3f}   '
                  f'spearman {v["spearman"]:+.3f}   (n={v["n_cells"]})', flush=True)
        else:
            print(f'  {k:<34} not enough finished cells yet', flush=True)
    print(line, flush=True)


def plot_sweep_gap(summary, root, norm='null', top=45):
    """Every corpus's distance to test, on one axis — the grid's `02_gap.png`.

    A horizontal bar per corpus, ranked closest-to-test first, with one panel per
    distance so a ranking that only holds under one kernel is visible as such.

    The val->test distance is drawn as its own *bar*, hatched, below a rule —
    not merely as a line — because it is the same kind of quantity as the others:
    a distance between two window distributions. Reading it off the same axis is
    the only way to say "this foreign corpus is no further from test than the
    validation block itself is", which is the one comparison that decides whether
    a corpus has anything to offer.

    `norm='null'` divides every bar by val->test, so the anchor sits at 1.0 and a
    bar below the dashed line marks a corpus closer to test than the block being
    used to select the model. That also puts the three metrics — which differ by
    orders of magnitude — on one readable axis. `norm='none'` shows the raw
    numbers; sweep.json stores those either way.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = [r for r in summary['cells'] if r.get('dist')]
    if not rows:
        return None
    have = rows[0]['dist'].get('corpus_to_test', {})
    metrics = [m for m in (summary.get('plot_metrics') or ['mmd2']) if m in have]
    if not metrics:
        return None

    key = metrics[0]
    rows = sorted(rows, key=lambda r: r['dist']['corpus_to_test'][key]['mean'])
    # A bar per corpus stops being a figure somewhere around forty rows and
    # becomes a strip you scroll. Past that the closest `top` are drawn — which
    # is the end of the ranking anyone reads — and sweep.json keeps them all.
    total = len(rows)
    rows = rows[:top]
    labels = [r['name'].split(' | ')[0] for r in rows]

    # The in-domain corpus: drawn from the series the test block is cut from, so
    # it is the number every foreign corpus has to beat. Marked, never dropped.
    tmeta = rows[0].get('test_label') or {}
    dom = {i for i, r in enumerate(rows)
           if str(labels[i]).split(':')[0] == str(tmeta.get('data'))}

    # One val bar per distinct val in the grid. A single-val sweep gets one.
    vals = {}
    for r in rows:
        v = (r.get('val_label') or {})
        vals.setdefault(f'{v.get("data")}:{v.get("column")} {v.get("label")}',
                        r['dist']['val_to_test'])
    vnames = sorted(vals, key=lambda k: vals[k][key]['mean'])

    n = len(rows) + len(vnames)
    fig, axes = plt.subplots(1, len(metrics),
                             figsize=(max(7.0, 4.6 * len(metrics)),
                                      0.44 * n + 2.6),
                             squeeze=False, sharey=True, layout='constrained')
    y = np.arange(n)
    for ax, metric in zip(axes[0], metrics):
        mode = 'none' if metric == 'auc' else norm
        null = float(np.mean([r['dist']['val_to_test'][metric]['mean']
                              for r in rows]))
        m = np.array([r['dist']['corpus_to_test'][metric]['mean'] for r in rows]
                     + [vals[v][metric]['mean'] for v in vnames], float)
        e = np.array([r['dist']['corpus_to_test'][metric]['std'] for r in rows]
                     + [vals[v][metric]['std'] for v in vnames], float)
        if mode == 'null':
            den = abs(null) if np.isfinite(null) and abs(null) > 1e-12 else \
                max(float(np.nanmax(np.abs(m))), 1e-12)
            m, e = m / den, e / den
        # Train→test only. corpus→val lives in sweep_val.png and val→test in
        # the `valgap` stage's own figure: three different questions, three
        # figures, rather than one chart carrying all of them at once.
        colors = ['#C44E52' if i in dom else '#4C72B0' for i in range(len(rows))]
        colors += ['#555555'] * len(vnames)
        bars = ax.barh(y, m, height=0.72, xerr=e, color=colors, alpha=.9,
                       error_kw=dict(lw=.7, ecolor='#444444'))
        for b in bars[len(rows):]:
            b.set_hatch('///')
            b.set_edgecolor('#111111')
        if mode == 'null':
            ax.axvline(1.0, ls='--', lw=1.3, color='#333333', alpha=.9)
        ax.axhline(len(rows) - 0.5, color='#333333', lw=.9)
        ax.set_title(f'{metric} to test' + ('' if mode == 'none' else f'  [{mode}]')
                     + ('\n(dashed = val→test)' if mode == 'null' else ''),
                     fontsize=10)
        ax.grid(axis='x', alpha=.25)
        # Log only when every bar is positive and the spread genuinely needs
        # it: an unbiased MMD^2 can be <= 0, and a log axis drops those bars
        # without saying so — worse than a crowded linear one.
        pos = m[np.isfinite(m) & (m > 0)]
        if (mode == 'null' and len(pos) == len(m) and len(pos)
                and float(np.nanmax(m)) / float(pos.min()) > 40):
            ax.set_xscale('log')
        ax.invert_yaxis()

    ticks = [f'{l}  ←in-domain' if i in dom else l for i, l in enumerate(labels)]
    ticks += [f'{v}  →test' for v in vnames]
    axes[0][0].set_yticks(y)
    axes[0][0].set_yticklabels(ticks, fontsize=8)
    for lbl in axes[0][0].get_yticklabels()[len(rows):]:
        lbl.set_fontweight('bold')
    t = rows[0].get('test_label') or {}
    unit = '  ÷ val→test' if norm == 'null' else ''
    fig.suptitle(f'training corpus → test distance{unit}   |   test '
                 f'{t.get("data")}:{t.get("column")} {t.get("label")}'
                 '   (higher = further from the target)'
                 + (f'\nclosest {len(rows)} of {total} corpora'
                    if total > len(rows) else ''))
    p = os.path.join(root, 'figures',
                     'sweep_gap.png' if norm == 'null' else 'sweep_gap_absolute.png')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fig.savefig(p, dpi=140, bbox_inches='tight')
    plt.close(fig)
    return os.path.basename(p)


def plot_sweep_val(summary, root):
    """Does the distance a selector can see predict the distance that matters?

    Every guided arm in this study is aimed at val and scored on test, so the
    whole approach rests on one assumption that is rarely stated and is cheap to
    check: corpus→val and corpus→test have to be *monotonically related* across
    corpora. If they are, picking by val picks correctly by test; if they are
    not, a corpus can be chosen for looking like val while being nothing like
    test, and no selector aimed at val can recover from that.

    One point per corpus, val on x and test on y, with the identity line. Points
    on the diagonal mean val and test are interchangeable as targets. Points
    *below* it are corpora that look further from val than they really are from
    test — val is pessimistic about them; points above are the dangerous ones,
    where val flatters a corpus that is actually far from the target.

    The number in the title is the Spearman correlation across corpora, which is
    the quantity that licenses the substitution — not the Pearson, since only the
    *ordering* has to survive for selection by val to select correctly by test.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy import stats

    rows = [r for r in summary['cells'] if r.get('dist')]
    if not rows:
        return None
    have = rows[0]['dist'].get('corpus_to_test', {})
    metrics = [m for m in (summary.get('plot_metrics') or ['mmd2']) if m in have]
    if not metrics:
        return None

    fig, axes = plt.subplots(1, len(metrics),
                             figsize=(max(5.6, 4.4 * len(metrics)), 5.0),
                             squeeze=False, layout='constrained')
    tmeta = rows[0].get('test_label') or {}
    for ax, metric in zip(axes[0], metrics):
        x = np.array([r['dist']['corpus_to_val'][metric]['mean'] for r in rows])
        y = np.array([r['dist']['corpus_to_test'][metric]['mean'] for r in rows])
        xe = np.array([r['dist']['corpus_to_val'][metric]['std'] for r in rows])
        ye = np.array([r['dist']['corpus_to_test'][metric]['std'] for r in rows])
        dom = [i for i, r in enumerate(rows)
               if r['name'].split(':')[0] == str(tmeta.get('data'))]
        c = ['#C44E52' if i in dom else '#4C72B0' for i in range(len(rows))]
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt='none', ecolor='#BBBBBB', lw=.8)
        ax.scatter(x, y, s=34, c=c, alpha=.9, zorder=3)
        for i, r in enumerate(rows):
            ax.annotate(str(r['cell']), (x[i], y[i]), fontsize=6,
                        xytext=(3, 3), textcoords='offset points')
        lo = min(float(np.nanmin(x)), float(np.nanmin(y)))
        hi = max(float(np.nanmax(x)), float(np.nanmax(y)))
        ax.plot([lo, hi], [lo, hi], ls='--', lw=1, color='#333333')
        # The val->test floor on both axes: below it, a corpus is closer to the
        # target than the val block is, and val has nothing left to tell it.
        null = float(np.mean([r['dist']['val_to_test'][metric]['mean']
                              for r in rows]))
        ax.axhline(null, ls=':', lw=1, color='#C44E52', alpha=.7)
        rho = stats.spearmanr(x, y).statistic if len(x) > 3 else float('nan')
        ax.set_title(f'{metric}\nspearman {rho:+.3f}  (n={len(x)})', fontsize=10)
        ax.set_xlabel('corpus → val   (what the selector sees)')
        ax.grid(alpha=.25)
        # An unbiased MMD^2 sits at or below zero when two samples are
        # indistinguishable, which is a real answer and not a log-scalable one.
        if lo > 0 and hi / lo > 30:
            ax.set_xscale('log')
            ax.set_yscale('log')
    axes[0][0].set_ylabel('corpus → test   (what it is judged on)')
    fig.suptitle('Is val a usable stand-in for test?   dashed = identity, '
                 'dotted = val→test floor')
    p = os.path.join(root, 'figures', 'sweep_val.png')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fig.savefig(p, dpi=140, bbox_inches='tight')
    plt.close(fig)
    return os.path.basename(p)


def draw(summary, root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = summary['cells']
    fig_dir = os.path.join(root, 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    made = [g for g in (plot_sweep_gap(summary, root, 'null'),
                        plot_sweep_gap(summary, root, 'none'),
                        plot_sweep_val(summary, root)) if g]

    # The offline figure: available with no GPU at all, and the one that says
    # which cells are worth training.
    off = [r for r in rows
           if r.get('headroom') and r['headroom'] > 0 and np.isfinite(r['headroom'])
           and r.get('oracle_recall')]
    if off:
        fig, ax = plt.subplots(figsize=(7.5, 5))
        x = [r['headroom'] for r in off]
        y = [r['oracle_recall'] for r in off]
        ax.scatter(x, y, s=28, c='#4C72B0', alpha=.8)
        for r in off:
            ax.annotate(str(r['cell']), (r['headroom'], r['oracle_recall']),
                        fontsize=6, xytext=(3, 3), textcoords='offset points')
        ax.axhline(0.5, ls='--', lw=1, color='#333333')
        ax.annotate('chance', (min(x), 0.5), fontsize=8, va='bottom')
        ax.set_xscale('log')
        ax.set_xlabel('headroom: corpus→test / val→test  (log)')
        ax.set_ylabel('mmd_val recall of the test-oracle subset')
        ax.set_title('Offline screen — which cells have something to measure?\n'
                     'right = a real gap; high = aiming at val finds the oracle\'s windows',
                     fontsize=10)
        ax.grid(alpha=.25)
        fig.tight_layout()
        p = os.path.join(fig_dir, 'sweep_offline.png')
        fig.savefig(p, dpi=150)
        plt.close(fig)
        made.append(os.path.basename(p))

    # The grid-level answer, once cells are trained.
    tr = [r for r in rows if r.get('gain_greats') is not None
          and r.get('gain_mmd_val') is not None]
    if tr:
        fig, ax = plt.subplots(figsize=(6.4, 6))
        x = np.array([r['gain_greats'] for r in tr])
        y = np.array([r['gain_mmd_val'] for r in tr])
        ax.scatter(x, y, s=34, c='#2E7D32', alpha=.85)
        for r in tr:
            ax.annotate(str(r['cell']), (r['gain_greats'], r['gain_mmd_val']),
                        fontsize=6, xytext=(3, 3), textcoords='offset points')
        lim = max(1e-9, float(np.abs(np.concatenate([x, y])).max()) * 1.15)
        ax.plot([-lim, lim], [-lim, lim], ls='--', lw=1, color='#333333')
        ax.axhline(0, lw=.8, color='#999999')
        ax.axvline(0, lw=.8, color='#999999')
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel('greats gain vs random (%)')
        ax.set_ylabel('mmd_val gain vs random (%)')
        c = (summary['correlations'] or {}).get('mmd_val_gain_vs_greats_gain') or {}
        sub = (f'pearson {c["pearson"]:+.3f}, spearman {c["spearman"]:+.3f}, '
               f'n={c["n_cells"]}' if c else f'{len(tr)} cells')
        ax.set_title('Does the proxy track the selector across settings?\n' + sub,
                     fontsize=10)
        ax.grid(alpha=.25)
        fig.tight_layout()
        p = os.path.join(fig_dir, 'sweep_proxy.png')
        fig.savefig(p, dpi=150)
        plt.close(fig)
        made.append(os.path.basename(p))
    return made


def status(doc, indices=None, trains=None, vals=None, limit=None):
    """What each cell of the grid has on disk."""
    chosen = select_cells(cells(doc), indices, trains, vals, limit)
    if chosen:
        root = os.path.join(_results_root(chosen[0][2]), '_sweep')
        live = io.read(root, 'status.json')
        if live:
            cur = live.get('current') or {}
            print(f'\nSWEEP {str(live.get("state", "unknown")).upper()}   '
                  f'{live.get("cells_completed", 0)}/{live.get("cells_total", 0)} '
                  f'cells completed, {live.get("cells_failed", 0)} failed'
                  + (f'   current [{cur.get("cell")}] {cur.get("stage")}'
                     if cur else ''), flush=True)
            if live.get('training_runs_total'):
                print(f'  training runs: '
                      f'{live.get("training_runs_completed", 0)}/'
                      f'{live["training_runs_total"]}', flush=True)
            print(f'  updated: {live.get("updated_at")}\n'
                  f'  status:  {io.path(root, "status.json")}\n'
                  f'  log:     {io.path(root, "run.log")}', flush=True)
    print(f'\n{"cell":>4}  {"setting":<44}{"gap":>5}{"subset":>8}'
          f'{"runs":>7}{"last":>7}{"report":>8}{"health":>8}', flush=True)
    have = 0
    unhealthy = []
    any_results = False
    for i, name, cell in chosen:
        try:
            cfg = Config(cell)
        except SystemExit:
            print(f'{i:>4}  {name[:44]:<44}   (config error)', flush=True)
            continue
        g = io.read(cfg.shared_dir, 'gap.json') is not None
        s = io.read(cfg.shared_dir, 'subsets.json') is not None
        res = io.read(cfg.out_dir, 'results.json')
        any_results = any_results or bool(res)
        n = len(res.get('runs', [])) if res else 0
        last = io.read(cfg.out_dir, 'results_last.json')
        n_last = sum(
            (r.get('summary') or {}).get(
                f'last_test_{cfg.report["metric"]}') is not None
            for r in (last or {}).get('runs', []))
        r = io.read(cfg.out_dir, 'report.json') is not None
        problems = []
        for run in (res or {}).get('runs', []):
            tag = f'{run.get("arm")}_seed{run.get("seed")}'
            if run.get('test_evaluations') != 1:
                problems.append(f'{tag}: test_evaluations != 1')
            policy = cfg.report.get('summary', 'selected')
            value = (run.get('summary') or {}).get(
                f'{policy}_test_{cfg.report["metric"]}')
            if value is None or not np.isfinite(value):
                problems.append(f'{tag}: selected test metric is missing/non-finite')
            if len(run.get('epochs') or []) != int(cfg.training['epochs']):
                problems.append(f'{tag}: epoch count is incomplete')
        health = ('bad' if problems else ('ok' if res else '-'))
        unhealthy.extend((i, p) for p in problems)
        have += int(r)
        print(f'{i:>4}  {name[:44]:<44}{"ok" if g else "-":>5}'
              f'{"ok" if s else "-":>8}{n:>7}{n_last if last else "-":>7}'
              f'{"ok" if r else "-":>8}'
              f'{health:>8}', flush=True)
    print(f'\n  {have}/{len(chosen)} cells reported', flush=True)
    if unhealthy:
        print(f'  {len(unhealthy)} run health problem(s):', flush=True)
        for i, problem in unhealthy[:20]:
            print(f'    [{i}] {problem}', flush=True)
    elif any_results:
        print('  all saved runs have one final holdout evaluation, a finite '
              'selected metric, and the configured epoch count', flush=True)
