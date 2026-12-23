"""Stage 5 — the verdict: is the MMD subset a good proxy for online GREATS?

The question is asked at four levels, because a proxy can hold at one and fail
at the next, and only reading them together says which:

  1. WINDOWS       Does GREATS keep the windows the MMD subset keeps? Set
                   overlap per epoch, against the overlap a random keep of the
                   same size would give. Lift 1.0 means the two agree no more
                   than chance; a lift near 1/ratio means they agree almost
                   perfectly.
  2. SCORES        Do the two rules *rank* windows the same way, before either
                   one keeps anything? Read from `probe.json`. Coarser than the
                   sets in one respect and finer in another: it survives the
                   arbitrariness of where the top-k cut falls.
  3. DISTRIBUTION  Does the corpus GREATS actually trained on end up as close to
                   the target as the MMD subset is? A selector can disagree with
                   herding window by window and still land in the same place,
                   which would make MMD a good proxy for the *effect* without
                   being one for the choice.
  4. OUTCOME       Do they produce the same test loss? The only level anyone
                   ships, and the noisiest. Read against `random` (what
                   selecting well is worth) and `full` (what selecting at all
                   costs). Test is evaluated only after validation has fixed the
                   checkpoint; there is no test-directed selection oracle.

A proxy that passes 3 and 4 while failing 1 and 2 is still useful — it just
means the mechanism is not what the overlap would suggest. The report prints all
four rather than collapsing them into a verdict, because which of them a reader
cares about depends on what they wanted the proxy *for*: to replace a GPU run,
level 4 is enough; to explain what GREATS is doing, only 1 and 2 will do.
"""

import numpy as np

from ..distance import bootstrap, finite_rows, represent
from ..selection.recorder import load_record
from . import io

CHANCE = 'chance'


def _lift(hit, chance):
    return round(hit / chance, 3) if chance else None


def _overlap(kept, reference, n_pool):
    """Recall of `reference` by `kept`, plus what chance would have given.

    Normalised by the reference rather than by what the selector kept, so it
    reads as "how much of the MMD subset did GREATS find" and does not move when
    an arm keeps a different number of windows.
    """
    ref = set(int(i) for i in reference)
    got = set(int(i) for i in kept)
    if not ref or not got:
        return None
    hit = len(ref & got) / len(ref)
    chance = len(got) / n_pool
    return {'recall': round(hit, 4), CHANCE: round(chance, 4),
            'lift': _lift(hit, chance), 'n_kept': len(got), 'n_ref': len(ref)}


# ---------------------------------------------------------------------------
# 1. windows
# ---------------------------------------------------------------------------

def window_agreement(results, subsets, arms=('greats', 'mmd_batch', 'random',
                           'wasserstein_val', 'wasserstein_batch',
                           'mmd_val_no_window_norm', 'wasserstein_val_no_window_norm',
                           'mmd_val_history_norm', 'wasserstein_val_history_norm')):
    """Per arm, per epoch: how much of each MMD subset the arm's corpus covers.

    `random` is in the default list on purpose — it is the control, and its
    lift should sit at 1.0. A study whose `random` lift is not 1.0 has a
    bookkeeping error somewhere upstream, and this is where it shows.
    """
    refs = {k: v['positions'] for k, v in (subsets or {}).get('subsets', {}).items()}
    order = ['mmd_val', 'attr_val']
    refs = {k: refs[k] for k in order if k in refs} | \
           {k: v for k, v in refs.items() if k not in order}
    if not refs:
        return None
    out = {}
    for run in results.get('runs', []):
        if run['arm'] not in arms or not run.get('selection_record'):
            continue
        try:
            rec = load_record(run['selection_record'])
        except OSError:
            continue
        n_pool = rec['n_pool']
        rows = {}
        for ep in rec['epochs']:
            kept = np.unique(rec['kept'][ep])
            rows[ep] = {name: _overlap(kept, pos, n_pool)
                        for name, pos in refs.items()}
        out[f'{run["arm"]}_seed{run["seed"]}'] = rows
    return out


# ---------------------------------------------------------------------------
# 2. scores  (from probe.json, plus the in-training scores when they exist)
# ---------------------------------------------------------------------------

def score_agreement(results, shared_dir, arm='greats'):
    """Spearman between an arm's own recorded per-window scores and the MMD
    attraction, over the whole corpus rather than within a batch.

    The probe measures agreement *within* a batch, which is the decision GREATS
    actually makes. This measures it across the corpus, which is the decision
    the offline subset makes. They can differ: a rule can rank consistently
    inside every batch and inconsistently between them, and only the second kind
    of agreement licenses replacing an online selector with an offline subset.
    """
    from scipy import stats
    try:
        a_val = np.load(io.path(shared_dir, 'attraction_val.npz'))['attraction']
    except OSError:
        return None
    out = {}
    for run in results.get('runs', []):
        if run['arm'] != arm or not run.get('selection_record'):
            continue
        try:
            rec = load_record(run['selection_record'])
        except OSError:
            continue
        bad = [len(s) for s in rec['scores'].values() if len(s) != len(a_val)]
        if bad:
            # Two arrays that should both be corpus-shaped are not. Aligning
            # them by truncation would correlate window i against window i of a
            # different corpus and report a number for it, so the run is skipped
            # and said so instead.
            print(f'  score_agreement: {run["arm"]}_seed{run["seed"]} records '
                  f'{bad[0]:,} windows but attraction_val.npz has '
                  f'{len(a_val):,} — skipped. The subset stage and this run saw '
                  'different corpora; re-run `subset --force`.', flush=True)
            continue
        rows = {}
        for ep, s in rec['scores'].items():
            ok = np.isfinite(s) & np.isfinite(a_val)
            if ok.sum() < 32:
                continue
            g, m = s[ok], a_val[ok]
            rows[int(ep)] = {
                'spearman': float(stats.spearmanr(g, m).statistic),
                'pearson': float(stats.pearsonr(g, m).statistic),
                'n': int(ok.sum()),
            }
        if rows:
            out[f'{run["arm"]}_seed{run["seed"]}'] = rows
    return out or None


# ---------------------------------------------------------------------------
# 3. distribution
# ---------------------------------------------------------------------------

def distribution_movement(cfg, bundle, results, gap, subsets, out_dir,
                          arms=('greats', 'mmd_batch', 'random',
                           'wasserstein_val', 'wasserstein_batch',
                           'mmd_val_no_window_norm', 'wasserstein_val_no_window_norm',
                           'mmd_val_history_norm', 'wasserstein_val_history_norm')):
    """Where each arm's corpus actually ended up, per epoch.

    Reference points come with it in the same kernel: the pool it started from
    and the MMD subset aimed at validation. The
    question this answers is not "did the selector move the corpus" but "did it
    move it to the same *place* the offline optimum sits".
    """
    d = cfg.distance
    gamma = float((gap or {}).get('gamma') or (subsets or {}).get('gamma') or 0) or None
    if gamma is None:
        return None
    m = d.get('metric', 'mmd2')
    targets = {'val': finite_rows(represent(
        bundle.windows('val', on=d['on'], pool=d['pool']), d['repr']))[0]}

    def dist(positions, tag):
        W = bundle.windows('train', on=d['on'], positions=positions)
        R, _ = finite_rows(represent(W, d['repr']))
        if len(R) < 8:
            return None
        return {w: bootstrap(R, T, gamma, d['n_samples'], d['repeats'],
                             d['n_proj'], False, d['seed'], tag + w,
                             d.get('extra_metrics', False))[m]
                for w, T in targets.items()}

    out = {'metric': m, 'gamma': gamma, 'repr': d['repr'], 'on': d['on'],
           'reference': {}}
    out['reference']['pool'] = dist(np.arange(len(bundle.train)), 'pool')
    for name, sub in (subsets or {}).get('subsets', {}).items():
        out['reference'][name] = dist(np.asarray(sub['positions']), name)
    out['arms'] = {}
    for run in results.get('runs', []):
        if run['arm'] not in arms or not run.get('selection_record'):
            continue
        try:
            rec = load_record(run['selection_record'])
        except OSError:
            continue
        key = f'{run["arm"]}_seed{run["seed"]}'
        out['arms'][key] = {}
        for ep in rec['epochs']:
            kept = np.unique(rec['kept'][ep])
            out['arms'][key][ep] = dist(kept, f'{key}{ep}')
    return out


# ---------------------------------------------------------------------------
# 4. outcome
# ---------------------------------------------------------------------------

def outcomes(cfg, results):
    """Test metric per arm, averaged over seeds, with lift over `random`."""
    metric = cfg.report['metric']
    summary = cfg.report['summary']
    key = f'{summary}_test_{metric}'
    per_arm = {}
    for run in results.get('runs', []):
        v = run.get('summary', {}).get(key)
        if v is not None:
            per_arm.setdefault(run['arm'], []).append(float(v))
    if not per_arm:
        return None
    base = np.mean(per_arm['random']) if 'random' in per_arm else None
    out = {'metric': key, 'arms': {}}
    for arm, vals in per_arm.items():
        v = np.asarray(vals)
        out['arms'][arm] = {
            'mean': float(v.mean()), 'std': float(v.std()), 'n_seeds': len(v),
            'vs_random': (float(base - v.mean()) if base is not None else None),
            'vs_random_pct': (float(100 * (base - v.mean()) / base)
                              if base else None),
        }
    ranked = sorted(out['arms'], key=lambda a: out['arms'][a]['mean'])
    out['ranking'] = ranked
    # The headline: do the proxy and the thing it proxies for land in the same
    # place, relative to the control they are both measured against?
    g, mv = out['arms'].get('greats'), out['arms'].get('mmd_val')
    if g and mv and base:
        out['proxy'] = {
            'greats_gain_pct': g['vs_random_pct'],
            'mmd_val_gain_pct': mv['vs_random_pct'],
            'agree_in_sign': bool((g['vs_random'] > 0) == (mv['vs_random'] > 0)),
            'gain_ratio': (float(mv['vs_random'] / g['vs_random'])
                           if g['vs_random'] else None),
        }
    return out


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

def _last(rows):
    return rows[max(rows)] if rows else None


def run(cfg, bundle, out_dir, skip_distribution=False):
    io.ensure(out_dir)
    results = io.read(out_dir, 'results.json', required=True, stage='train')
    subsets = io.read(cfg.shared_dir, 'subsets.json')
    gap = io.read(cfg.shared_dir, 'gap.json')
    probe = io.read(out_dir, 'probe.json')

    doc = {
        'fingerprint': cfg.fingerprint(),
        'name': cfg.name,
        'gap': (gap or {}).get('distances'),
        'headroom': (gap or {}).get('headroom'),
        'windows': window_agreement(results, subsets),
        'scores_in_training': score_agreement(results, cfg.shared_dir),
        'scores_per_batch': (probe or {}).get('states'),
        'distribution': (None if skip_distribution else
                         distribution_movement(cfg, bundle, results, gap,
                                               subsets, cfg.shared_dir)),
        'outcome': outcomes(cfg, results),
    }
    io.write(out_dir, 'report.json', doc)
    print_report(doc, cfg)
    try:
        from . import plots
        made = plots.draw(doc, cfg, out_dir)
        print('\nfigures: ' + ', '.join(made), flush=True)
    except ImportError as e:
        print(f'\n(no figures: {e})', flush=True)
    print(f'\nreport -> {io.path(out_dir, "report.json")}', flush=True)
    return doc


def print_report(doc, cfg):
    ratio = cfg.selection['ratio']
    line = '=' * 74
    print(f'\n{line}\nIS THE MMD-MINIMUM SUBSET A PROXY FOR ONLINE GREATS?'
          f'\n{cfg.name}\n{line}', flush=True)

    h = doc.get('headroom')
    if h:
        print(f'\nSETTING   {h["note"]}', flush=True)

    w = doc.get('windows')
    if w:
        print('\n1. WINDOWS   how much of each offline subset an arm\'s corpus '
              'covers (last epoch)', flush=True)
        shown = [r for r in ('mmd_val', 'attr_val', 'wasserstein_val',
                            'mmd_val_no_window_norm', 'wasserstein_val_no_window_norm',
                            'mmd_val_history_norm', 'wasserstein_val_history_norm')
                 if any((_last(rows) or {}).get(r) for rows in w.values())]
        print('   ' + f'{"run":<22}' + ''.join(f'{"vs " + r:>20}' for r in shown),
              flush=True)
        for run, rows in sorted(w.items()):
            last = _last(rows)
            if not last:
                continue
            cells = []
            for ref in shown:
                c = last.get(ref)
                cells.append(f'{c["recall"]:.3f} (x{c["lift"]})' if c else '-')
            print(f'   {run:<22}' + ''.join(f'{c:>20}' for c in cells), flush=True)
        print(f'   chance is {ratio:.2f} and lift 1.0 means "no better than '
              'random".', flush=True)
        print('   attr_* is the same objective without its repulsion term: when '
              'an arm tracks', flush=True)
        print('   attr_val but not mmd_val, the disagreement is repulsion, not '
              'the target.', flush=True)

    s = doc.get('scores_per_batch')
    if s:
        print('\n2. SCORES    greats gradient score vs MMD attraction, within a '
              'batch', flush=True)
        print(f'   {"state":<10}{"vs attraction":>26}{"vs herding subset":>26}'
              f'{"chance":>9}', flush=True)
        for state, cells in s.items():
            v = cells.get('val') or {}
            h = cells.get('herding_val') or {}
            sp, ov, ch = v.get('spearman'), v.get('topk_overlap'), v.get('chance')
            if not sp:
                continue
            left = f'{sp["mean"]:+.3f} / {ov["mean"]:.3f}'
            hs, ho = h.get('spearman'), h.get('topk_overlap')
            right = f'{hs["mean"]:+.3f} / {ho["mean"]:.3f}' if hs else '-'
            print(f'   {state:<10}{left:>26}{right:>26}'
                  f'{ch["mean"]:>9.3f}', flush=True)
        print('   each cell is spearman / top-k overlap. Agreeing with the raw '
              'attraction but', flush=True)
        print('   not with the herded subset localises the disagreement in the '
              'repulsion term.', flush=True)

    t = doc.get('scores_in_training')
    if t:
        print('\n2b. SCORES   the same correlation across the whole corpus, from '
              'the training run', flush=True)
        for run, rows in sorted(t.items()):
            eps = sorted(rows)
            first, last = rows[eps[0]], rows[eps[-1]]
            print(f'   {run:<22} epoch {eps[0]}: {first["spearman"]:+.3f}   '
                  f'epoch {eps[-1]}: {last["spearman"]:+.3f}', flush=True)

    d = doc.get('distribution')
    if d:
        m = d['metric']
        print(f'\n3. DISTRIBUTION   {m} from the corpus actually trained on to '
              'validation', flush=True)
        for name, cell in (d.get('reference') or {}).items():
            if cell:
                print(f'   {name:<22}val {cell["val"]["mean"]:.6f}', flush=True)
        for run, rows in (d.get('arms') or {}).items():
            last = _last(rows)
            if last:
                print(f'   {run:<22}val {last["val"]["mean"]:.6f}   '
                      '(last epoch)', flush=True)

    o = doc.get('outcome')
    if o:
        print(f'\n4. OUTCOME   {o["metric"]}, mean over seeds', flush=True)
        for arm in o['ranking']:
            c = o['arms'][arm]
            gain = ('' if c['vs_random_pct'] is None
                    else f'   {c["vs_random_pct"]:+.2f}% vs random')
            print(f'   {arm:<22}{c["mean"]:.6f} +- {c["std"]:.6f}'
                  f'  ({c["n_seeds"]} seed(s)){gain}', flush=True)
        p = o.get('proxy')
        if p:
            verdict = ('the proxy and the selector move the metric the same way'
                       if p['agree_in_sign'] else
                       'the proxy and the selector move the metric in OPPOSITE '
                       'directions')
            print(f'\n   greats {p["greats_gain_pct"]:+.2f}%   '
                  f'mmd_val {p["mmd_val_gain_pct"]:+.2f}%  ->  {verdict}',
                  flush=True)
    print(line, flush=True)
