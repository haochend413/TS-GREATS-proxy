"""Stage 2 — the MMD-minimum subsets, chosen offline.

Still no GPU. This is the half of the experiment whose cost is a few minutes of
numpy and whose output is a set of window positions:

    mmd_val    the reachable one. It minimises MMD^2 to the *validation* block,
               which is all a real selector ever has, and it is what the whole
               study is asking about: can this stand in for running GREATS?
Only the validation-directed subset is constructed. Test is not an admissible
selection target, including for an "oracle" diagnostic: once the test block has
influenced a subset or an experiment-design decision, it is no longer held out.

The subset is written to `subsets.json` with the positions it chose, the
objective before and after, and its bootstrapped distance to validation. The
training stage reads the positions from here, so the arm that
trains on a subset and the numbers reported for that subset are guaranteed to
describe the same windows.
"""

import time

import numpy as np

from ..distance import bootstrap, finite_rows, represent, select as herd_select
from ..distance import shared_gamma
from . import io


def _boot(A, B, cfg, gamma, tag):
    d = cfg.distance
    return bootstrap(A, B, gamma, d['n_samples'], d['repeats'], d['n_proj'],
                     d['c2st'], d['seed'], tag, d.get('extra_metrics', False))


def measure(cfg, bundle, out_dir, log_every=0):
    d = cfg.distance
    ratio = cfg.selection['ratio']

    W = bundle.windows('train', on=d['on'])
    R, keep = finite_rows(represent(W, d['repr']))
    if len(R) < 8:
        raise SystemExit(f'only {len(R)} usable training windows')
    if len(R) != len(W):
        print(f'  dropped {len(W) - len(R):,} of {len(W):,} corpus windows with '
              'non-finite values', flush=True)

    Rt, _ = finite_rows(represent(
        bundle.windows('val', on=d['on'], pool=d['pool']), d['repr']))
    targets = {'val': Rt}

    # The bandwidth comes from gap.json when it is there. Refitting it here would
    # silently put these bars on a different scale from the ones `gap` already
    # reported, and the two are meant to be read side by side.
    from .gap import gamma_from
    gamma, source = gamma_from(out_dir, d.get('gamma'), cfg=cfg)
    if gamma is None:
        gamma = shared_gamma([R, targets['val']], d['seed'])
        source = 'fitted on train + validation only (no gap.json)'
    print(f'  gamma = {gamma:.6g}   [{source}]', flush=True)

    full = {f'to_{k}': _boot(R, v, cfg, gamma, f'f{k}') for k, v in targets.items()}
    out = {}
    for against, T in targets.items():
        t0 = time.time()
        res = herd_select(R, T, ratio, gamma, log_every=log_every,
                          tag=f'mmd_{against}')
        positions = keep[res['positions']]
        S = R[res['positions']]
        attraction = np.full(len(W), np.nan)
        attraction[keep] = res['attraction']
        row = {
            'against': against,
            'n_pool': int(len(R)), 'n_selected': int(len(positions)),
            'ratio': ratio,
            'positions': [int(i) for i in positions],
            'objective_start': res['objective_start'],
            'objective_final': res['objective_final'],
            'seconds': round(time.time() - t0, 1),
            'full': full,
            'subset': {f'to_{k}': _boot(S, v, cfg, gamma, f's{against}{k}')
                       for k, v in targets.items()},
        }
        m = d.get('metric', 'mmd2')
        for tgt in ('val',):
            f, s = row['full'][f'to_{tgt}'][m]['mean'], row['subset'][f'to_{tgt}'][m]['mean']
            row[f'closed_to_{tgt}'] = float(1.0 - s / f) if f else None
            print(f'  mmd_{against:<5} -> {tgt:<4}  {f:.6f} -> {s:.6f}  '
                  f'({100 * (1 - s / f) if f else float("nan"):+.0f}%)', flush=True)
        out[f'mmd_{against}'] = row

        # The same objective with its repulsion term removed: the top-k windows
        # by attraction alone. It is not a good subset — it is free to fill up
        # with near-duplicates of one window, which is exactly what the
        # repulsion term exists to prevent — but it is the reference that
        # decomposes the proxy question. A gradient selector scores each window
        # on its own, with no term that depends on what else was kept, so it is
        # structurally an attraction-style rule; if it tracks this and not the
        # herded subset, the disagreement is the repulsion term and nothing
        # else.
        k = int(len(positions))
        order = np.argsort(-np.nan_to_num(attraction, nan=-np.inf))
        top = np.sort(order[:k])
        out[f'attr_{against}'] = {
            'against': against, 'kind': 'attraction_topk',
            'n_pool': int(len(R)), 'n_selected': int(len(top)), 'ratio': ratio,
            'positions': [int(i) for i in top],
            'shared_with_herding': round(
                len(set(top.tolist()) & set(int(i) for i in positions)) / max(k, 1), 4),
        }
        np.savez_compressed(io.path(out_dir, f'attraction_{against}.npz'),
                            attraction=attraction.astype(np.float32),
                            positions=positions.astype(np.int32),
                            topk=top.astype(np.int32))
        print(f'  attr_{against:<4} top-k by attraction alone shares '
              f'{out[f"attr_{against}"]["shared_with_herding"]:.1%} of its '
              'windows with the herded subset', flush=True)

    return {
        'fingerprint': cfg.data_fingerprint(),
        'gamma': float(gamma), 'gamma_from': source,
        'repr': d['repr'], 'on': d['on'], 'ratio': ratio,
        'n_corpus': int(len(W)),
        'subsets': out,
    }


def run(cfg, bundle, out_dir=None, log_every=0, force=False):
    # Shared, like `gap`: the greedy selection is minutes of numpy over the
    # corpus and it sees no model, so every backbone reads the same subsets.
    out_dir = out_dir or cfg.shared_dir
    io.ensure(out_dir)
    # --force skips the guard as well as the cache: a run that deliberately
    # changes the kernel would otherwise be refused rather than redone.
    have = None if force else io.check_fingerprint(out_dir, 'subsets.json', cfg, 'data_fingerprint')
    if have and not force and 'mmd_val' in have.get('subsets', {}):
        print(f'  reusing {io.path(out_dir, "subsets.json")} '
              f'({", ".join(sorted(have.get("subsets", {})))}). --force to '
              'recompute.', flush=True)
        if 'wasserstein_val' in cfg.arms:
            ensure_wasserstein(cfg, bundle, out_dir, have)
        _ensure_variants(cfg, bundle, out_dir, have)
        return have
    doc = measure(cfg, bundle, out_dir, log_every)
    if have:
        doc['subsets'] = {**have.get('subsets', {}), **doc['subsets']}
    if 'wasserstein_val' in cfg.arms:
        ensure_wasserstein(cfg, bundle, out_dir, doc, force=True)
    _ensure_variants(cfg, bundle, out_dir, doc, force=force)
    p = io.write(out_dir, 'subsets.json', doc)
    print(f'subsets -> {p}', flush=True)
    return doc


def positions(out_dir, arm):
    """The saved positions for `mmd_val`, or a clear refusal.

    A hard error rather than a silent fallback to the full corpus: an arm that
    quietly trained on everything while its record claimed to be an MMD subset
    would be indistinguishable from `full`.
    """
    doc = io.read(out_dir, 'subsets.json', required=True, stage='subset')
    got = (doc.get('subsets') or {}).get(arm)
    if not got or not got.get('positions'):
        raise SystemExit(f'subsets.json has no subset for {arm!r}; '
                         f'have {sorted(doc.get("subsets") or {})}')
    return np.asarray(got['positions'], dtype=int), doc


def _ensure_variants(cfg, bundle, out_dir, doc, force=False):
    for arm in cfg.arms:
        if arm in ('mmd_val_no_window_norm', 'mmd_val_history_norm'):
            ensure_mmd(cfg, bundle, arm, out_dir, doc, force)
        elif arm in ('wasserstein_val_no_window_norm', 'wasserstein_val_history_norm'):
            ensure_wasserstein(cfg, bundle, out_dir, doc, force, arm=arm)
        elif arm in ('mmd_val_stepwise', 'wasserstein_val_stepwise'):
            ensure_stepwise(cfg, bundle, arm, out_dir, doc, force)


def ensure_stepwise(cfg, bundle, arm, out_dir=None, doc=None, force=False):
    """Cache a batch-by-batch subset, redoing it if its settings changed."""
    from ..selection.selectors import build_selector
    from .train import make_context
    out_dir = out_dir or cfg.shared_dir
    io.ensure(out_dir)
    if doc is None:
        doc = io.check_fingerprint(out_dir, 'subsets.json', cfg, 'data_fingerprint')
    if doc is None:
        doc = {'fingerprint': cfg.data_fingerprint(), 'subsets': {}}
    selector = build_selector(arm, cfg.selection['ratio'], options=cfg.arm_options(arm))
    ctx = make_context(cfg, bundle, 'cpu', 0, out_dir)
    signature = selector.signature(ctx)
    previous = doc['subsets'].get(arm)
    if not force and previous and previous.get('selection_signature') == signature:
        return previous
    start = time.time()
    positions, _ = selector.select_pool(ctx)
    row = dict(selector.info(), against='val', n_pool=len(ctx.pool_repr()[0]),
               n_selected=len(positions), positions=positions.tolist(),
               selection_signature=signature, seconds=round(time.time() - start, 3))
    doc['subsets'][arm] = row
    io.write(out_dir, 'subsets.json', doc)
    print(f'  {arm}: {len(positions)} windows, {selector.select_batch} at a time', flush=True)
    return row


def ensure_mmd(cfg, bundle, arm, out_dir=None, doc=None, force=False):
    """Cache an additional MMD method without replacing existing subsets."""
    from ..selection.selectors import build_selector
    from .train import make_context
    out_dir = out_dir or cfg.shared_dir
    io.ensure(out_dir)
    if doc is None:
        doc = io.check_fingerprint(out_dir, 'subsets.json', cfg, 'data_fingerprint')
    if doc is None:
        doc = {'fingerprint': cfg.data_fingerprint(), 'subsets': {}}
    selector = build_selector(arm, cfg.selection['ratio'], options=cfg.arm_options(arm))
    ctx = make_context(cfg, bundle, 'cpu', 0, out_dir)
    if selector.representation:
        ctx = ctx.with_representation(selector.representation)
    signature = {'algorithm': 'greedy-mmd-v1', 'repr': ctx.repr_name,
                 'on': cfg.distance['on'], 'gamma': ctx.gamma,
                 'pool': cfg.distance['pool']}
    previous = doc['subsets'].get(arm)
    if not force and previous and previous.get('selection_signature') == signature:
        return previous
    start = time.time()
    positions, scores = selector.select_pool(ctx)
    row = dict(selector.info(), positions=positions.tolist(),
               selection_signature=signature, seconds=round(time.time() - start, 3))
    doc['subsets'][arm] = row
    np.savez_compressed(io.path(out_dir, f'attraction_val{selector.method_suffix}.npz'),
                        attraction=np.asarray(scores, dtype=np.float32),
                        positions=np.asarray(positions, dtype=np.int32))
    io.write(out_dir, 'subsets.json', doc)
    print(f'  {arm}: {len(positions)} windows; repr={ctx.repr_name}', flush=True)
    return row


def ensure_wasserstein(cfg, bundle, out_dir=None, doc=None, force=False,
                       arm='wasserstein_val'):
    """Extend the shared subset cache, checking transport-specific settings."""
    from ..selection.base import Context
    from ..selection.selectors import build_selector
    out_dir = out_dir or cfg.shared_dir
    io.ensure(out_dir)
    if doc is None:
        doc = io.check_fingerprint(out_dir, 'subsets.json', cfg, 'data_fingerprint')
    if doc is None:
        doc = {'fingerprint': cfg.data_fingerprint(), 'subsets': {}}
    selector = build_selector(arm, cfg.selection['ratio'], options=cfg.arm_options(arm))
    signature = {'algorithm': 'balanced-assignment-w2-v1',
                 'target_seed': selector.target_seed, 'pool': cfg.distance['pool']}
    if selector.representation:
        signature['repr'] = selector.representation
    previous = doc['subsets'].get(arm)
    if not force and previous and previous.get('transport_signature') == signature:
        return previous
    ctx = Context(bundle=bundle, cfg=cfg, device='cpu',
                  repr_name=selector.representation or cfg.distance['repr'],
                  pred_len=bundle.pred_len)
    start = time.time()
    positions, _ = selector.select_pool(ctx)
    row = dict(selector.info(), against='val',
               n_pool=len(ctx.pool_repr()[0]), positions=positions.tolist(),
               transport_signature=signature, seconds=round(time.time() - start, 3))
    doc['subsets'][arm] = row
    io.write(out_dir, 'subsets.json', doc)
    print(f'  {arm}: {len(positions)} windows; sampled-target W2²='
          f'{row["objective_final"]:.6g}', flush=True)
    return row
