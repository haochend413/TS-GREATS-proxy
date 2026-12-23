"""Stage 1 — how far is the training corpus from validation?

No GPU, a minute or two. Run it before spending anything on training, because it
decides whether the experiment has an x-axis at all.

The reported number is corpus -> validation: the distance a validation-guided
selector can actually see. Test is deliberately not materialized in this stage.

The kernel bandwidth is fitted once here over pooled train and validation
windows and written into `gap.json`. Every later stage reads it from there
rather than refitting: `subset`, the online selectors and the report all have to
score with the same kernel or the numbers they produce are not comparable.
"""

import numpy as np

from ..distance import bootstrap, finite_rows, represent, shared_gamma
from . import io


def measure(cfg, bundle):
    d = cfg.distance
    parts = {}
    for which in ('train', 'val'):
        W = bundle.windows(which, on=d['on'], pool=d['pool'])
        R, keep = finite_rows(represent(W, d['repr']))
        if len(R) < 4:
            raise SystemExit(f'{which}: only {len(R)} usable windows after '
                             'dropping non-finite ones')
        dropped = len(W) - len(R)
        if dropped:
            print(f'  {which}: dropped {dropped:,} of {len(W):,} windows with '
                  'non-finite values', flush=True)
        parts[which] = R

    # `distance.gamma` pins the bandwidth. Worth pinning whenever results are
    # to be compared across configs: fitting it per study means the same corpus
    # measures differently depending on what else was in the file.
    if d.get('gamma') is not None:
        gamma, how = float(d['gamma']), 'pinned'
    else:
        gamma, how = shared_gamma([parts['train'], parts['val']], d['seed']), \
            'fitted on train + validation only'
    print(f'  gamma = {gamma:.6g}   [{how}, {d["repr"]}, on={d["on"]}]', flush=True)

    def boot(a, b, tag):
        return bootstrap(parts[a], parts[b], gamma, d['n_samples'], d['repeats'],
                         d['n_proj'], d['c2st'], d['seed'], tag,
                         d.get('extra_metrics', False))

    out = {
        'fingerprint': cfg.data_fingerprint(),
        'repr': d['repr'], 'on': d['on'], 'gamma': float(gamma),
        'n_windows': {k: int(len(v)) for k, v in parts.items()},
        'meta': bundle.meta(),
        'distances': {
            'corpus_to_val': boot('train', 'val', 'cv'),
        },
    }
    m = cfg.distance.get('metric', 'mmd2')
    cv = out['distances']['corpus_to_val'][m]['mean']
    print(f'  corpus->val {cv:.6f}   (test remains unopened)', flush=True)
    return out


def run(cfg, bundle, out_dir=None, force=False):
    # Into the shared directory: nothing here builds a model, so the answer is
    # the same for every backbone run against this target.
    out_dir = out_dir or cfg.shared_dir
    io.ensure(out_dir)
    # --force skips the guard as well as the cache: a run that deliberately
    # changes the kernel would otherwise be refused rather than redone.
    have = None if force else io.check_fingerprint(out_dir, 'gap.json', cfg, 'data_fingerprint')
    if have and not force:
        print(f'  reusing {io.path(out_dir, "gap.json")} (same corpus, same '
              'kernel). --force to recompute.', flush=True)
        return have
    doc = measure(cfg, bundle)
    p = io.write(out_dir, 'gap.json', doc)
    print(f'\ngap -> {p}', flush=True)
    return doc


def gamma_from(out_dir, fallback=None, cfg=None):
    """Use a pinned bandwidth, otherwise read a compatible gap-stage cache."""
    if fallback is not None:
        return float(fallback), 'configured distance.gamma'
    doc = (io.check_fingerprint(out_dir, 'gap.json', cfg, 'data_fingerprint')
           if cfg is not None else io.read(out_dir, 'gap.json'))
    if doc and np.isfinite(doc.get('gamma', np.nan)):
        return float(doc['gamma']), 'gap.json'
    return None, 'not available (no gap.json)'
