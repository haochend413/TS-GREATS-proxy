"""Order grid axes by each source's full-window distance to the fixed test."""
import copy
import hashlib
import json

import numpy as np

from ..config import Config
from ..data import build_bundle
from ..data.prepared import data_identity, find_entry, load_manifest
from ..distance import represent
from ..distance.ranking import distances_to_test, exact_mmd2, wasserstein2
from ..spec import sel_name
from . import sweep
from . import io


def measure(doc, cfg, trains, vals, metrics, cache_root):
    """Scores keyed by (role, selector); cache frozen data independently of model."""
    prepared = cfg.data.get('prepared_root')
    gamma = cfg.distance.get('gamma')
    if prepared:
        manifest = load_manifest(prepared)
        if data_identity(cfg) != manifest['data_identity']:
            raise ValueError('matrix config data settings differ from prepared data')
        gamma = manifest['gamma'] if gamma is None else gamma
        identity = {'dataset_id': manifest['dataset_id'], 'repr': cfg.distance['repr'],
                    'on': cfg.distance['on'], 'gamma': gamma, 'test': sel_name(cfg.test_sel),
                    'trains': list(trains), 'vals': list(vals), 'metrics': sorted(metrics),
                    'definition': 'full-window-unbiased-mmd2-exact-w2-v1'}
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        filename = f'matrix_distances_{digest[:16]}.json'
        cached = io.read(cache_root, filename)
        if cached and cached.get('identity') == identity:
            scores = {(r['role'], r['selector']): r['scores'] for r in cached['distances']}
        else:
            scores = distances_to_test(
                prepared, manifest, cfg,
                [find_entry(manifest, 'train', t) for t in trains],
                [find_entry(manifest, 'val', v) for v in vals],
                find_entry(manifest, 'test', sel_name(cfg.test_sel)), metrics)
            io.write(cache_root, filename, {'identity': identity, 'distances': [
                {'role': role, 'selector': name, 'scores': values}
                for (role, name), values in scores.items()]})
    else:
        # Legacy raw-data configs still use their actual budgeted datasets,
        # with the same grid-wide held-out regions used by training.
        effective = copy.deepcopy(doc)
        effective.setdefault('data', {})['held_out'] = sweep.grid_held_out(doc)
        reps = {}
        wanted = {('train', t) for t in trains} | {('val', v) for v in vals}
        reference = None
        for _, name, cell in sweep.cells(effective):
            tn, _, vn = name.partition(' | val ')
            if ('train', tn) not in wanted and ('val', vn) not in wanted:
                continue
            bundle = build_bundle(Config(cell))
            def rep(ds):
                values = represent(ds.window_array(on=cfg.distance['on']), cfg.distance['repr'])
                if not np.isfinite(values).all():
                    raise ValueError('non-finite matrix distance representations')
                return values
            if reference is None:
                reference = rep(bundle.test)
            for role, selector in [('train', tn), ('val', vn)]:
                key = (role, selector)
                if key in wanted:
                    reps[key] = rep(getattr(bundle, role))
                    wanted.remove(key)
            if not wanted:
                break
        if 'mmd' in metrics and gamma is None:
            gamma, _ = sweep.grid_gamma(effective, cache_root)
        scores = {}
        for key, values in reps.items():
            scores[key] = {}
            if 'mmd' in metrics:
                scores[key]['mmd'] = exact_mmd2(values, reference, gamma, 'cpu', 512)
            if 'wasserstein' in metrics:
                scores[key]['wasserstein'] = wasserstein2(values, reference)
    return scores, {'reference': sel_name(cfg.test_sel), 'repr': cfg.distance['repr'],
                    'on': cfg.distance['on'], 'gamma': gamma,
                    'mmd_definition': 'unbiased RBF MMD squared over all used windows',
                    'wasserstein_definition': 'exact empirical W2 over all used windows; squared Euclidean cost'}


def ordered(names, role, metric, scores):
    """Stable selector tie break; refuse incomplete or nonfinite distances."""
    for name in names:
        value = scores.get((role, name), {}).get(metric)
        if value is None or not np.isfinite(value):
            raise ValueError(f'missing/invalid {metric} distance for {role} {name}')
    return sorted(names, key=lambda name: (scores[(role, name)][metric], name))
