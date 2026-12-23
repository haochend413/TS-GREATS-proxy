"""Create a reusable data artifact independently of model training."""
import copy
import json
from pathlib import Path

from ..config import Config, DEFAULTS, _merge
from ..spec import sel_name, train_name
from .bundle import build_bundle
from .prepared import (SCHEMA, PreparedWindows, data_identity, identity,
                       save_split)


def prepare_grid(doc, output):
    from ..experiment.sweep import cells, grid_held_out
    from ..distance import finite_rows, represent, shared_gamma

    if (doc.get('data') or {}).get('prepared_root'):
        raise ValueError('input is already prepared; train from it or start with the source config')
    root = Path(output).resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError(f'{root} is not empty; use a new output directory')
    root.mkdir(parents=True, exist_ok=True)
    doc = copy.deepcopy(doc)
    held = grid_held_out(doc)
    doc.setdefault('data', {})['held_out'] = held
    grid = cells(doc)
    first_cfg = Config(grid[0][2])
    manifest = {'schema': SCHEMA, 'data_identity': data_identity(first_cfg),
                'geometry': None, 'train': [], 'val': [], 'test': None,
                'config_file': 'experiment.json', 'n_cells': len(grid)}
    done_train, done_val = set(), set()
    for _, _, raw_cell in grid:
        cfg = Config(raw_cell)
        train_key, val_key = train_name(cfg.train_sels), sel_name(cfg.val_sel)
        need_train, need_val = train_key not in done_train, val_key not in done_val
        if not (need_train or need_val or manifest['test'] is None):
            continue
        bundle = build_bundle(cfg)
        if need_train:
            expected = cfg.data['budget']
            if expected not in (None, 'all', 'max') and len(bundle.train) != expected:
                raise ValueError(f'{train_key}: expected {expected} train windows, got {len(bundle.train)}')
            entry = save_split(bundle.train, root, f'train_{len(done_train):02d}.npz',
                               train_key, bundle.meta()['train'], bundle.seq_len, bundle.pred_len)
            manifest['train'].append(entry)
            done_train.add(train_key)
            print(f'prepared train {train_key}: {len(bundle.train):,} windows', flush=True)
        if need_val:
            entry = save_split(bundle.val, root, f'val_{len(done_val):02d}.npz',
                               val_key, bundle.meta()['val'], bundle.seq_len, bundle.pred_len)
            manifest['val'].append(entry)
            done_val.add(val_key)
            print(f'prepared val {val_key}: {len(bundle.val):,} windows', flush=True)
        if manifest['test'] is None:
            ds = bundle.test
            manifest['test'] = save_split(ds, root, 'test.npz', sel_name(cfg.test_sel),
                                          bundle.meta()['test'], bundle.seq_len, bundle.pred_len)
            manifest['geometry'] = bundle.meta()['geometry']
            print(f'prepared fixed test {sel_name(cfg.test_sel)}: {len(ds):,} windows', flush=True)
    gamma = first_cfg.distance.get('gamma')
    if gamma is None:
        # Fit once on train+validation, never on the fixed test arrays.
        reps = []
        for entry in manifest['train'] + manifest['val']:
            ds = PreparedWindows(root, entry, first_cfg.data['label_len'])
            rep, _ = finite_rows(represent(ds.window_array(on=first_cfg.distance['on'], pool=64),
                                           first_cfg.distance['repr']))
            reps.append(rep)
        gamma = shared_gamma(reps, first_cfg.distance['seed'], cap=4000)
    manifest['gamma'] = float(gamma)
    manifest['dataset_id'] = identity(manifest)
    (root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    experiment = _merge(DEFAULTS, doc)
    experiment['distance']['gamma'] = float(gamma)
    experiment['data']['prepared_root'] = '.'
    experiment['data']['path'] = None  # Training has no CSV dependency.
    (root/'experiment.json').write_text(json.dumps(experiment, indent=2)+'\n')
    return manifest
