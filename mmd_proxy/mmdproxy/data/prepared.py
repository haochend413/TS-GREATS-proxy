"""Frozen grid datasets: generation owns sampling/scaling; training only loads."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..spec import sel_name, train_name
from .bundle import Bundle

SCHEMA = 'proxy-grid-data-v1'


def identity(document):
    payload = {k: v for k, v in document.items() if k != 'dataset_id'}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def load_manifest(root):
    path = Path(root) / 'manifest.json'
    manifest = json.loads(path.read_text())
    if manifest.get('schema') != SCHEMA or identity(manifest) != manifest.get('dataset_id'):
        raise ValueError(f'{path}: unsupported or modified data manifest')
    return manifest


def data_identity(cfg):
    return {k: v for k, v in cfg.data_fingerprint()['data'].items() if k != 'prepared_id'}


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save_split(dataset, root, filename, selector, meta, seq_len, pred_len):
    """Freeze the exact four-tuple consumed by the existing training loader."""
    values, stamps = [], []
    for index in range(len(dataset)):
        x, y, xm, ym = dataset[index]
        values.append(np.concatenate([np.asarray(x), np.asarray(y)[-pred_len:]], axis=0))
        stamps.append(np.concatenate([np.asarray(xm), np.asarray(ym)[-pred_len:]], axis=0))
    values, stamps = np.asarray(values, dtype=np.float32), np.asarray(stamps, dtype=np.float32)
    path = Path(root) / filename
    np.savez_compressed(path, values=values, stamps=stamps)
    return {'selector': selector, 'file': filename, 'sha256': file_hash(path),
            'n_windows': len(dataset), 'seq_len': seq_len, 'pred_len': pred_len,
            'meta': meta}


class PreparedWindows(Dataset):
    def __init__(self, root, entry, label_len):
        root = Path(root).resolve()
        path = (root / entry['file']).resolve()
        if root not in path.parents or file_hash(path) != entry['sha256']:
            raise ValueError(f'{path}: prepared data file changed or is outside the data directory')
        with np.load(path, allow_pickle=False) as archive:
            self.values, self.stamps = archive['values'], archive['stamps']
        self.seq_len, self.pred_len, self.label_len = entry['seq_len'], entry['pred_len'], label_len
        self.enc_in = self.values.shape[2]
        if self.values.shape != (entry['n_windows'], self.seq_len+self.pred_len, self.enc_in):
            raise ValueError(f'{path}: unexpected window shape')
        if self.stamps.shape != (*self.values.shape[:2], 4):
            raise ValueError(f'{path}: unexpected time-feature shape')

    def __len__(self):
        return len(self.values)

    def __getitem__(self, index):
        row, marks = self.values[int(index)], self.stamps[int(index)]
        s = self.seq_len
        return tuple(torch.tensor(a, dtype=torch.float32) for a in (
            row[:s], row[s-self.label_len:], marks[:s], marks[s-self.label_len:]))

    def window_array(self, on='xy', pool=None, indices=None):
        indices = np.arange(len(self)) if indices is None else np.asarray(indices, dtype=int)
        if pool is not None and len(indices) > pool:
            indices = indices[np.arange(pool)*len(indices)//pool]
        rows = self.values[indices]
        if on == 'x':
            rows = rows[:, :self.seq_len]
        elif on == 'y':
            rows = rows[:, self.seq_len:]
        return rows.astype(np.float64)


def find_entry(manifest, role, name):
    entries = manifest['train'] if role == 'train' else manifest['val'] if role == 'val' else [manifest['test']]
    for entry in entries:
        if entry['selector'] == name:
            return entry
    raise ValueError(f'{role} selector {name!r} is not in this prepared dataset')


class PreparedBundle(Bundle):
    """The Bundle interface with no CSV loading, resampling, or scaler fitting."""
    def __init__(self, cfg):
        self.root = Path(cfg.data['prepared_root']).resolve()
        self.manifest = manifest = load_manifest(self.root)
        if data_identity(cfg) != manifest['data_identity']:
            raise ValueError('data settings differ from prepared data; generate a new data artifact')
        self.train_sels, self.val_sel, self.test_sel = cfg.train_sels, cfg.val_sel, cfg.test_sel
        self.train_entry = find_entry(manifest, 'train', train_name(cfg.train_sels))
        self.val_entry = find_entry(manifest, 'val', sel_name(cfg.val_sel))
        self.test_entry = find_entry(manifest, 'test', sel_name(cfg.test_sel))
        for key in ('seq_len', 'label_len', 'pred_len', 'n_blocks', 'overlap', 'scale', 'context',
                    'budget_mode', 'val_budget', 'test_budget'):
            setattr(self, key, cfg.data[key])
        self.seed, self.held_out = cfg.data['budget_seed'], cfg.data['held_out']
        self.name = train_name(cfg.train_sels)
        self.train = PreparedWindows(self.root, self.train_entry, self.label_len)
        self.val = PreparedWindows(self.root, self.val_entry, self.label_len)
        self.enc_in, self.budget = self.train.enc_in, len(self.train)
        self.budget_short = self.train_entry['meta']['budget_short']
        self.train_sources = self.train_entry['meta']['sources']
        self._test = None

    @property
    def test(self):
        if self._test is None:
            self._test = PreparedWindows(self.root, self.test_entry, self.label_len)
        return self._test

    def meta(self):
        test = copy.deepcopy(self.test_entry['meta'])
        if self._test is None:
            test.update(held_out=True, materialized=False)
        return {'name': self.name, 'train': copy.deepcopy(self.train_entry['meta']),
                'val': copy.deepcopy(self.val_entry['meta']), 'test': test,
                'geometry': copy.deepcopy(self.manifest['geometry']),
                'prepared_dataset_id': self.manifest['dataset_id']}


def prepared_representations(selectors, role, doc, pool):
    """Gap diagnostics consume the same saved arrays as training."""
    from ..distance import finite_rows, represent
    root = doc['data']['prepared_root']
    manifest = load_manifest(root)
    from ..config import DEFAULTS, _merge
    geometry = _merge(DEFAULTS['data'], doc['data'])
    expected = manifest['data_identity']
    for key in set(expected) | {'val_budget', 'test_budget'}:
        if geometry.get(key) != expected.get(key):
            raise ValueError('data settings differ from prepared data; regenerate or use the saved settings')
    for index, sel in enumerate(selectors):
        key = train_name([sel]) if role == 'train' else sel_name(sel)
        entry = find_entry(manifest, role, key)
        ds = PreparedWindows(root, entry, doc['data']['label_len'])
        windows = ds.window_array(on=doc['distance']['on'], pool=pool)
        rep, _ = finite_rows(represent(windows, doc['distance']['repr']))
        yield index, rep
