"""Where an experiment's artefacts live, and how they are merged.

One directory per (train, val, test) triple, named after the triple. Re-running
the same experiment lands back in the folder that already holds its results and
extends them; running a *different* one cannot merge into it, because every
stage checks the fingerprint before writing.

    <out_dir>/
      config.json     the resolved experiment, as it ran
      gap.json        stage `gap`    — train/validation distance and bandwidth
      subsets.json    stage `subset` — the offline MMD-minimum subsets
      results.json    stage `train`  — one record per (arm, seed)
      probe.json      stage `probe`  — per-batch agreement of the two scores
      report.json     stage `report` — the proxy verdict
      figures/*.png
      runs/<arm>_seed<k>/   checkpoints, selection.npz, run.json
"""

import json
import copy
import os
import sys
from contextlib import contextmanager


def ensure(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'figures'), exist_ok=True)
    return out_dir


def path(out_dir, name):
    return os.path.join(out_dir, name)


def read(out_dir, name, required=False, stage=None):
    p = path(out_dir, name)
    if not os.path.exists(p):
        if required:
            raise SystemExit(
                f'{p} is missing. Run `python run.py {stage or name.split(".")[0]} '
                '--config <your config>` first.')
        return None
    with open(p) as f:
        return json.load(f)


def write(out_dir, name, doc):
    p = path(out_dir, name)
    # Status/result files are often read by a second process while a sweep is
    # writing them.  Replace a complete temporary file atomically so readers
    # never observe half-written JSON after a crash or during a live refresh.
    tmp = f'{p}.tmp-{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(doc, f, indent=2, default=_default)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    return p


class _Tee:
    """A text stream that mirrors output to the terminal and an append log."""

    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, text):
        self.terminal.write(text)
        self.log.write(text)
        return len(text)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def isatty(self):
        return bool(getattr(self.terminal, 'isatty', lambda: False)())

    @property
    def encoding(self):
        return getattr(self.terminal, 'encoding', 'utf-8')


@contextmanager
def tee_output(log_path):
    """Append stdout/stderr to ``log_path`` while retaining terminal output."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, 'a', buffering=1) as log:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = _Tee(old_out, log)
        sys.stderr = _Tee(old_err, log)
        try:
            yield log_path
        finally:
            sys.stdout, sys.stderr = old_out, old_err


def _default(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def check_fingerprint(out_dir, name, cfg, which='fingerprint'):
    """Refuse to extend a file that holds a different experiment.

    Merging two geometries into one results file produces plots that read them
    as one sweep, which is the one failure mode that cannot be spotted after the
    fact — so it is caught before the write rather than after.
    """
    doc = read(out_dir, name)
    if doc is None:
        return None
    old, new = doc.get('fingerprint'), getattr(cfg, which)()
    if old is None or old == new:
        return doc
    allowed = ((which == 'data_fingerprint' and name in ('gap.json', 'subsets.json'))
               or (which == 'fingerprint' and name == 'results.json'))
    if allowed and accept_prepared_reuse(out_dir, name, cfg, old, new):
        return doc
    diff = [f'  {k}: {old.get(k)!r} -> {new.get(k)!r}'
            for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)]
    raise SystemExit(
        f'{path(out_dir, name)} already holds a different experiment:\n'
        + '\n'.join(diff)
        + '\n\nPoint this run somewhere else with out_dir, or delete that file.')


def accept_prepared_reuse(out_dir, name, cfg, old, new):
    """Explicitly accept only an ID change, recording the original provenance.

    The user's continuation assertion applies to caches and saved model runs.
    Every other fingerprint field, including architecture and optimizer, remains
    strict. This does not establish numerical equivalence to unavailable data.
    """
    if not ((getattr(cfg, 'raw', {}) or {}).get('reuse_shared_data') is True
            and (getattr(cfg, 'data', {}) or {}).get('prepared_root')
            and isinstance(old, dict) and isinstance(new, dict)):
        return False
    left, right = copy.deepcopy(old), copy.deepcopy(new)
    old_id = (left.get('data') or {}).pop('prepared_id', None)
    new_id = (right.get('data') or {}).pop('prepared_id', None)
    if not (old_id and new_id and old_id != new_id and left == right):
        return False
    filename = ('shared_data_reuse.json' if name in ('gap.json', 'subsets.json')
                else 'prepared_data_reuse.json')
    record = read(out_dir, filename) or {'assertions': []}
    entry = {'cache': name, 'original_prepared_id': old_id,
             'current_prepared_id': new_id,
             'original_fingerprint': old, 'current_fingerprint': new,
             'prepared_root': cfg.data['prepared_root'],
             'basis': 'explicit reuse of existing prepared data; all other fingerprint settings match'}
    if entry not in record['assertions']:
        record['assertions'].append(entry)
        write(out_dir, filename, record)
    print(f'  reusing {name}: prepared-data ID difference accepted '
          'by --reuse-shared-data; other settings match', flush=True)
    return True
