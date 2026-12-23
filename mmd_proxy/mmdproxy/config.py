"""The experiment, as one document.

Everything that decides what a run measures lives in a single JSON file, and
every stage reads the same one. That is not tidiness: the stages have to agree
about the block geometry, the budget and the kernel, and when they disagree the
x-axis and the y-axis of the result describe different corpora with nothing
anywhere to say so.

    {
      "name": "etth1-self",
      "study":     {"train": [...], "val": [...], "test": [...]},
      "data":      {"path": ..., "n_blocks": 10, "seq_len": 96, ...},
      "model":     {"name": "cats", "d_model": 256, ...},
      "training":  {"epochs": 15, "batch_size": 32, "lr": 1e-4, "seeds": [0]},
      "selection": {"ratio": 0.5, "arms": [...], "options": {...}},
      "distance":  {"repr": "revin", "on": "xy", ...},
      "report":    {"metric": "mse", "summary": "selected"}
    }

Anything omitted takes the default below. Anything can be overridden from the
command line with `--set a.b=value`, which is what a sweep over one knob uses —
`--set training.epochs=3` — without editing or copying the file.
"""

import copy
import json
import os

from .spec import (experiment_slug, load_study, parse_sel, parse_train,
                   sel_name, train_name)

DEFAULTS = {
    'name': None,
    'study': {'train': None, 'val': None, 'test': None},
    'data': {
        'path': None,               # a directory of CSVs; None downloads + caches
        'cache_dir': os.path.expanduser('~/.cache/tsfm_data'),
        'n_blocks': 10,             # equal chronological blocks per series
        'seq_len': 96,
        'label_len': 48,
        'pred_len': 96,
        'budget': None,             # cap on training windows; None = all of them
        'budget_mode': 'even',      # how an over-supplied corpus is cut down
        'budget_seed': 0,
        'val_budget': None,         # exact evaluation/guidance quota; None uses all
        'test_budget': None,        # exact holdout quota; None uses all
        'prepared_root': None,      # frozen dataset artifact; bypasses raw CSVs
        'overlap': 'truncate',      # train source drawn from the val/test dataset
        'scale': 'self',            # per-series StandardScaler on un-evaluated blocks
        'context': False,           # let a block's first window reach backwards
        # {dataset: [block, ...]} held out of every scaler on top of this
        # triple's own val and test. A sweep fills it with the union over its
        # val axis plus test, so one series is scaled identically in every cell
        # and the losses are comparable across the grid.
        'held_out': None,
    },
    'model': {'name': 'cats'},      # plus that model's own knobs
    'training': {
        'epochs': 15,
        'batch_size': 32,
        'lr': 1e-4,
        'num_workers': 0,
        'seeds': [0],
        'gpu': 0,
        # 'match' scales a POOL arm's batch by selection.ratio, so an offline
        # subset takes the same number of optimiser steps, at the same windows
        # per step, as a batch selector that keeps `ratio` of every batch.
        # 'same' uses batch_size for every arm, which is what ran before this
        # existed — a pool arm then takes half the steps at double the batch.
        'pool_batch': 'match',
        # 'all' keeps every epoch's checkpoint, which is what `probe` needs and
        # what a large grid cannot afford: ~570 GB for 961 cells x 3 arms x 3
        # seeds of `cats`. 'last', or an integer N, keeps only the most recent
        # N and deletes the rest as it goes.
        'keep_checkpoints': 'all',
    },
    'selection': {
        'ratio': 0.5,
        'arms': ['full', 'random', 'greats', 'mmd_val'],
        'options': {},              # per-arm keyword arguments, {arm: {...}}
        'record': True,
    },
    'distance': {
        'repr': 'revin',
        'on': 'xy',                 # compare inputs, targets, or both
        'gamma': None,              # pin the RBF bandwidth; None fits it per study
        'metric': 'mmd2',           # the distance every figure and report reads
        'plot_metrics': None,       # extra panels, e.g. ["mmd2","energy"]; None = metric alone
        'extra_metrics': False,     # also compute energy / swd, for a robustness check
        'pool': 2000,               # windows kept per corpus before subsampling
        'n_samples': 500,           # windows per distance evaluation
        'repeats': 8,               # independent subsamples -> the error bar
        'n_proj': 256,              # slices for sliced Wasserstein
        'c2st': False,              # the classifier test is the slow one
        'seed': 0,
    },
    'report': {'metric': 'mse', 'summary': 'selected'},
    'out_dir': None,                # results ROOT; cells land in <root>/<slug>/<model>
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _coerce(text):
    """A `--set` value, read as JSON where it is JSON and as a string otherwise."""
    try:
        return json.loads(text)
    except ValueError:
        return text


def _apply_set(doc, assignments):
    for item in assignments or []:
        if '=' not in item:
            raise SystemExit(f'--set {item!r}: expected key.path=value')
        path, _, value = item.partition('=')
        node = doc
        keys = path.strip().split('.')
        for k in keys[:-1]:
            node = node.setdefault(k, {})
            if not isinstance(node, dict):
                raise SystemExit(f'--set {item!r}: {k} is not a section')
        node[keys[-1]] = _coerce(value.strip())
    return doc


class Config:
    """A resolved experiment. Attributes mirror the top-level sections."""

    def __init__(self, doc, source=None):
        doc = _merge(DEFAULTS, doc)
        self.source = source
        self.raw = doc
        for key in ('val_budget', 'test_budget'):
            value = doc['data'][key]
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise SystemExit(f'data.{key} must be a positive integer or null')
        for key in ('data', 'model', 'training', 'selection', 'distance', 'report'):
            setattr(self, key, doc[key])

        # Configs in this project spell data.path relative to mmd_proxy/. Make
        # that convention independent of the shell's current directory.
        data_path = self.data.get('path')
        if data_path and not os.path.isabs(data_path):
            package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.data['path'] = os.path.abspath(os.path.join(package_root, data_path))
        prepared = self.data.get('prepared_root')
        if prepared:
            if not os.path.isabs(prepared):
                base = os.path.dirname(os.path.abspath(source)) if source else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                prepared = os.path.join(base, prepared)
            self.data['prepared_root'] = os.path.abspath(prepared)
            from .data.prepared import load_manifest
            self.data['prepared_id'] = load_manifest(prepared)['dataset_id']

        study = doc['study'] or {}
        for k in ('train', 'val', 'test'):
            if not study.get(k):
                raise SystemExit(
                    f'study.{k} is required. Write it as [dataset, channel, '
                    '"start:end"], e.g. ["ETTh1", "OT", "0:8"] — a block range '
                    f'over the {doc["data"]["n_blocks"]} equal chronological '
                    'blocks the series is cut into, end exclusive.')
        self.train_sels = parse_train(study['train'])
        self.val_sel = parse_sel(study['val'], 'val')
        self.test_sel = parse_sel(study['test'], 'test')

        unknown = [a for a in self.selection['arms'] if a not in _arm_names()]
        if unknown:
            raise SystemExit(f'selection.arms {unknown}: unknown; '
                             f'have {sorted(_arm_names())}')
        if self.report.get('summary') not in ('selected', 'last'):
            raise SystemExit('report.summary must be "selected" or "last". '
                             'selected evaluates the validation-chosen epoch; '
                             'last evaluates the final epoch. Each policy opens '
                             'the holdout exactly once.')

        self.slug = experiment_slug(self.train_sels, self.val_sel, self.test_sel,
                                    doc['data']['n_blocks'])
        self.name = doc['name'] or self.slug
        # The model is a directory level rather than part of the slug: one
        # target, several backbones, side by side. It has to separate them
        # somehow — a test MSE is not comparable across architectures, and
        # `fingerprint` refuses to merge two that differ — and a nested
        # directory says that more plainly than a longer name would.
        # `out_dir` relocates the results *root*, not the experiment directory:
        # the per-cell slug still goes underneath it. Treating it as the whole
        # directory silently collapses every cell of a sweep onto one path, and
        # the fingerprint guard then refuses cells 2..N for being "a different
        # experiment" — which they are, but the collision was the bug.
        root = os.path.join(
            doc['out_dir'] or os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                'results'),
            self.slug)
        # The offline half of the experiment — the distances and the MMD subsets
        # — is model-independent by construction: no model is built to compute
        # it. So it lives one level up and is shared by every backbone run
        # against this target, which is both the honest structure and the one
        # that does not recompute a minutes-long greedy selection each time the
        # architecture changes.
        self.shared_dir = root
        self.out_dir = os.path.join(root, str(doc['model'].get('name', 'cats')))

    # -- convenience ------------------------------------------------------

    @property
    def arms(self):
        return list(self.selection['arms'])

    def arm_options(self, arm):
        options = self.selection.get('options', {})
        for suffix in ('_no_window_norm', '_history_norm'):
            if arm in ('mmd_val' + suffix, 'wasserstein_val' + suffix):
                base = arm.removesuffix(suffix)
                return dict(options.get(base, {})) | dict(options.get(arm, {}))
        return dict(options.get(arm, {}))

    @property
    def seeds(self):
        s = self.training['seeds']
        return [int(s)] if isinstance(s, int) else [int(x) for x in s]

    def describe(self):
        print(f'experiment  {self.name}', flush=True)
        print(f'  train     {train_name(self.train_sels)}', flush=True)
        print(f'  val       {sel_name(self.val_sel)}', flush=True)
        print(f'  test      {sel_name(self.test_sel)}', flush=True)
        print(f'  model     {self.model["name"]}', flush=True)
        print(f'  arms      {", ".join(self.arms)}   ratio '
              f'{self.selection["ratio"]}   seeds {self.seeds}', flush=True)
        print(f'  distance  repr={self.distance["repr"]} '
              f'on={self.distance["on"]}', flush=True)
        print(f'  out_dir   {self.out_dir}', flush=True)

    def fingerprint(self):
        """What has to match for two runs to belong in the same results file.

        Arms and seeds may extend an experiment. Training and selector settings
        may not: retaining an old arm while rerunning another at a new learning
        rate, epoch count, batch size, or warmup silently creates an unfair
        comparison in one results file.
        """
        return dict(
            self.data_fingerprint(),
            model=self.model,
            training={k: self.training[k] for k in
                      ('epochs', 'batch_size', 'lr', 'pool_batch')},
            **({'overlap_every_steps': self.training['overlap_every_steps']}
               if self.training.get('overlap_every_steps') else {}),
            selection_options=self.selection.get('options', {}),
            report={k: self.report[k] for k in ('metric', 'summary')},
        )

    def data_fingerprint(self):
        """The part of the identity that has nothing to do with the model.

        What `gap` and `subset` check, since neither builds a model and both
        write into the shared directory: two backbones must be able to reuse one
        set of subsets, and must not be able to reuse one computed over a
        different corpus or a different kernel.
        """
        def s(sel):
            return [sel.data, str(sel.channel), sel.start, sel.end]
        return {
            # Bump whenever the information boundary changes.  v2 excludes test
            # from bandwidth fitting, subset construction and probing, so no
            # pre-v2 gap/subset cache may be reused even if its geometry matches.
            'protocol': 'holdout-v2',
            'train': [s(x) for x in self.train_sels],
            'val': s(self.val_sel), 'test': s(self.test_sel),
            'data': {k: self.data[k] for k in
                     ('n_blocks', 'seq_len', 'label_len', 'pred_len', 'budget',
                      'budget_mode', 'budget_seed', 'overlap', 'scale', 'context',
                      'held_out')}
                    | {k: self.data[k] for k in ('val_budget', 'test_budget')
                       if self.data[k] is not None}
                    | ({'prepared_id': self.data['prepared_id']}
                       if self.data.get('prepared_root') else {}),
            'ratio': self.selection['ratio'],
            # `gamma` belongs here: the MMD-minimum subset is chosen *under* a
            # kernel, so a run with a different bandwidth chose different
            # windows. Without it, pinning or refitting gamma silently reuses
            # `subsets.json` from the old kernel and the arm trains on a subset
            # nothing in the study ever computed.
            'distance': {k: self.distance[k] for k in ('repr', 'on', 'gamma')},
        }

    def save(self, path):
        with open(path, 'w') as f:
            json.dump(self.raw, f, indent=2)
        return path


def _arm_names():
    from .selection.selectors import ARMS
    return set(ARMS)


def load_doc(path=None, assignments=None):
    """The merged config document, before it is validated into a `Config`.

    A sweep file declares `sweep.train` / `sweep.val` and may leave
    `study.train` / `study.val` empty, which `Config` refuses — so the sweep
    driver needs the raw document to build its cells from.
    """
    doc = load_study(path) if path else {}
    return _apply_set(doc, assignments)


def load_config(path=None, assignments=None):
    """A Config from a JSON file plus `--set key.path=value` overrides."""
    return Config(load_doc(path, assignments), source=path)
