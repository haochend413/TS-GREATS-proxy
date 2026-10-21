"""The backbones that live in `demos/`, wired in without being copied.

`cats` and `dlinear` are vendored into this package and stand alone. The other
six — LSINet, MLF, PDF, SEMixer, TFPS, TimeXer — are not: each is a `model.py`
plus its own `layers/` directory of two to nine files, and copying ~20 files per
model would be twenty files that silently go stale the first time the demo
changes.

So this loads them in place, and reuses each demo's *own* `build_args()` and
`build_model()` rather than re-deriving the config namespace here. That matters
more than it looks: MLF computes `patchLen_stride_all` from `fixed_patch_num`,
LSINet derives `patch_len` and `stride` from `maximum_patch_num`, SEMixer picks
scale factors — re-implementing any of that would be a second definition free to
drift from the first. Calling their builder means a model is configured exactly
as its own scripts configure it, and a new model is a one-line table entry.

The cost is an explicit dependency: these six need `demos/` present. The failure
is reported plainly rather than as an ImportError from three frames down.

Three shapes have to be normalised, and they differ per model — hence `SPECS`
rather than one convention:

    forward output   several return a tuple, and the prediction is not always in
                     the same place. LSINet gives `(prediction, aux_loss)` and
                     MLF `(prediction, scale_rec, scale_patch)` — prediction
                     first — while TFPS gives `(s_time, s_freq, prediction)`,
                     prediction last. Guessing "the last element" silently trains
                     on LSINet's auxiliary loss instead of its forecast, which is
                     a bug that produces numbers rather than an error. The index
                     is read off each demo's own `training_step`.
    forward arity    MLF and TimeXer take `(x, x_mark, dec_inp, y_mark)`; the
                     rest take `(x)`.
    argv             their `build_args()` calls `parse_args()`, which reads
                     `sys.argv`. It is swapped for the duration of the call.

Time features are fed as zeros
------------------------------
The two mark-taking models are given zero marks and a zero `dec_inp` rather than
the real time features. That is a simplification, and the reason to accept it is
uniformity: every forward in this package — training, evaluation and the
ghost-gradient scoring pass — then calls `model(x)` identically, so a model
cannot be scored under one input convention and trained under another. It costs
those two models their time embeddings; every arm within a model still sees the
same thing, so the comparison the study makes is unaffected, and half the
datasets here (SWaT, PSM, the Monash conversions without a date axis) supply
zero marks anyway.
"""

import contextlib
import importlib.util as ilu
import os
import sys

import torch.nn as nn

DEMOS_DIR = os.path.abspath(os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    '..', 'demos'))

# key -> the directory under demos/. `cats_demo` is the demo's own CATS, kept
# beside the vendored `cats` so the two can be compared if they ever diverge.
# What TFPS declares for these five; MLF and PDF read them but declare neither
# the flags nor the values.
_REVIN = {'individual': 0, 'revin': 1, 'affine': 0, 'subtract_last': 0,
          'padding_patch': 'end'}

# `out` is the index of the prediction in a tuple return, taken from that demo's
# own training_step. `marks` says the forward takes (x, x_mark, dec_inp, y_mark).
# `patch` adds attributes the demo's build_model fails to set — see MLF.
SPECS = {
    # LSINet's builder resolves its own device as "cuda if available else cpu",
    # so on a Mac it hands the model `cpu` while the run trains on `mps`. Forced
    # to the run's actual device rather than filled, since it is already set.
    'lsinet':    dict(dir='LSINet',  out=0, marks=False,
                      force={'device': '@device'}),
    # MLF and PDF cannot be built by their own scripts: their `build_model`
    # omits the RevIN-family flags their backbones read, and neither declares
    # them as arguments either. The values below are NOT theirs — they are the
    # defaults TFPS declares for the identical flags, supplied so the two models
    # run at all. Treat an MLF or PDF result as "this backbone under standard
    # RevIN settings", not as the authors' configuration, and fix the builders
    # upstream if the exact recipe matters.
    'mlf':       dict(dir='MLF',     out=0, marks=True,
                      patch=dict(_REVIN,
                                 patch_len=lambda c: c.patchLen_stride_all[-1][0],
                                 stride=lambda c: c.patchLen_stride_all[-1][1])),
    'pdf':       dict(dir='PDF',     out=0, marks=False, patch=dict(_REVIN)),
    'semixer':   dict(dir='SEMixer', out=0, marks=False),
    # TFPS routes channels through time- and frequency-clustered experts, and
    # with one channel that clustering degenerates: the forward returns nan at
    # enc_in=1 and is well behaved at enc_in=7. Every corpus in this study is
    # one channel wide, so TFPS cannot be run here — refused explicitly, because
    # a nan that trains for fifteen epochs and reports a number is worse than an
    # error.
    'tfps':      dict(dir='TFPS',    out=2, marks=False, min_channels=2),
    'timexer':   dict(dir='TimeXer', out=0, marks=True),
    'cats_demo': dict(dir='CATS',    out=0, marks=False),
}

DEMO_DIRS = {k: v['dir'] for k, v in SPECS.items()}

# Flags every demo's build_args understands, which is where the geometry and the
# usual model size knobs are passed through. Anything else in the config's
# `model` block is forwarded too, so a model-specific flag (--period for PDF,
# --fixed_patch_num for MLF) works without this table knowing about it.
_GEOMETRY = ('seq_len', 'label_len', 'pred_len')

_LOADED = {}

# Every demo imports its backbone as the bare name `model`, and several import a
# `layers` package out of their own directory. Those names are global in
# sys.modules, so whichever demo loads first wins and the next one silently gets
# the previous one's backbone — which surfaces far downstream as a config
# mismatch ("Namespace has no attribute dec_in") rather than as an import error.
# They are dropped before each load so each demo resolves its own; already
# loaded modules are unaffected, since their classes are bound by reference.
_GENERIC = ('model', 'layers', 'utils', 'data_provider')


def _purge():
    for name in list(sys.modules):
        if name.split('.')[0] in _GENERIC:
            del sys.modules[name]


def _device():
    """Fallback only. Mirrors the training loop's choice, MPS included — a
    Mac trains on `mps`, and a model told `cpu` while the batch is on `mps`
    fails at its first forward."""
    import torch
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


@contextlib.contextmanager
def _argv(args):
    saved = sys.argv
    sys.argv = ['mmdproxy'] + list(args)
    try:
        yield
    finally:
        sys.argv = saved


@contextlib.contextmanager
def _syspath(path):
    """`demos/<X>` at the FRONT, so `from layers.X import ...` finds that
    model's own layers rather than another model's directory of the same name."""
    sys.path.insert(0, path)
    try:
        yield
    finally:
        try:
            sys.path.remove(path)
        except ValueError:
            pass


def _load(key):
    """The demo's `train.py` as a module, with its directory importable."""
    if key in _LOADED:
        return _LOADED[key]
    sub = DEMO_DIRS[key]
    root = os.path.join(DEMOS_DIR, sub)
    path = os.path.join(root, 'train.py')
    if not os.path.exists(path):
        raise SystemExit(
            f'model {key!r} needs {path}, which does not exist. The demo '
            'backbones are loaded from the demos/ tree rather than copied into '
            'this package; use model "cats" or "dlinear" for a standalone run.')
    with _syspath(root), _syspath(DEMOS_DIR):
        _purge()
        spec = ilu.spec_from_file_location(f'demo_{key}_train', path)
        mod = ilu.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    for fn in ('build_args', 'build_model'):
        if not hasattr(mod, fn):
            raise SystemExit(f'{path} has no {fn}()')
    _LOADED[key] = (mod, root)
    return _LOADED[key]


class _Wrapped(nn.Module):
    """A demo model whose forward is `model(x) -> [B, pred_len, C]`.

    Auxiliary outputs are dropped: LSINet's `loss_inf_all` and MLF's
    `scale_rec`/`scale_patch` are terms their own recipes add to the loss, and
    this package trains every arm on the forecasting MSE alone. A run here is
    therefore comparable across arms and across models, but is not a
    reproduction of any model's published training procedure.
    """

    def __init__(self, inner, root, out_index, marks, seq_len, pred_len,
                 label_len):
        super().__init__()
        self.inner = inner
        self._root = root
        self._out = out_index
        self._marks = marks
        self._geom = (seq_len, pred_len, label_len)

    def forward(self, x):
        # The demo's own directory has to be importable during forward too:
        # some backbones import lazily inside their forward path.
        with _syspath(self._root):
            if self._marks:
                seq_len, pred_len, label_len = self._geom
                B, _, C = x.shape
                z = lambda t: x.new_zeros((B, t, 4))     # noqa: E731
                dec = x.new_zeros((B, label_len + pred_len, C))
                out = self.inner(x, z(seq_len), dec, z(label_len + pred_len))
            else:
                out = self.inner(x)
        if isinstance(out, (tuple, list)):
            out = out[self._out]
        return out


def build(spec, enc_in, seq_len, pred_len, device=None):
    key = spec.get('name')
    info = SPECS[key]
    need = info.get('min_channels', 1)
    if enc_in < need:
        raise SystemExit(
            f'model {key!r} needs at least {need} channels and this study is '
            f'{enc_in}-channel. {DEMO_DIRS[key]} clusters across channels, and '
            'with one channel its forward returns nan rather than failing — so '
            'it is refused here instead of silently training on nan. Use '
            'another backbone for a univariate study.')
    mod, root = _load(key)
    label_len = spec.get('label_len', seq_len // 2)

    argv = []
    for k in _GEOMETRY:
        v = {'seq_len': seq_len, 'pred_len': pred_len,
             'label_len': spec.get('label_len', seq_len // 2)}[k]
        argv += [f'--{k}', str(v)]
    # Everything else the config named, forwarded verbatim. A bool is a store_true
    # flag in their parsers, so it is passed as a bare flag when true and omitted
    # when false rather than as `--flag False`, which argparse would read as true.
    for k, v in (spec or {}).items():
        if k in ('name',) + _GEOMETRY:
            continue
        if isinstance(v, bool):
            if v:
                argv.append(f'--{k}')
        elif isinstance(v, (list, tuple)):
            argv += [f'--{k}'] + [str(x) for x in v]
        else:
            argv += [f'--{k}', str(v)]

    with _syspath(root), _syspath(DEMOS_DIR), _argv(argv):
        try:
            ns = mod.build_args()
        except SystemExit as e:
            raise SystemExit(
                f'model {key!r} rejected its flags {argv}: {e}. Only keys that '
                f'{DEMO_DIRS[key]}/train.py defines as arguments can appear in '
                'the config\'s "model" block.')
        patch = dict(info.get('patch') or {})
        # Geometry as a last-resort fallback for every model. Applied only where
        # the demo's own builder left the attribute missing or None, so a model
        # that sets these itself is untouched.
        patch.setdefault('seq_len', seq_len)
        patch.setdefault('context_window', seq_len)
        patch.setdefault('pred_len', pred_len)
        # LSINet's builder passes a device; MLF's backbone reads one and its
        # builder does not. Resolved the same way every training run does.
        patch.setdefault('device', device or _device())
        for k, v in patch.items():
            _patched_build(mod, k, v)
        for k, v in (info.get('force') or {}).items():
            _patched_build(mod, k, (device or _device()) if v == '@device' else v,
                           force=True)
        inner = mod.build_model(ns, enc_in)
    return _Wrapped(inner, root, info['out'], info['marks'],
                    seq_len, pred_len, label_len)


def _patched_build(mod, key, value, force=False):
    """Fill an attribute the demo's own builder forgets to set.

    It has to be applied to the namespace `Model` receives, not to the parsed
    arguments: `build_model` constructs a *fresh* `cfg` Namespace and hands that
    to the model, so anything added to `args` never arrives. So `Model` itself is
    wrapped, and the default is filled in only when the demo left it unset.

    Wrapping rather than editing the demo: the fix belongs upstream, and a copy
    of their builder here would drift from it.
    """
    if getattr(mod, '_mmdproxy_patched', None) is None:
        orig = mod.Model

        def Model(configs, *a, **kw):
            for k, v in list(mod._mmdproxy_forced.items()):
                # Overridden even when the demo set it. LSINet's builder picks
                # `cuda if available else cpu`, which is simply wrong on a Mac —
                # the run trains on mps — and it allocates internal tensors on
                # whatever it was told.
                setattr(configs, k, v(configs) if callable(v) else v)
            for k, v in mod._mmdproxy_patched.items():
                # Missing *or* left as None: MLF's builder sets
                # `context_window = None` as a placeholder it never fills, which
                # is as unusable as not setting it at all.
                if getattr(configs, k, None) is None:
                    # A callable is given the config, for values the demo
                    # derives rather than declares (MLF's patch_len comes out
                    # of the per-scale table its builder computes).
                    setattr(configs, k, v(configs) if callable(v) else v)
            return orig(configs, *a, **kw)

        mod._mmdproxy_patched = {}
        mod._mmdproxy_forced = {}
        mod.Model = Model
    (mod._mmdproxy_forced if force else mod._mmdproxy_patched)[key] = value


def defaults(key):
    """The demo's own argparse defaults, for reference."""
    mod, root = _load(key)
    with _syspath(root), _syspath(DEMOS_DIR), _argv([]):
        return vars(mod.build_args())


DEFAULTS = {}      # each demo owns its defaults; nothing is restated here
