#!/usr/bin/env python3
"""Recording machinery for the *selection-corpus* study.

The question
------------
`run_source.py` asks which training corpus produces the best model. This study
asks what a selection algorithm does to a corpus that is already fixed:

    train = one source        e.g. ["ETTh1", "OT", "0:8"]
    val   = one block         e.g. ["ETTh1", "OT", "8:9"]
    test  = one block         e.g. ["ETTh1", "OT", "9:10"]

One training source, one val block, one test block, and one run per selection
method. Every method sees the same windows in the same order; the only thing
that differs is which half of each batch it keeps. Every kept window is written
down, epoch by epoch, and the resulting corpus is then treated as a dataset in
its own right: how far is it from val, how far from test, and does that change
as training goes on?

Selection is a *resampling* of the training pool. `select_gap.py` measures the
distance from that resampling to val and to test, so the study reads: does
gradient-based selection actually move the training distribution toward the
target, and if so, toward val (which it is optimising against) or toward test
(which is what anyone cares about)?

How the recording works
-----------------------
Not by editing the training scripts. Every method — present and future — funnels
its post-selection batch through exactly one call:

    train.py:269                loss = training_step(model, batch, ...)
    train_greats.py:699         loss = training_step(model, train_batch, ...)
    train_greats_saga.py:701    loss = training_step(model, train_batch, ...)
    train_greats_saba_new.py    loss = _weighted_training_loss(...) or training_step(...)

and each of those names is a module global in the arm's own namespace
(train_greats.py:48 and friends rebind `_cats_train.training_step` into
themselves). So `recording()` rebinds them the same way `patched_providers`
rebinds the data providers, and what it captures is by construction the batch the
optimiser then steps on — not a reconstruction of it.

Windows, not indices
--------------------
`train_greats_savesamples.py` records selections as *dataset indices*, which is
the right shape for asking when in the series a window came from. This study
does not ask that — the corpus is a bag of windows and time is not part of the
question — so the windows themselves are recorded. Three things follow:

  * every method is covered without a `_savesamples` copy of its script, so a
    new method is wired in by adding a `METHODS` entry and nothing else;
  * the warmup steps are recorded correctly. The index dumps log the *whole*
    batch as `selected` during warmup (train_greats_savesamples.py:360), which
    for the baseline arm — random selection at every step, never "active" — would
    describe a corpus it never trained on;
  * `select_gap.py` needs no dataset rebuild: the array it measures is the array
    the model consumed.

A window is stored as the concatenation the geometry already uses,
`[x ; y[-pred_len:]]` of shape [seq_len + pred_len, C], which is exactly what
`MultiSpanDataset.window_array(on='xy')` returns for the same window — so a
recorded corpus and the val/test blocks are directly comparable arrays.
"""

import os
import sys
import contextlib

import numpy as np
import torch

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

import run_ablation
from run_ablation import METHODS, is_guided, guiding_dataset  # noqa: F401


# ---------------------------------------------------------------------------
# The arms
# ---------------------------------------------------------------------------
#
# `saga` is registered into run_ablation's shared registry rather than kept in a
# private copy, because `_import_method` and `_argv_for` read that dict — this is
# the extension point its docstring describes. Registration is idempotent and
# additive: the other two pipelines gain an available method and change in no
# other way.
#
# The distinction the study rests on:
#
#   baseline  random 50% of every batch (train.py:265-267, via --select_ratio).
#             Not "no selection" — it is the null selector, and the corpus it
#             produces is the reference every other method's corpus is read
#             against. `full` below is the no-selection anchor.
#   greats    ghost-gradient top-50% against a fresh guiding minibatch.
#   saga      the same top-k, but the guiding direction is a SAGA control-variate
#             estimate of the *whole* val pool's gradient rather than one
#             32-sample mean. If selection moves the corpus toward val, this is
#             the arm that should move it further.

# `saga` and `full` are defined in run_ablation.METHODS, the shared arm registry,
# and re-exported above. They used to be registered here instead, which meant
# they existed only once *this* module had been imported — so `run_source.py`,
# which has no reason to import it, could not run them at all.
#
# `full` is the no-selection anchor: train.py with the whole batch kept. Its
# recorded corpus is the training pool itself (each window once per epoch), which
# is what makes it the flat line every selector's curve is measured against. It
# is a METHODS entry rather than a plot-time constant so that it is trained too —
# the test losses stay comparable.

# What SELECT.sh runs unless told otherwise.
SELECT_METHODS = ['baseline', 'greats', 'saga']


# ---------------------------------------------------------------------------
# The recorder
# ---------------------------------------------------------------------------

class SelectionRecorder:
    """The windows each step actually trained on, bucketed by epoch.

    Epoch boundaries are derived by counting rather than observed, because the
    training loops do not expose them: `steps_per_epoch` is exact here because
    the patched provider builds the train loader with `drop_last=True`, so every
    epoch is `len(train_ds) // batch_size` steps and one `training_step` call
    each. `check()` asserts the count came out whole, which is the only way a
    silent mismatch — a method that scores twice per step, say — could be caught.

    `cap` bounds memory. A corpus of 4,000 windows already gives `select_gap.py`
    eight independent 500-window subsamples, which is what its error bars are
    made of, so keeping more would cost RAM and buy no precision. Windows above
    the cap are kept by reservoir sampling (Algorithm R), so what is stored is a
    uniform sample of the epoch's selections and not its first `cap` of them —
    the first `cap` would be the first fraction of an epoch, and selection
    behaviour changes within an epoch as the model moves.
    """

    def __init__(self, steps_per_epoch, n_epochs, pred_len, cap=4000, seed=0):
        self.steps_per_epoch = int(steps_per_epoch)
        self.n_epochs = int(n_epochs)
        self.pred_len = int(pred_len)
        self.cap = int(cap)
        self.rng = np.random.default_rng(seed)
        self.calls = 0
        self._res = {}      # epoch -> list of [T, C] windows (the reservoir)
        self.counts = {}    # epoch -> how many windows were actually selected
        self.batch_sizes = []

    # -- capture ----------------------------------------------------------

    @property
    def epoch(self):
        """1-based epoch this call belongs to, clamped to the run's length."""
        return min(self.calls // self.steps_per_epoch + 1, self.n_epochs)

    def observe(self, batch):
        """One post-selection batch. Called once per optimiser step."""
        x, y = batch[0], batch[1]
        if not torch.is_tensor(x):
            return
        # [B, seq_len + pred_len, C] — the same concatenation
        # MultiSpanDataset.window_array(on='xy') returns for a window, so a
        # recorded corpus and the val/test blocks are the same kind of array.
        W = torch.cat([x[:, :, :], y[:, -self.pred_len:, :]], dim=1)
        W = W.detach().to('cpu', torch.float32).numpy()

        ep = self.epoch
        res = self._res.setdefault(ep, [])
        n = self.counts.get(ep, 0)
        for w in W:
            if len(res) < self.cap:
                res.append(w)
            else:
                # Algorithm R: the (n+1)-th item replaces a uniformly chosen
                # slot with probability cap/(n+1), which leaves the reservoir a
                # uniform sample of everything seen so far.
                j = int(self.rng.integers(0, n + 1))
                if j < self.cap:
                    res[j] = w
            n += 1
        self.counts[ep] = n
        self.batch_sizes.append(int(W.shape[0]))
        self.calls += 1

    # -- results ----------------------------------------------------------

    @property
    def epochs(self):
        return sorted(self._res)

    def corpus(self, epoch):
        """[N, T, C] float32 stack of the windows kept in one epoch."""
        r = self._res.get(epoch)
        return np.stack(r).astype(np.float32) if r else None

    def save(self, path):
        """One .npz per run: `e{k}` per epoch, plus the bookkeeping."""
        arrays = {f'e{k}': self.corpus(k) for k in self.epochs}
        arrays = {k: v for k, v in arrays.items() if v is not None}
        np.savez_compressed(
            path,
            epochs=np.array(self.epochs, dtype=int),
            counts=np.array([self.counts[k] for k in self.epochs], dtype=np.int64),
            kept=np.array([len(self._res[k]) for k in self.epochs], dtype=np.int64),
            **arrays)
        return path

    def summary(self):
        bs = np.array(self.batch_sizes) if self.batch_sizes else np.array([0])
        return {
            'steps': self.calls,
            'steps_per_epoch': self.steps_per_epoch,
            'epochs_seen': self.epochs,
            'selected_per_epoch': {int(k): int(self.counts[k]) for k in self.epochs},
            'kept_per_epoch': {int(k): int(len(self._res[k])) for k in self.epochs},
            'cap': self.cap,
            'mean_kept_per_step': float(bs.mean()),
        }

    def check(self):
        """Whole epochs, and at least one window per epoch. Raises otherwise.

        A recorder that silently under-counted would still write a corpus and
        still produce a plot — one describing an epoch boundary that is off by a
        few steps, with nothing anywhere to say so.
        """
        if self.calls == 0:
            raise RuntimeError(
                'nothing was recorded: no training_step call was intercepted. The '
                'arm module has to be imported before entering `recording()` — the '
                "patch works by rebinding the name in the module's own globals.")
        if self.calls % self.steps_per_epoch:
            raise RuntimeError(
                f'{self.calls} recorded steps is not a whole number of epochs of '
                f'{self.steps_per_epoch}. The epoch a window is filed under is '
                'derived from the step count, so this would mis-bucket the corpus.')
        return True


# ---------------------------------------------------------------------------
# The patch
# ---------------------------------------------------------------------------

# Both call sites take the batch as the second positional argument —
# `training_step(model, batch, device, args)` and
# `_weighted_training_loss(model, batch, sample_weights, device, args)` — so one
# wrapper covers both without knowing which it wrapped.
_STEP_NAMES = ('training_step', '_weighted_training_loss')


@contextlib.contextmanager
def recording(mod, recorder: SelectionRecorder):
    """Capture every batch `mod`'s training loop steps on, then restore it.

    Restoring matters for the same reason it does for the providers: the runner
    trains every method in one process, and these modules share objects — a
    leaked patch would file the next arm's batches into this arm's corpus.
    """
    saved = []
    for name in _STEP_NAMES:
        fn = getattr(mod, name, None)
        if fn is None:
            continue

        def make(fn):
            def wrapper(*a, **kw):
                if len(a) >= 2:
                    recorder.observe(a[1])
                return fn(*a, **kw)
            return wrapper

        saved.append((name, fn))
        setattr(mod, name, make(fn))
    if not saved:
        raise RuntimeError(
            f'{mod.__name__} exposes neither of {_STEP_NAMES}; there is no single '
            'point where its selected batch becomes the update, so this study '
            'cannot record it.')
    try:
        yield recorder
    finally:
        for name, fn in saved:
            setattr(mod, name, fn)


# ---------------------------------------------------------------------------
# Reading a saved run back
# ---------------------------------------------------------------------------

def load_corpus(path):
    """{epoch: [N, T, C]} plus counts, from a .npz written by `save`."""
    z = np.load(path)
    epochs = [int(k) for k in z['epochs']]
    return {
        'epochs': epochs,
        'windows': {k: z[f'e{k}'] for k in epochs if f'e{k}' in z},
        'counts': {k: int(c) for k, c in zip(epochs, z['counts'])},
        'kept': {k: int(c) for k, c in zip(epochs, z['kept'])},
    }


def corpus_path(out_dir, method, seed):
    return os.path.join(out_dir, 'selected', f'{method}_seed{seed}.npz')


def slice_on(W, on, seq_len):
    """`window_array`'s `on` convention, applied to a recorded [N, T, C] stack."""
    if on == 'x':
        return W[:, :seq_len]
    if on == 'y':
        return W[:, seq_len:]
    return W
