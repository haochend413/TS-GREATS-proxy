"""The model registry.

A model is anything that maps `[B, seq_len, C]` to `[B, pred_len, C]` and is
built by a `build(spec, enc_in, seq_len, pred_len)` function. Register it here
and it is available as `"model": {"name": "..."}` in a config, with no other
change anywhere — the training loop, the evaluator and the gradient selector all
take the model as an argument.

Two requirements, both of which the gradient selector depends on:

  * the parameters that matter are `nn.Linear` and `nn.LayerNorm` leaves, since
    those are the layers `selection.greats` can score with a ghost gradient. A
    model built from other layer types still trains; it just falls back to
    keeping the whole batch, which the run reports rather than hides.
  * the model instance-normalises each window itself, so that `revin` really is
    the representation it sees and the distance side is measuring the same thing
    the gradients are.
"""

import importlib

# Vendored here, and standalone.
BUILDERS = {
    'cats': 'mmdproxy.models.cats',
    'dlinear': 'mmdproxy.models.dlinear',
}

# Loaded from the demos/ tree instead of copied, because each is a model.py plus
# its own layers/ directory. See mmdproxy.models.demo for why, and for the two
# shapes it normalises.
from .demo import DEMO_DIRS  # noqa: E402

BUILDERS.update({k: 'mmdproxy.models.demo' for k in DEMO_DIRS})


def build_model(spec, enc_in, seq_len, pred_len, device=None):
    """`spec` is the config's `model` block; `spec['name']` picks the backbone.

    `device` is the device the run will train on. Most backbones do not care —
    `.to(device)` moves them — but LSINet and MLF store a device in their config
    and allocate tensors on it internally, so a guess here that disagrees with
    the run's actual device fails at the first forward.
    """
    name = (spec or {}).get('name', 'cats')
    if name not in BUILDERS:
        raise SystemExit(f'unknown model {name!r}; have {sorted(BUILDERS)}')
    mod = importlib.import_module(BUILDERS[name])
    return mod.build(spec or {}, enc_in, seq_len, pred_len, device=device)


def model_defaults(name):
    if name not in BUILDERS:
        raise SystemExit(f'unknown model {name!r}; have {sorted(BUILDERS)}')
    if name in DEMO_DIRS:
        from .demo import defaults
        return defaults(name)
    return dict(importlib.import_module(BUILDERS[name]).DEFAULTS)
