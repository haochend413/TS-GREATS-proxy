"""Is an MMD-minimum subset a good proxy for online GREATS data selection?

For one training corpus, one validation block and one test block, this trains a
ladder of arms that differ only in *which* windows they keep, and then asks at
four levels whether the offline, model-free, distribution-matching choice and
the online, gradient-based one are the same choice.

    from mmdproxy import load_config, build_bundle
    cfg = load_config('configs/etth1_self.json')
    bundle = build_bundle(cfg)

The stages are in `mmdproxy.experiment` and are driven by `run.py`.
"""

from .config import Config, load_config
from .data import Bundle, build_bundle
from .spec import Sel, parse_sel, parse_train

__all__ = ['Config', 'load_config', 'Bundle', 'build_bundle', 'Sel', 'parse_sel',
           'parse_train']
