"""The offline plan must be the online rule's choices, step for step."""
import types
import unittest

import numpy as np
import torch

from mmdproxy.config import Config, load_doc
from mmdproxy.selection.base import Context
from mmdproxy.selection.selectors import build_selector
from mmdproxy.training.loop import make_loader

OPTIONS = {'guiding_size': 6, 'start_step': 3}


class Data:
    def __init__(self, n, seed, flat=False):
        g = torch.Generator().manual_seed(seed)
        self.x, self.y = (torch.randn(n, 24, 1, generator=g) for _ in 'xy')
        if flat:
            self.x[:] = .5
    def __len__(self): return len(self.x)
    def __getitem__(self, i): return self.x[i], self.y[i]


def context(flat=False):
    cfg = Config(load_doc('configs/smoke.json'))
    cfg.training.update(batch_size=8, epochs=3)
    bundle = types.SimpleNamespace(train=Data(42, 1), val=Data(20, 2, flat), pred_len=24)
    return Context(bundle=bundle, cfg=cfg, device='cpu', gamma=.01, pred_len=24)


def run(arm, ctx, seed=0, order_seed=None):
    selector = build_selector(arm, .5, seed, OPTIONS)
    selector.start_run(ctx)
    loader = make_loader(ctx.bundle.train, 8, indexed=True, seed=seed if order_seed is None else order_seed)
    picks, step = [], 0
    for _ in range(3):
        for batch in loader:
            idx, _ = selector.select_batch(None, batch[:-1], step, ctx)
            picks.append(batch[-1].numpy()[np.asarray(idx)])
            step += 1
    return np.array(picks), selector


class PlannedMMDTests(unittest.TestCase):
    def test_same_picks_as_online_including_random_start(self):
        for seed in (0, 1):
            np.testing.assert_array_equal(run('mmd_planned', context(), seed)[0], run('mmd_online', context(), seed)[0])

    def test_same_fallback_when_every_guide_window_is_flat(self):
        planned, selector = run('mmd_planned', context(flat=True))
        np.testing.assert_array_equal(planned, run('mmd_online', context(flat=True))[0])
        self.assertEqual(selector.info()['empty_guide_steps'], 15 - 3)

    def test_keeps_half_of_every_batch_and_changes_between_epochs(self):
        picks, selector = run('mmd_planned', context())
        self.assertEqual(picks.shape, (15, 4))
        self.assertEqual(selector.info()['planned_steps'], 15)
        self.assertNotEqual(set(picks[5:10].ravel()), set(picks[10:].ravel()))

    def test_planning_leaves_the_global_random_state_alone(self):
        torch.manual_seed(5); np.random.seed(5)
        before = torch.get_rng_state(), np.random.get_state()[1].copy()
        build_selector('mmd_planned', .5, 0, OPTIONS).start_run(context())
        self.assertTrue(torch.equal(before[0], torch.get_rng_state()))
        np.testing.assert_array_equal(before[1], np.random.get_state()[1])

    def test_another_batch_order_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, 'another batch'):
            run('mmd_planned', context(), 0, order_seed=7)


if __name__ == '__main__':
    unittest.main()
