"""Offline selection restricted to one random batch at a time."""
import unittest
from unittest import mock

import numpy as np

from mmdproxy.config import Config, load_doc
from mmdproxy.distance import represent, select as mmd_select
from mmdproxy.selection.base import Context
from mmdproxy.selection.selectors import build_selector

ARMS = ('mmd_val_stepwise', 'wasserstein_val_stepwise')


def context(n=72, seed=0):
    rng = np.random.default_rng(seed)
    windows, target = rng.normal(size=(n, 6, 1)), rng.normal(size=(20, 6, 1)) + 1
    bundle = mock.Mock(train=list(range(n)), pred_len=3)
    bundle.windows.side_effect = lambda role, **_: windows if role == 'train' else target
    ctx = Context(bundle=bundle, cfg=Config(load_doc('configs/smoke.json')),
                  device='cpu', gamma=.1, pred_len=3)
    return ctx, windows, target


class StepwiseTests(unittest.TestCase):
    def test_every_batch_gives_up_half_and_the_size_matches_the_pool_proxy(self):
        ctx, *_ = context(72)      # 32 + 32 + 8
        order = np.random.default_rng(0).permutation(72)
        for arm in ARMS:
            with self.subTest(arm=arm):
                positions, _ = build_selector(arm, .5).select_pool(ctx)
                self.assertEqual(len(np.unique(positions)), 36)
                self.assertEqual([len(np.intersect1d(positions, order[a:b]))
                                  for a, b in ((0, 32), (32, 64), (64, 72))], [16, 16, 4])
                self.assertTrue(all(c.args[0] in ('train', 'val')
                                    for c in ctx.bundle.windows.call_args_list))

    def test_each_batch_is_the_mmd_choice_within_that_batch(self):
        ctx, windows, target = context(64)
        order = np.random.default_rng(0).permutation(64)
        expected = [order[a:a+32][mmd_select(represent(windows[order[a:a+32]]), represent(target),
                                             .5, .1)['positions']] for a in (0, 32)]
        positions, _ = build_selector('mmd_val_stepwise', .5).select_pool(ctx)
        np.testing.assert_array_equal(positions, np.sort(np.concatenate(expected)))

    def test_a_batch_as_large_as_the_pool_recovers_mmd_val(self):
        ctx, *_ = context(72)
        whole, _ = build_selector('mmd_val', .5).select_pool(ctx)
        step, _ = build_selector('mmd_val_stepwise', .5, options={'select_batch': 72}).select_pool(ctx)
        np.testing.assert_array_equal(whole, step)

    def test_settings_are_part_of_the_cached_signature(self):
        ctx, *_ = context()
        base = build_selector(ARMS[0], .5).signature(ctx)
        for options in ({'select_batch': 16}, {'partition_seed': 1}):
            self.assertNotEqual(base, build_selector(ARMS[0], .5, options=options).signature(ctx))
        self.assertEqual(base, build_selector(ARMS[0], .5, seed=5).signature(ctx))


    def test_flat_guide_windows_are_ignored_only_when_asked(self):
        ctx, windows, target = context(64)
        moving = target.copy()
        flat = np.concatenate([np.full((30, 3, 1), .5), np.random.default_rng(3).normal(size=(30, 3, 1))], 1)
        def serve(guide):
            def windows_(role, on='xy', **_):
                w = windows if role == 'train' else guide
                return w[:, :3] if on == 'x' else w
            c, *_ = context(64)
            c.bundle.windows.side_effect = windows_
            return c
        drop = {'drop_flat_guide': True}
        for arm in ARMS:
            with self.subTest(arm=arm):
                pick = lambda guide, **o: build_selector(arm, .5, options=o).select_pool(serve(guide))[0]
                mixed = np.concatenate([moving, flat])
                np.testing.assert_array_equal(pick(mixed, **drop), pick(moving))
                self.assertFalse(np.array_equal(pick(mixed), pick(moving)))
                np.testing.assert_array_equal(pick(moving, **drop), pick(moving))
                np.testing.assert_array_equal(pick(flat, **drop), pick(flat))
        base = build_selector(ARMS[0], .5).signature(ctx)
        self.assertNotIn('drop_flat_guide', base)
        self.assertNotEqual(base, build_selector(ARMS[0], .5, options=drop).signature(ctx))


if __name__ == '__main__':
    unittest.main()
