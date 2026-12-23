import unittest
from unittest import mock

import numpy as np

from mmdproxy.config import Config, load_doc
from mmdproxy.distance import select as mmd_select
from mmdproxy.distance.reprs import rep_history
from mmdproxy.distance.wasserstein import select as wasserstein_select
from mmdproxy.selection.base import Context
from mmdproxy.selection.selectors import build_selector


class HistoryNormalizationTests(unittest.TestCase):
    def test_future_never_sets_statistics_and_channels_are_independent(self):
        windows = np.array([[[0., 10.], [2., 14.], [10., 100.], [12., 120.]]])
        mean = np.array([1., 12.])
        std = np.sqrt(np.array([1., 4.]) + 1e-5)
        expected = (windows - mean) / std
        np.testing.assert_allclose(rep_history(windows, 2), expected.reshape(1, -1))
        changed = windows.copy()
        changed[:, 2:] += 10000
        np.testing.assert_array_equal(rep_history(changed, 2, 'x'), rep_history(windows, 2, 'x'))
        np.testing.assert_allclose(rep_history(windows, 2, 'y'), expected[:, 2:].reshape(1, -1))
        self.assertTrue(np.isfinite(rep_history(np.ones((2, 4, 3)), 2)).all())

    def test_both_methods_match_history_normalized_oracles_for_every_portion(self):
        rng = np.random.default_rng(29)
        windows = rng.normal(size=(12, 6, 2)) + np.arange(12)[:, None, None]
        target = windows[6:10] + .1
        original = windows.copy()
        for on in ('xy', 'x', 'y'):
            cfg = Config(load_doc('configs/smoke.json'))
            cfg.distance['on'] = on
            bundle = mock.Mock(train=list(range(12)), seq_len=3, pred_len=3)
            bundle.windows.side_effect = lambda role, **kw: windows if role == 'train' else target
            ctx = Context(bundle=bundle, cfg=cfg, device='cpu', gamma=.02, repr_name='revin', pred_len=3)
            P, T = rep_history(windows, 3, on), rep_history(target, 3, on)
            for arm, oracle in (
                ('mmd_val_history_norm', mmd_select(P, T, .5, .02)),
                ('wasserstein_val_history_norm', wasserstein_select(P, T, .5)),
            ):
                with self.subTest(arm=arm, on=on):
                    selector = build_selector(arm, .5)
                    positions, _ = selector.select_pool(ctx)
                    np.testing.assert_array_equal(positions, oracle['positions'])
                    self.assertEqual(selector.name, arm)
                    self.assertEqual(selector.info()['repr'], 'history')
                    self.assertEqual(ctx.repr_name, 'revin')
            self.assertTrue(all(c.args[0] in ('train', 'val') and c.kwargs['on'] == 'xy'
                                for c in bundle.windows.call_args_list))
        np.testing.assert_array_equal(windows, original)


if __name__ == '__main__':
    unittest.main()
