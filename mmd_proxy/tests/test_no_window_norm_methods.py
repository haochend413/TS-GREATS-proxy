"""Method-local representations coexist without changing experiment identity."""
import copy
import tempfile
import unittest
from unittest import mock

import numpy as np

from mmdproxy.config import Config, load_doc
from mmdproxy.distance import represent, select as mmd_select
from mmdproxy.distance.wasserstein import select as wasserstein_select
from mmdproxy.experiment import io, subset
from mmdproxy.selection.base import Context
from mmdproxy.selection.selectors import build_selector


class NoWindowNormMethodTests(unittest.TestCase):
    def test_method_local_representation_matches_raw_oracle_without_mutating_context(self):
        rng = np.random.default_rng(42)
        windows = rng.normal(size=(12, 6, 1)) + np.linspace(-10, 12, 12)[:, None, None]
        target = windows[8:10] + .05
        original = windows.copy()
        cfg = Config(load_doc('configs/smoke.json'))
        bundle = mock.Mock(train=list(range(12)), pred_len=3)
        bundle.windows.side_effect = lambda role, **_: windows if role == 'train' else target
        ctx = Context(bundle=bundle, cfg=cfg, device='cpu', gamma=.02, repr_name='revin', pred_len=3)
        normalized_pool = ctx.pool_repr()[0].copy()
        normalized_target = ctx.target('val').copy()
        for arm, expected in (
            ('mmd_val_no_window_norm', mmd_select(windows.reshape(12, 6), target.reshape(2, 6), .5, .02)),
            ('wasserstein_val_no_window_norm', wasserstein_select(windows.reshape(12, 6), target.reshape(2, 6), .5)),
        ):
            with self.subTest(arm=arm):
                selector = build_selector(arm, .5)
                positions, _ = selector.select_pool(ctx)
                np.testing.assert_array_equal(positions, expected['positions'])
                self.assertEqual(selector.name, arm)
                self.assertEqual(selector.info()['repr'], 'raw')
                self.assertFalse(selector.info()['reads_test'])
        np.testing.assert_array_equal(windows, original)
        np.testing.assert_array_equal(ctx.pool_repr()[0], normalized_pool)
        np.testing.assert_array_equal(ctx.target('val'), normalized_target)
        self.assertEqual(ctx.repr_name, 'revin')
        self.assertEqual(ctx.gamma, .02)
        self.assertTrue(all(call.args[0] in ('train', 'val') for call in bundle.windows.call_args_list))

    def test_new_methods_preserve_fingerprint_and_inherit_base_options(self):
        doc = load_doc('configs/smoke.json')
        doc['selection']['options']['wasserstein_val'] = {'target_seed': 7}
        before = Config(doc)
        doc['selection']['arms'] += ['mmd_val_no_window_norm', 'wasserstein_val_no_window_norm']
        after = Config(doc)
        self.assertEqual(before.fingerprint(), after.fingerprint())
        self.assertEqual(after.distance, before.distance)
        self.assertEqual(after.data, before.data)
        self.assertEqual(after.model, before.model)
        self.assertEqual(after.arm_options('wasserstein_val_no_window_norm'), {'target_seed': 7})
        after.selection['options']['wasserstein_val_no_window_norm'] = {'max_cost_mb': 64}
        self.assertEqual(after.arm_options('wasserstein_val_no_window_norm'),
                         {'target_seed': 7, 'max_cost_mb': 64})

    def test_subset_stage_adds_both_variants_and_preserves_existing_cache(self):
        doc = load_doc('configs/smoke.json')
        doc['selection']['arms'] = ['mmd_val', 'wasserstein_val']
        doc['distance'].update(gamma=.02, pool=8, n_samples=4, repeats=1)
        rng = np.random.default_rng(11)
        windows = rng.normal(size=(12, 6, 1)) + np.arange(12)[:, None, None]
        target = windows[7:11]
        bundle = mock.Mock(train=list(range(12)), pred_len=3)
        bundle.windows.side_effect = lambda role, **_: windows if role == 'train' else target
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(doc)
            cfg.shared_dir = tmp
            initial = subset.run(cfg, bundle)
            snapshot = copy.deepcopy(initial['subsets'])
            doc['selection']['arms'] += ['mmd_val_no_window_norm', 'wasserstein_val_no_window_norm']
            cfg = Config(doc)
            cfg.shared_dir = tmp
            extended = subset.run(cfg, bundle)
            self.assertEqual(extended['fingerprint'], initial['fingerprint'])
            for arm, row in snapshot.items():
                self.assertEqual(extended['subsets'][arm], row)
            for arm in doc['selection']['arms'][-2:]:
                self.assertEqual(extended['subsets'][arm]['repr'], 'raw')
                self.assertEqual(len(extended['subsets'][arm]['positions']), 6)
            with mock.patch.object(bundle, 'windows', side_effect=AssertionError('cache missed')):
                cached = subset.run(cfg, bundle)
            self.assertEqual(cached, io.read(tmp, 'subsets.json'))
            np.testing.assert_array_equal(windows.reshape(12, 6), represent(windows, 'raw'))


if __name__ == '__main__':
    unittest.main()
