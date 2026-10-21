import itertools
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from mmdproxy.config import load_config
from mmdproxy.distance.wasserstein import select
from mmdproxy.experiment import subset
from mmdproxy.selection.base import Context
from mmdproxy.selection.selectors import build_selector


class WassersteinTests(unittest.TestCase):
    def test_assignment_matches_exhaustive_subset_optimum(self):
        source = np.array([[0., 0.], [1., 2.], [4., 3.], [5., 8.]])
        target = np.array([[0., 1.], [4., 4.]])
        out = select(source, target)
        costs = []
        for indices in itertools.combinations(range(4), 2):
            C = cdist(target, source[list(indices)], 'sqeuclidean')
            i, j = linear_sum_assignment(C)
            costs.append(C[i, j].mean())
        self.assertAlmostEqual(out['objective_final'], min(costs))
        np.testing.assert_array_equal(out['positions'], [0, 2])

    def test_balanced_target_reproducibility_and_identity(self):
        X = np.arange(7.).reshape(-1, 1)
        a, b = select(X, X[:2], 1), select(X, X[:2], 1)
        np.testing.assert_array_equal(a['positions'], b['positions'])
        np.testing.assert_array_equal(a['target_positions'], b['target_positions'])
        counts = np.bincount(a['target_positions'])
        self.assertEqual(counts.max() - counts.min(), 1)
        self.assertEqual(select(X, X, 1)['objective_final'], 0)
        self.assertEqual(select(X, X, 0.01)['n_selected'], 1)

    def test_invalid_inputs_and_memory_guard(self):
        for X, T, ratio in [([], [[1]], .5), ([[np.nan]], [[1]], .5),
                            ([[1]], [[1, 2]], .5), ([[1]], [[1]], 0)]:
            with self.assertRaises(ValueError):
                select(X, T, ratio)
        with mock.patch('mmdproxy.distance.wasserstein.cdist') as distance:
            with self.assertRaisesRegex(ValueError, 'cost matrix needs'):
                select(np.ones((10, 2)), np.ones((2, 2)), max_cost_mb=0.00001)
            distance.assert_not_called()

    def test_cache_extension_and_changed_target_seed(self):
        cfg = load_config('configs/smoke.json', ['distance.repr=raw'])
        requested = []

        class Bundle:
            pred_len, seq_len = 1, 2
            train = list(range(10))

            def windows(self, which, **kwargs):
                requested.append(which)
                if which == 'test':
                    raise AssertionError('test opened')
                return np.arange(30.).reshape(10, 3, 1)

        with tempfile.TemporaryDirectory() as tmp:
            doc = {'fingerprint': cfg.data_fingerprint(),
                   'subsets': {'mmd_val': {'positions': [1, 2]}}}
            first = subset.ensure_wasserstein(cfg, Bundle(), tmp, doc)
            self.assertIn('mmd_val', doc['subsets'])
            requested.clear()
            second = subset.ensure_wasserstein(cfg, Bundle(), tmp)
            self.assertEqual(first['positions'], second['positions'])
            self.assertEqual(requested, [])
            cfg.selection['options']['wasserstein_val'] = {'target_seed': 3}
            third = subset.ensure_wasserstein(cfg, Bundle(), tmp)
            self.assertEqual(third['transport_signature']['target_seed'], 3)
            self.assertEqual(requested, ['train', 'val'])

    def test_selectors_budget_mapping_and_no_kernel(self):
        cfg = load_config('configs/smoke.json', ['distance.repr=raw'])
        bundle = mock.Mock(seq_len=2, pred_len=1, train=list(range(6)))
        ctx = Context(bundle=bundle, cfg=cfg, device='cpu', repr_name='raw', pred_len=1)
        ctx.pool_repr = lambda: (np.arange(15.).reshape(5, 3), np.array([0, 2, 3, 4, 5]))
        ctx.target = mock.Mock(return_value=np.zeros((3, 3)))
        ctx.kernel = mock.Mock(side_effect=AssertionError('kernel requested'))
        for arm in ('wasserstein_val', 'wasserstein_batch'):
            selector = build_selector(arm, .5)
            if selector.kind == 'pool':
                pos, scores = selector.select_pool(ctx)
                self.assertNotIn(1, pos)
            else:
                selector.start_run(ctx)
                pos, scores = selector.select_batch(None,
                    (torch.ones(4, 2, 1), torch.ones(4, 1, 1)), 0, ctx)
            self.assertEqual(len(pos), 2)
            self.assertIsNone(scores)
            self.assertFalse(selector.info()['reads_test'])
            with self.assertRaises(ValueError):
                build_selector(arm, .5, options={'against': 'test'})
        self.assertTrue(all(call.args == ('val',) for call in ctx.target.call_args_list))
