"""Split quotas apply consistently to model evaluation and distance targets."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
from mmdproxy.config import Config
from mmdproxy.data import build_bundle
from mmdproxy.distance import represent
from mmdproxy.training.evaluate import evaluate
from select_even_grid import held_out_blocks, iter_representations


class EvaluationQuotaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        for i, name in enumerate(('A', 'B', 'C')):
            x = np.arange(3000)
            pd.DataFrame({'x': np.sin(x/(11+i))+x*.001}).to_csv(self.path/f'{name}.csv', index=False)
        self.doc = {'study': {'train': ['A','x','0:8'], 'val': ['B','x','8:9'],
                              'test': ['A','x','9:10']},
                    'data': {'path': str(self.path), 'budget': 32, 'val_budget': 7,
                             'test_budget': 5, 'held_out': {'A': [8,9], 'B': [8], 'C': [8]}},
                    'distance': {'repr': 'revin', 'on': 'xy', 'gamma': .1}}

    def test_exact_quotas_windows_evaluation_and_lazy_test(self):
        bundle = build_bundle(Config(self.doc))
        self.assertIsNone(bundle._test)
        self.assertEqual(len(bundle.train), 32)
        self.assertEqual(len(bundle.val), 7)
        self.assertEqual(bundle.meta()['test']['budget'], 5)
        self.assertIsNone(bundle._test)
        self.assertEqual(len(bundle.test), 5)
        self.assertEqual(bundle.val.indices, (np.arange(7)*109//7).tolist())
        self.assertEqual(bundle.test.indices, (np.arange(5)*109//5).tolist())
        self.assertEqual(len(bundle.windows('val', pool=2000)), 7)
        self.assertEqual(len(bundle.windows('test', pool=2000)), 5)
        y = bundle.windows('test', on='y')
        class Zero(torch.nn.Module):
            def forward(self, x):
                return torch.zeros_like(x)
        result = evaluate(Zero(), bundle.test, 'cpu', 96)
        self.assertAlmostEqual(result['mse'], float(np.mean(y*y)), places=6)
        for i in range(7):
            x, y, *_ = bundle.val[i]
            expected = np.concatenate([x.numpy(), y.numpy()[-96:]], axis=0)
            np.testing.assert_array_equal(bundle.windows('val', positions=[i])[0], expected)
        self.assertEqual(bundle.meta()['val']['n_available'], 109)

    def test_same_test_across_cells_models_seeds_and_cache_invalidation(self):
        first = build_bundle(Config(self.doc))
        other = copy.deepcopy(self.doc)
        other['study']['val'] = ['C','x','8:9']
        other['model'] = {'name': 'dlinear'}
        other['training'] = {'seeds': [99]}
        second = build_bundle(Config(other))
        np.testing.assert_array_equal(first.windows('test'), second.windows('test'))
        base = Config(self.doc).data_fingerprint()
        changed = copy.deepcopy(self.doc)
        changed['data']['val_budget'] = 8
        self.assertNotEqual(base, Config(changed).data_fingerprint())
        changed = copy.deepcopy(self.doc)
        changed['data']['test_budget'] = 6
        self.assertNotEqual(base, Config(changed).data_fingerprint())

    def test_defaults_unchanged_and_short_quota_rejected(self):
        legacy = copy.deepcopy(self.doc)
        legacy['data'].pop('val_budget')
        legacy['data'].pop('test_budget')
        bundle = build_bundle(Config(legacy))
        self.assertEqual(len(bundle.val), 109)
        self.assertEqual(len(bundle.test), 109)
        self.assertNotIn('val_budget', Config(legacy).data_fingerprint()['data'])
        invalid = copy.deepcopy(self.doc)
        invalid['data']['val_budget'] = 110
        with self.assertRaisesRegex(SystemExit, 'below data.val_budget'):
            build_bundle(Config(invalid))
        invalid['data']['val_budget'] = 7
        invalid['data']['test_budget'] = 110
        bundle = build_bundle(Config(invalid))
        with self.assertRaisesRegex(SystemExit, 'below data.test_budget'):
            _ = bundle.test
        for value in (0, -1, .5, True):
            invalid['data']['val_budget'] = value
            with self.assertRaises(SystemExit):
                Config(invalid)

    def test_gap_representations_are_the_same_budgeted_windows(self):
        bundle = build_bundle(Config(self.doc))
        held = held_out_blocks(self.doc, [Config(self.doc).val_sel])
        for role, sel in [('train', bundle.train_sels[0]), ('val', bundle.val_sel), ('test', bundle.test_sel)]:
            _, actual = next(iter_representations([sel], role, self.doc, held, None))
            expected = represent(bundle.windows(role), 'revin')
            np.testing.assert_allclose(actual, expected, atol=1e-7)
        # Random quotas use the same data seed as Bundle as well.
        doc = copy.deepcopy(self.doc)
        doc['data'].update(budget_mode='random', budget_seed=19)
        bundle = build_bundle(Config(doc))
        _, actual = next(iter_representations([bundle.val_sel], 'val', doc, held, None))
        np.testing.assert_allclose(actual, represent(bundle.windows('val'), 'revin'), atol=1e-7)


if __name__ == '__main__':
    unittest.main()
