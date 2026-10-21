import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from mmdproxy.selection.base import Context
from mmdproxy.selection.selectors import ARMS, MMDBatchSelector, MMDPoolSelector
from mmdproxy.experiment import gap, subset
from mmdproxy.experiment.matrix import summary_key
from mmdproxy.training.evaluate import summarize
from mmdproxy.training.loop import train_arm


class HoldoutPolicyTests(unittest.TestCase):
    def test_context_bandwidth_never_requests_test(self):
        cfg = SimpleNamespace(distance={'on': 'xy', 'pool': 10})
        ctx = Context(bundle=object(), cfg=cfg, device='cpu')
        ctx.pool_repr = lambda: (np.zeros((4, 2)), np.arange(4))
        requested = []
        ctx.target = lambda which: requested.append(which) or np.ones((4, 2))
        with mock.patch('mmdproxy.distance.shared_gamma', return_value=0.25) as fit:
            self.assertEqual(ctx.kernel(), 0.25)
        self.assertEqual(requested, ['val'])
        self.assertEqual(len(fit.call_args.args[0]), 2)

    def test_gap_does_not_open_test(self):
        calls = []

        class Bundle:
            def windows(self, which, **_kwargs):
                calls.append(which)
                if which == 'test':
                    raise AssertionError('test was opened')
                return np.ones((8, 3, 1))

            def meta(self):
                return {}

        cfg = SimpleNamespace(
            distance={'on': 'xy', 'pool': 8, 'repr': 'raw', 'gamma': None,
                      'seed': 0, 'n_samples': 4, 'repeats': 1, 'n_proj': 2,
                      'c2st': False, 'extra_metrics': False, 'metric': 'mmd2'},
            data_fingerprint=lambda: {},
        )
        fake_boot = {'mmd2': {'mean': 0.0, 'std': 0.0}}
        with mock.patch.object(gap, 'bootstrap', return_value=fake_boot), \
             mock.patch.object(gap, 'shared_gamma', return_value=0.5):
            doc = gap.measure(cfg, Bundle())
        self.assertEqual(calls, ['train', 'val'])
        self.assertEqual(set(doc['distances']), {'corpus_to_val'})

    def test_subset_uses_pinned_gamma_without_test(self):
        calls = []

        class Bundle:
            train = list(range(8))

            def windows(self, which, **_kwargs):
                calls.append(which)
                if which == 'test':
                    raise AssertionError('test was opened')
                return np.ones((8, 3, 1))

        cfg = SimpleNamespace(
            distance={'on': 'xy', 'pool': 8, 'repr': 'raw', 'gamma': 0.125,
                      'seed': 0, 'n_samples': 4, 'repeats': 1, 'n_proj': 2,
                      'c2st': False, 'extra_metrics': False, 'metric': 'mmd2'},
            selection={'ratio': 0.5},
            data_fingerprint=lambda: {},
        )
        herd = {'positions': np.array([0, 1, 2, 3]),
                'attraction': np.arange(8, dtype=float),
                'objective_start': 1.0, 'objective_final': 0.0}
        fake_boot = {'mmd2': {'mean': 1.0, 'std': 0.0}}
        with tempfile.TemporaryDirectory() as out, \
             mock.patch.object(subset, 'herd_select', return_value=herd) as select, \
             mock.patch.object(subset, 'bootstrap', return_value=fake_boot), \
             mock.patch.object(subset, 'shared_gamma', side_effect=AssertionError(
                 'pinned gamma was ignored')):
            doc = subset.measure(cfg, Bundle(), out)
        self.assertEqual(calls, ['train', 'val'])
        self.assertEqual(select.call_args.args[3], 0.125)
        self.assertEqual(set(doc['subsets']), {'mmd_val', 'attr_val'})

    def test_no_test_directed_selector_is_runnable(self):
        self.assertNotIn('mmd_test', ARMS)
        with self.assertRaises(ValueError):
            MMDPoolSelector(against='test')
        with self.assertRaises(ValueError):
            MMDBatchSelector(against='test')

    def test_current_grid_refits_gamma_without_test(self):
        here = os.path.dirname(os.path.dirname(__file__))
        with open(os.path.join(here, 'configs', 'grid_31x31.json')) as f:
            doc = json.load(f)
        self.assertNotIn('gamma', doc['distance'])
        self.assertNotIn('mmd_test', doc['selection']['arms'])
        self.assertIn('before any test-distance measurement', doc['_comment'])

    def test_training_evaluates_holdout_once_after_epoch_selection(self):
        class Dataset(torch.utils.data.Dataset):
            enc_in = 1

            def __init__(self, n=8):
                self.n = n
                self.reads = 0

            def __len__(self):
                return self.n

            def __getitem__(self, i):
                self.reads += 1
                x = torch.tensor([[float(i)], [float(i + 1)]])
                y = torch.tensor([[float(i + 1)], [float(i + 2)]])
                stamp = torch.zeros(2, 4)
                return x, y, stamp, stamp

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(1.0))

            def forward(self, x):
                return x[:, -1:, :] * self.scale

        class Selector:
            kind = 'none'

            @staticmethod
            def describe():
                return 'full'

            @staticmethod
            def info():
                return {'name': 'full', 'kind': 'none'}

        holdout = Dataset(5)
        bundle = SimpleNamespace(train=Dataset(8), val=Dataset(5), test=holdout,
                                 enc_in=1, seq_len=2, pred_len=1)
        cfg = SimpleNamespace(
            training={'epochs': 2, 'batch_size': 2, 'lr': 1e-3,
                      'num_workers': 0, 'keep_checkpoints': 'last'},
            selection={'ratio': 0.5}, report={'metric': 'mse'}, model={},
        )
        events = []
        with tempfile.TemporaryDirectory() as out, \
             mock.patch('mmdproxy.training.loop.build_model', return_value=Model()):
            run, _, _ = train_arm('full', Selector(), bundle, None, cfg, 0,
                                  out, torch.device('cpu'), record=False,
                                  progress=events.append)
        self.assertEqual(run['test_evaluations'], 1)
        self.assertEqual(holdout.reads, len(holdout))
        self.assertEqual(sum('test_mse' in row for row in run['epochs']), 1)
        self.assertIn('selected_test_mse', run['summary'])
        epoch_events = [e for e in events if e['event'] == 'epoch_completed']
        self.assertEqual(len(epoch_events), 2)
        self.assertTrue(all('test_mse' not in e for e in epoch_events))
        self.assertEqual(events[-1]['event'], 'holdout_completed')
        self.assertEqual(events[-1]['test_evaluations'], 1)

    def test_last_epoch_is_a_distinct_single_checkpoint_policy(self):
        rows = [
            {'epoch': 1, 'val_mse': 0.1},
            {'epoch': 2, 'val_mse': 0.5, 'test_mse': 0.25, 'test_mae': 0.4},
        ]
        got = summarize(rows, 'mse', 'last')
        self.assertEqual(got['evaluation_policy'], 'last')
        self.assertEqual(got['last_epoch'], 2)
        self.assertEqual(got['last_test_mse'], 0.25)
        self.assertNotIn('selected_test_mse', got)
        self.assertEqual(summary_key('last', 'mse'), 'last_test_mse')


if __name__ == '__main__':
    unittest.main()
