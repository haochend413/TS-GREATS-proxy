"""The step-size fix, the rerun config, and the old-versus-new comparison."""
import contextlib
import importlib.util
import io
import json
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch

from mmdproxy.experiment import sweep
from mmdproxy.models import build_model
from mmdproxy.selection import ghost
from mmdproxy.selection.base import Context
from mmdproxy.selection.ghostsuite import greedy_selection
from mmdproxy.selection.selectors import build_selector

ROOT = Path(__file__).resolve().parents[1]


def tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'tools'/f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class CurrentStepSizeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = build_model({'name': 'dlinear'}, 1, 48, 48)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=7.0)
        self.data = torch.utils.data.TensorDataset(torch.randn(8, 48, 1), torch.randn(8, 48, 1))
        self.ctx = Context(bundle=types.SimpleNamespace(val=self.data), cfg=None,
                           device='cpu', pred_len=48, lr=1e-4)

    def test_context_follows_the_optimizer(self):
        self.assertEqual(self.ctx.current_lr(), 1e-4)
        self.ctx.optimizer = self.opt
        self.assertEqual(self.ctx.current_lr(), 7.0)
        self.opt.param_groups[0]['lr'] = 0.5
        self.assertEqual(self.ctx.current_lr(), 0.5)

    def test_greedy_picks_match_ghostsuite_at_the_current_rate(self):
        self.ctx.optimizer = self.opt
        batch = torch.randn(12, 48, 1), torch.randn(12, 48, 1)
        guide = self.data[:]
        row, caches, shape = ghost.score_batch(self.model, batch, guide, 48, 'cpu')
        gram = ghost.self_scores(caches, *shape).double().numpy()
        row, picks = row.double().numpy(), {}
        for lr in (1e-4, 7.0):
            self.opt.param_groups[0]['lr'] = lr
            sel = build_selector('greats', 0.5, 0, {'start_step': 0, 'diversity_weight': 1.0,
                                                    'guide_mode': 'fixed'})
            sel.start_run(self.ctx)
            picks[lr] = sel.select_batch(self.model, batch, 0, self.ctx)[0].tolist()
            self.assertEqual(picks[lr], greedy_selection(lr * row, lr ** 2 * gram, 6))
        self.assertNotEqual(set(picks[1e-4]), set(picks[7.0]))   # the rate matters


class RerunConfigTests(unittest.TestCase):
    def test_arms_share_their_schedule(self):
        doc = json.loads((ROOT/'configs'/'grid_8x8_greats_opus.json').read_text())
        old = json.loads((ROOT/'configs'/'grid_8x8_training.json').read_text())
        greats, opus = (build_selector(a, 0.5, 0, doc['selection']['options'][a])
                        for a in ('greats', 'opus'))
        for key in ('start_step', 'guiding_size', 'guide_mode', 'pause', 'ratio'):
            self.assertEqual(getattr(greats, key), getattr(opus, key))
        self.assertEqual((greats.start_step, greats.diversity_weight), (100, 1.0))
        self.assertNotEqual(doc['out_dir'], old['out_dir'])
        for key in ('epochs', 'batch_size', 'lr'):
            self.assertEqual(doc['training'][key], old['training'][key])

    def test_grid_is_the_8x8_without_the_clock(self):
        new, old = (json.loads((ROOT/'configs'/f'{n}.json').read_text())
                    for n in ('grid_8x8_greats_opus', 'grid_8x8_proxy'))
        for axis in ('train', 'val'):
            self.assertEqual(new['sweep'][axis], [s for s in old['sweep'][axis]
                                                  if s[1] != 'timestamp_(min)'])
            self.assertEqual(len(new['sweep'][axis]), 7)
        # Dropping the clock must not change any scaler.
        self.assertEqual(sweep.grid_held_out(dict(old, sweep=new['sweep'])),
                         sweep.grid_held_out(old))


class CompareTests(unittest.TestCase):
    def write(self, root, runs, lr=1e-4, data='a'):
        cell = root/'cell'/'cats'
        for arm, mse, kept in runs:
            d = cell/'runs'/f'{arm}_seed0'
            d.mkdir(parents=True)
            np.savez(d/'selection.npz', epochs=np.array([1]), n_pool=np.array(8),
                     kept1=np.array(kept))
        (cell/'results_last.json').write_text(json.dumps({
            'source_fingerprint': {'training': {'lr': lr}, 'data': {'prepared_id': data},
                                   'selection_options': str(root)},
            'runs': [{'arm': a, 'seed': 0, 'summary': {'last_test_mse': m}}
                     for a, m, _ in runs]}))

    def test_pairs_runs_and_refuses_other_differences(self):
        cmp = tool('compare_greats_opus')
        with tempfile.TemporaryDirectory() as tmp:
            old, new, bad = (Path(tmp)/n for n in ('old', 'new', 'bad'))
            self.write(old, [('random', 2.0, [0, 1, 2, 3]), ('greats', 1.0, [0, 1, 2, 3])])
            arms = [('greats', 1.5, [3, 2, 1, 0]), ('opus', 0.5, [0, 1, 6, 7])]
            self.write(new, arms)
            self.write(bad, arms, lr=1e-3)
            with contextlib.redirect_stdout(io.StringIO()):
                (row,) = cmp.main(['--old', str(old), '--new', str(new)])
            self.assertEqual((row['random'], row['greats_old'], row['greats_new'], row['opus']),
                             (2.0, 1.0, 1.5, 0.5))
            self.assertEqual((row['new_vs_old_kept'], row['opus_vs_old_kept']), (1.0, 0.5))
            for reuse in (False, True):          # the flag excuses the data ID only
                with self.assertRaisesRegex(SystemExit, r'training\.lr: old 0.0001, new 0.001'):
                    cmp.compare(old, bad, reuse)

    def test_opus_alone_is_enough(self):
        cmp = tool('compare_greats_opus')
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp)/'old', Path(tmp)/'new'
            self.write(old, [('random', 2.0, [0, 1]), ('greats', 1.0, [0, 1])])
            self.write(new, [('opus', 0.5, [0, 2])])
            with contextlib.redirect_stdout(io.StringIO()):
                (row,) = cmp.main(['--old', str(old), '--new', str(new)])
            self.assertEqual((row['opus'], row['opus_vs_old_kept']), (0.5, 0.5))
            self.assertTrue(np.isnan(row['greats_new']))

    def test_a_different_data_id_needs_the_flag(self):
        cmp = tool('compare_greats_opus')
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp)/'old', Path(tmp)/'new'
            kept = [0, 1, 2, 3]
            self.write(old, [('random', 2.0, kept), ('greats', 1.0, kept)])
            self.write(new, [('random', 2.0, kept), ('greats', 1.5, kept), ('opus', 0.5, kept)],
                       data='b')
            args = ['--old', str(old), '--new', str(new)]
            with self.assertRaisesRegex(SystemExit, '--reuse-shared-data'):
                cmp.main(args)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                (row,) = cmp.main(args + ['--reuse-shared-data'])
            self.assertEqual((row['random'], row['random_again']), (2.0, 2.0))
            self.assertIn('WARNING 1 of 1', out.getvalue())
            self.assertIn('Data check', out.getvalue())


if __name__ == '__main__':
    unittest.main()
