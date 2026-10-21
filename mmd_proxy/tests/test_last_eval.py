import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from mmdproxy.experiment import last_eval


class LastEvaluationTests(unittest.TestCase):
    def _cfg(self):
        return SimpleNamespace(
            report={'metric': 'mse', 'summary': 'selected'},
            training={'epochs': 2, 'batch_size': 4, 'gpu': 0},
            model={'name': 'dlinear'},
        )

    def _bundle(self):
        return SimpleNamespace(enc_in=1, seq_len=2, pred_len=1, test=object())

    def _source(self, out, final_has_test):
        ckpt = os.path.join(out, 'runs', 'random_seed0')
        os.makedirs(ckpt)
        model = torch.nn.Linear(1, 1)
        torch.save(model.state_dict(), os.path.join(ckpt, 'e2.pth'))
        rows = [{'epoch': 1, 'val_mse': 0.1, 'test_mse': 0.2,
                 'test_mae': 0.3},
                {'epoch': 2, 'val_mse': 0.2}]
        selected_epoch = 1
        if final_has_test:
            rows[0].pop('test_mse')
            rows[0].pop('test_mae')
            rows[1].update(test_mse=0.4, test_mae=0.5)
            selected_epoch = 2
        doc = {
            'fingerprint': {'experiment': 1},
            'runs': [{
                'arm': 'random', 'seed': 0, 'ckpt_dir': ckpt,
                'test_evaluations': 1, 'epochs': rows,
                'summary': {'epochs': 2, 'selected_epoch': selected_epoch,
                            'selected_test_mse': rows[selected_epoch - 1]['test_mse']},
            }],
        }
        path = os.path.join(out, 'results.json')
        with open(path, 'w') as f:
            json.dump(doc, f, indent=2)
        return path

    def test_reuses_final_metric_without_evaluation(self):
        with tempfile.TemporaryDirectory() as out:
            source = self._source(out, final_has_test=True)
            before = Path(source).read_bytes()
            with mock.patch.object(last_eval, 'evaluate') as evaluate:
                result = last_eval.run(self._cfg(), self._bundle(), out,
                                       device='cpu')
            self.assertFalse(evaluate.called)
            self.assertEqual(before, Path(source).read_bytes())
            run = result['runs'][0]
            self.assertEqual(run['summary']['last_test_mse'], 0.4)
            self.assertTrue(run['posthoc_last']['reused_existing_test_metric'])

    def test_evaluates_saved_final_checkpoint_without_mutating_source(self):
        with tempfile.TemporaryDirectory() as out:
            source = self._source(out, final_has_test=False)
            before = Path(source).read_bytes()
            model = torch.nn.Linear(1, 1)
            with mock.patch.object(last_eval, 'build_model', return_value=model), \
                 mock.patch.object(last_eval, 'evaluate',
                                   return_value={'mse': 0.25, 'mae': 0.35}) as evaluate:
                result = last_eval.run(self._cfg(), self._bundle(), out,
                                       device='cpu')
            evaluate.assert_called_once()
            self.assertEqual(before, Path(source).read_bytes())
            run = result['runs'][0]
            self.assertEqual(run['summary']['last_test_mse'], 0.25)
            self.assertEqual(run['posthoc_last']['additional_test_evaluations'], 1)


if __name__ == '__main__':
    unittest.main()
