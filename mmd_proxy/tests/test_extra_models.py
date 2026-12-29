"""Additional backbones must train with each selector on frozen 96/96 windows."""
import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mmdproxy.config import Config
from mmdproxy.data import build_bundle
from mmdproxy.data.generation import prepare_grid
from mmdproxy.experiment import train, last_eval
from mmdproxy.experiment import io
from mmdproxy.experiment.sweep import cells


class ExtraModelTests(unittest.TestCase):
    def test_selectors_training_and_last_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'csv'
            source.mkdir()
            x = np.arange(1600)
            for i, name in enumerate(('A', 'B')):
                pd.DataFrame({'date': pd.date_range('2020-01-01', periods=1600, freq='h'),
                              'x': np.sin(x/(11+i))+.001*x}).to_csv(source/f'{name}.csv', index=False)
            arms = ['random', 'greats', 'opus', 'mmd_val', 'wasserstein_val']
            doc = {'sweep': {'train': [['A', 'x', '0:2']], 'val': [['B', 'x', '2:3']]},
                   'study': {'test': ['A', 'x', '3:4']},
                   'data': {'path': str(source), 'n_blocks': 4, 'seq_len': 96,
                            'label_len': 48, 'pred_len': 96, 'budget': 16,
                            'val_budget': 8, 'test_budget': 8},
                   'model': {'name': 'dlinear'},
                   'training': {'epochs': 1, 'batch_size': 8, 'seeds': [0],
                                'keep_checkpoints': 'last'},
                   'selection': {'arms': arms, 'ratio': .5, 'record': False,
                                 'options': {'greats': {'start_step': 0, 'guiding_size': 4},
                                             'opus': {'start_step': 0, 'guiding_size': 4}}},
                   'distance': {'gamma': .01, 'pool': 16, 'n_samples': 8, 'repeats': 1}}
            artifact = root/'prepared'
            manifest = prepare_grid(doc, artifact)
            frozen = json.loads((artifact/'experiment.json').read_text())
            frozen['data']['prepared_root'] = str(artifact)
            frozen['out_dir'] = str(root/'results')
            shutil.rmtree(source)
            for name in ['timexer', 'mlf', 'pdf']:
                with self.subTest(model=name):
                    experiment = copy.deepcopy(frozen)
                    experiment['model'] = {'name': name}
                    cfg = Config(cells(experiment)[0][2])
                    bundle = build_bundle(cfg)
                    result = train.run(cfg, bundle, cfg.out_dir, device=torch.device('cpu'))
                    self.assertEqual({r['arm'] for r in result['runs']}, set(arms))
                    self.assertEqual(result['meta']['prepared_dataset_id'], manifest['dataset_id'])
                    for run in result['runs']:
                        self.assertTrue(np.isfinite(run['summary']['selected_test_mse']))
                        if run['arm'] in ('greats', 'opus'):
                            self.assertGreater(run['selector']['active_steps'], 0)
                            self.assertEqual(run['selector']['fallback_steps'], 0)
                    # Force a real checkpoint reload rather than reusing the
                    # epoch-one test metric from this short training run.
                    for run in result['runs']:
                        for metric in ('mse', 'mae'):
                            run['epochs'][-1].pop('test_'+metric, None)
                    io.write(cfg.out_dir, 'results.json', result)
                    final = last_eval.run(cfg, bundle, cfg.out_dir, device='cpu')
                    self.assertTrue(all(np.isfinite(r['summary']['last_test_mse']) for r in final['runs']))
                    self.assertEqual(final['posthoc_summary']['new_checkpoint_evaluations'], len(arms))


if __name__ == '__main__':
    unittest.main()
