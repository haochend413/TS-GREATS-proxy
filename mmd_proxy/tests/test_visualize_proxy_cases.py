import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('visualize_proxy_cases', ROOT/'tools'/'visualize_proxy_cases.py')
visual = importlib.util.module_from_spec(spec)
spec.loader.exec_module(visual)


class VisualCaseTests(unittest.TestCase):
    def test_ranking_uses_error_and_excludes_neutral_without_duplicates(self):
        rows = [{'train': str(i), 'val': 'v', 'group': group,
                 'wasserstein_error_pp': e} for i, (e, group) in enumerate([
                     (0, 'near_zero'), (.2, 'both_poor'), (10, 'both_poor'), (2, 'both_good')])]
        chosen = visual.choose_cases(rows, 'wasserstein', 1, 1)
        self.assertEqual([(k, r['train']) for k, _, r in chosen],
                         [('closest', '1'), ('largest_disagreement', '2')])
        self.assertEqual(len(visual.choose_cases(rows, 'wasserstein', 10, 10)), 3)
        self.assertEqual(visual.choose_cases(rows, 'wasserstein', 1, 0, True)[0][2]['train'], '0')

    def test_end_to_end_gallery_both_models_and_proxies(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            results, data = base/'results', base/'data'
            data.mkdir()
            for name in ['train0', 'train1', 'train2', 'validation', 'test']:
                with (data/f'{name}.csv').open('w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['x'])
                    writer.writerows([[np.sin(i/15)+i/1000] for i in range(1000)])
            for model in ['cats', 'dlinear']:
                for cell, gains in enumerate([(10, 10, 8), (20, -5, 20), (0, 0, 0)]):
                    path = results/f'cell{cell}'/model/'results.json'
                    path.parent.mkdir(parents=True)
                    cfg = {'study': {'train': [f'train{cell}', 'x', '0:8'],
                                     'val': ['validation', 'x', '8:9'], 'test': ['test', 'x', '9:10']},
                           'data': {'n_blocks': 10, 'seq_len': 16, 'label_len': 8, 'pred_len': 8,
                                    'budget': 80, 'budget_mode': 'even'}}
                    runs = [{'arm': arm, 'seed': s, 'summary': {'selected_test_mse':
                             (2+s)*(1-gain/100)}} for arm, gain in zip(visual.comparison.ARMS, [0, *gains])
                            for s in range(3)]
                    path.write_text(json.dumps({'config': cfg, 'runs': runs}))
            before = {p: p.read_bytes() for p in results.glob('*/*/results.json')}
            proc = subprocess.run([sys.executable, str(ROOT/'tools'/'visualize_proxy_cases.py'),
                                   '--results-root', str(results), '--data-path', str(data),
                                   '--seeds', '0', '--n-good', '1', '--n-bad', '1', '--dpi', '40'],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = results/'_sweep'/'visual_cases'
            self.assertEqual(len(list(out.glob('*/*/*.png'))), 8)
            metadata = json.loads((out/'manifest.json').read_text())
            self.assertEqual(len(metadata['cases']), 8)
            for case in metadata['cases']:
                counts = {signal['role']: signal['n_windows'] for signal in case['signals']}
                self.assertEqual(counts, {'train': 80, 'validation': 77, 'test': 77})
                self.assertEqual(case['dataset_meta']['train']['budget'], 80)
                for signal in case['signals']:
                    self.assertGreater(signal['n_covered_time_points'], 0)
                    self.assertTrue(signal['covered_spans'])
                    self.assertTrue(all(part['source'] for part in signal['covered_spans']))
                self.assertEqual(case['signals'][1]['n_covered_time_points'], 100)
                self.assertEqual(case['signals'][2]['n_covered_time_points'], 100)
            # Verify numeric windows come straight from the training dataset in
            # the scaler's units, rather than the raw timeline.
            from types import SimpleNamespace
            row = {'source': str(results/'cell0'/'cats'/'results.json')}
            bundle = visual.build_case_bundle(row, SimpleNamespace(data_path=data))
            indices, windows = visual.preview_windows(bundle.train, 4, 16, 8)
            ser = bundle._series[('train0', 'x')]
            np.testing.assert_array_equal(windows[1], ser['values'][200:224, 0])
            self.assertFalse(np.allclose(windows[1], ser['raw'][200:224, 0]))
            # Exercise random budget sampling, held-out blocks, and context=True.
            source = Path(row['source'])
            doc = json.loads(source.read_text())
            doc['config']['study']['val'] = ['train0', 'x', '6:7']
            doc['config']['study']['test'] = ['train0', 'x', '9:10']
            doc['config']['data'].update(budget=17, budget_mode='random', budget_seed=9,
                                         context=True, held_out={'train0': [3]})
            special = results/'special'/'results.json'
            special.parent.mkdir()
            special.write_text(json.dumps(doc))
            b = visual.build_case_bundle({'source': str(special)}, SimpleNamespace(data_path=data))
            self.assertEqual(len(b.train), 17)
            self.assertEqual(b.train_sources[0]['dropped_blocks'], [3, 6])
            self.assertEqual(len(b.val), 93)
            indices, windows = visual.preview_windows(b.train, 17, 16, 8)
            for i, idx in enumerate(indices):
                loc = visual.window_location(b.train, int(idx), b)
                values = b._series[('train0', 'x')]['values']
                np.testing.assert_array_equal(windows[i], values[loc['start']:loc['end_exclusive'], 0])
            # Exactly the points covered by the capped windows are plotted;
            # excluded gaps are not connected or included.
            segments = visual.covered_signal(b.train, b)
            expected = np.zeros(1000, dtype=bool)
            for idx in range(len(b.train)):
                loc = visual.window_location(b.train, idx, b)
                expected[loc['start']:loc['end_exclusive']] = True
            observed = np.zeros(1000, dtype=bool)
            for segment in segments:
                a, z = segment['start'], segment['end_exclusive']
                observed[a:z] = True
                np.testing.assert_array_equal(segment['values'], b._series[('train0', 'x')]['values'][a:z, 0])
            np.testing.assert_array_equal(observed, expected)
            self.assertIn('cats/wasserstein/closest_01.png', (out/'index.html').read_text())
            for path, content in before.items():
                self.assertEqual(path.read_bytes(), content)


if __name__ == '__main__':
    unittest.main()
