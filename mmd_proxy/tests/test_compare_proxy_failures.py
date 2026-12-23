"""Numerical and end-to-end checks; no training/data dependencies required."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'tools' / 'compare_proxy_failures.py'
spec = importlib.util.spec_from_file_location('compare_proxy_failures', SCRIPT)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class ProxyComparisonTests(unittest.TestCase):
    def test_overlap_sets_and_empty_union(self):
        stats = analysis.set_overlap({1, 2}, {2, 3}, {1, 2, 3, 4})
        self.assertEqual(stats['both'], 1)
        self.assertEqual(stats['left_only'], 1)
        self.assertEqual(stats['right_only'], 1)
        self.assertEqual(stats['neither'], 1)
        self.assertAlmostEqual(stats['jaccard'], 1/3)
        self.assertIsNone(analysis.set_overlap(set(), set(), {1})['jaccard'])

    def fixture(self, root, cell, gains, model='cats', omit=None):
        path = root / f'cell{cell}' / model / 'results.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = {'study': {'train': [f'train{cell}', 'x', '0:8'],
                         'val': ['validation', 'x', '8:9'],
                         'test': ['test', 'x', '9:10']}}
        runs = []
        for a, gain in zip(analysis.ARMS, [0, *gains]):
            for seed in range(3):
                if omit == (a, seed):
                    continue
                baseline = 2. + seed
                runs.append({'arm': a, 'seed': seed, 'summary': {
                    'selected_test_mse': baseline * (1 - gain / 100)}})
        path.write_text(json.dumps({'config': cfg, 'runs': runs}))
        return path

    def args(self, root):
        return SimpleNamespace(results_root=root, models=['cats'], summary='selected',
                               metric='mse', seeds=None, min_seeds=1,
                               zero_pct=.5, tolerance_pp=1., tie_pp=.1)

    def test_groups_and_paired_intersection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cases = [(10, 10, 10), (10, 10, -10), (10, -10, 10),
                     (10, -10, -10), (.1, .1, .1)]
            for i, gains in enumerate(cases):
                self.fixture(root, i, gains, omit=('mmd_val', 2))
            rows, paired, missing = analysis.read_results(self.args(root))
            self.assertFalse(missing)
            self.assertEqual([r['group'] for r in rows], analysis.GROUPS)
            self.assertTrue(all(r['seeds'] == '0 1' for r in rows))
            self.assertAlmostEqual(rows[1]['mmd_error_pp'], 20.)
            self.assertAlmostEqual(rows[1]['wasserstein_error_pp'], 0.)
            self.assertEqual(rows[1]['winner'], 'wasserstein')
            self.assertAlmostEqual(rows[1]['greats_gain_pct'], 10.)
            self.assertAlmostEqual(rows[1]['greats_gain_sd_pct'], 0.)
            self.assertIsNone(analysis.correlation([1, 1, 1], [2, 3, 4]))
            # Raising the required seed count excludes rather than invents data.
            args = self.args(root)
            args.min_seeds = 3
            excluded, _, missing = analysis.read_results(args)
            self.assertFalse(excluded)
            self.assertEqual(len(missing), 5)

    def test_direction_mismatch_is_not_good_even_with_small_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.fixture(root, 0, (.6, -.6, .6))
            args = self.args(root)
            args.tolerance_pp = 2.
            rows, _, _ = analysis.read_results(args)
            self.assertLess(rows[0]['wasserstein_error_pp'], 2.)
            self.assertFalse(rows[0]['wasserstein_good'])
            self.assertEqual(rows[0]['group'], 'mmd_only')

    def test_end_to_end_and_no_source_mutation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for model in ('cats', 'dlinear'):
                for i, gains in enumerate([(10, 10, 8), (20, -5, 20), (0, 0, 0)]):
                    self.fixture(root, i, gains, model)
            before = {p: p.read_bytes() for p in root.glob('*/*/results.json')}
            proc = subprocess.run([sys.executable, str(SCRIPT), '--results-root', str(root),
                                   '--dpi', '50'], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out = root / '_sweep' / 'proxy_comparison'
            for name in ('cells.csv', 'summary.csv', 'paired_seeds.csv', 'representative_cases.csv',
                         'cross_model.csv', 'analysis.json', 'cats_heatmaps.png',
                         'cats_agreement.png', 'dlinear_heatmaps.png', 'dlinear_agreement.png',
                         'report.md', 'overlap.csv', 'cats_overlap.png', 'cats_wasserstein_only.csv'):
                self.assertGreater((out / name).stat().st_size, 0)
            for path, data in before.items():
                self.assertEqual(path.read_bytes(), data)
            self.assertEqual(json.loads((out / 'analysis.json').read_text())['n_cells'], 6)
            report = (out / 'report.md').read_text()
            self.assertIn('Only MMD succeeds (1)', report)
            self.assertIn('train1:x:0:8', report)
            self.assertIn('All gains near zero (set aside) (1)', report)
            # Near-zero case excluded; the two active cases favor different proxies.
            import csv
            with (out / 'overlap.csv').open() as f:
                overlap = list(csv.DictReader(f))
            cats_success = next(r for r in overlap if r['model'] == 'cats' and r['kind'] == 'success')
            self.assertEqual(cats_success['n_compared'], '2')
            self.assertEqual(cats_success['both'], '0')
            self.assertEqual(cats_success['left_only'], '1')
            self.assertEqual(cats_success['right_only'], '1')

    def test_single_seed_last_checkpoint_and_duplicate_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            path = self.fixture(root, 0, (10, 10, 10))
            doc = json.loads(path.read_text())
            doc.pop('config')  # final-eval artifact can rely on original metadata
            for run in doc['runs']:
                run['summary']['last_test_mse'] = run['summary']['selected_test_mse']
            dest = path.with_name('results_last.json')
            dest.write_text(json.dumps(doc))
            args = self.args(root)
            args.summary, args.seeds = 'last', [1]
            rows, paired, _ = analysis.read_results(args)
            self.assertEqual(rows[0]['n_seeds'], 1)
            self.assertIsNone(rows[0]['greats_gain_sd_pct'])
            summary = analysis.summarize(rows, paired, 'cats')
            self.assertIsNone(summary['wasserstein_split_spearman_0'])
            doc['runs'].append(doc['runs'][0])
            dest.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                analysis.read_results(args)


if __name__ == '__main__':
    unittest.main()
