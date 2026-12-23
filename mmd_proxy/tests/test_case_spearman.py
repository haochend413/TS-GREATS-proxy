"""Per-case agreement must correlate within rows/columns, with paired holes."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from mmdproxy.experiment import matrix


class CaseSpearmanTests(unittest.TestCase):
    def test_rows_columns_ties_and_missing_cells(self):
        x = np.add.outer(np.arange(5)*10., np.arange(5))
        y = np.array([x[0], -x[1], np.ones(5), x[3], x[4]])
        y[3, :2] = np.nan
        delta = {'greats': {'mean': x}, 'mmd_val': {'mean': y}}
        got = matrix.delta_agreement(delta, ['greats', 'mmd_val'],
                                     ['t'+str(i) for i in range(5)],
                                     ['v'+str(i) for i in range(5)])
        self.assertAlmostEqual(got['per_train'][0]['spearman'], 1.)
        self.assertAlmostEqual(got['per_train'][1]['spearman'], -1.)
        self.assertIsNone(got['per_train'][2]['spearman'])
        self.assertIn('constant', got['per_train'][2]['reason'])
        self.assertEqual(got['per_train'][3]['n'], 3)
        self.assertIsNone(got['per_train'][3]['spearman'])
        self.assertIn('fewer than 4', got['per_train'][3]['reason'])
        from scipy.stats import spearmanr
        for j, row in enumerate(got['per_val']):
            ok = np.isfinite(y[:, j])
            self.assertEqual(row['n'], int(ok.sum()))
            self.assertAlmostEqual(row['spearman'], spearmanr(x[ok, j], y[ok, j]).statistic)
        self.assertEqual(matrix.delta_agreement(delta, ['greats', 'mmd_val'],
                         list('abcde'), list('fghij'))['overall']['n'], 23)

    def test_last_checkpoint_export_and_plots(self):
        x = np.add.outer(np.arange(4), np.arange(4)).astype(float)
        delta = {'greats': {'mean': x}, 'wasserstein_val': {'mean': -x}}
        agreement = matrix.delta_agreement(delta, ['greats', 'wasserstein_val'],
                                          list('ABCD'), list('WXYZ'))
        doc = {'delta_spearman': agreement, '_delta': delta, 'delta': {k: v['mean'].tolist() for k,v in delta.items()},
               'model': 'timexer', 'summary': 'last', 'baseline': 'random',
               'metric': 'mse', 'tag': 'timexer__last__seeds0'}
        with tempfile.TemporaryDirectory() as directory:
            output = matrix.write_case_spearman(doc, directory)
            with open(output) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 9)
            self.assertEqual({r['summary'] for r in rows}, {'last'})
            self.assertEqual({r['y_arm'] for r in rows}, {'wasserstein_val'})
            self.assertTrue(all(float(r['spearman']) == -1 for r in rows))
            for axis in (0, 1):
                path = Path(directory)/f'axis{axis}.png'
                matrix.plot_case_spearman(doc, path, axis, dpi=45)
                self.assertGreater(path.stat().st_size, 1000)


if __name__ == '__main__':
    unittest.main()
