"""Data generation and training have a portable, model-independent boundary."""
import copy
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mmdproxy.config import Config
from mmdproxy.data import build_bundle
from mmdproxy.data.generation import prepare_grid
from mmdproxy.data.prepared import PreparedBundle
from mmdproxy.experiment.sweep import cells, grid_held_out
from mmdproxy.experiment import train


class PreparedDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.csv = self.root/'csv'
        self.csv.mkdir()
        for i, name in enumerate(('A', 'B', 'C')):
            x = np.arange(1000)
            pd.DataFrame({'date': pd.date_range('2020-01-01', periods=1000, freq='h'),
                          'x': np.sin(x/(11+i))+.001*x}).to_csv(self.csv/f'{name}.csv', index=False)
        self.doc = {'sweep': {'train': [['A','x','0:8'], ['B','x','0:8']],
                              'val': [['B','x','8:9'], ['C','x','8:9']]},
                    'study': {'test': ['A','x','9:10']},
                    'data': {'path': str(self.csv), 'seq_len': 16, 'label_len': 8,
                             'pred_len': 8, 'budget': 32, 'val_budget': 7, 'test_budget': 5},
                    'model': {'name': 'dlinear'},
                    'training': {'epochs': 1, 'batch_size': 8, 'seeds': [0], 'keep_checkpoints': 'last'},
                    'selection': {'arms': ['random', 'greats', 'wasserstein_val', 'mmd_val'],
                                  'ratio': .5, 'record': False},
                    'distance': {'gamma': .1, 'pool': 8, 'n_samples': 4, 'repeats': 1}}
        self.artifact = self.root/'prepared'
        self.manifest = prepare_grid(self.doc, self.artifact)

    def config(self, index=0):
        doc = json.loads((self.artifact/'experiment.json').read_text())
        doc['data']['prepared_root'] = str(self.artifact)
        return Config(cells(doc)[index][2])

    def test_frozen_four_tuples_match_raw_and_no_csv_dependency(self):
        raw_doc = copy.deepcopy(self.doc)
        raw_doc['data']['held_out'] = grid_held_out(raw_doc)
        raw = build_bundle(Config(cells(raw_doc)[0][2]))
        expected = {role: [tuple(t.numpy() for t in ds[i]) for i in range(len(ds))]
                    for role, ds in [('train', raw.train), ('val', raw.val), ('test', raw.test)]}
        shutil.rmtree(self.csv)
        frozen = build_bundle(self.config())
        self.assertIsInstance(frozen, PreparedBundle)
        self.assertIsNone(frozen._test)
        for role, ds in [('train', frozen.train), ('val', frozen.val), ('test', frozen.test)]:
            for i, expected_item in enumerate(expected[role]):
                for actual, wanted in zip(ds[i], expected_item):
                    np.testing.assert_array_equal(actual.numpy(), wanted)
            np.testing.assert_array_equal(frozen.windows(role), raw.windows(role))
        second = build_bundle(self.config(3))
        np.testing.assert_array_equal(frozen.windows('test'), second.windows('test'))
        self.assertEqual(len(self.manifest['train']), 2)
        self.assertEqual(len(self.manifest['val']), 2)
        self.assertEqual(len(list(self.artifact.glob('*.npz'))), 5)

    def test_portability_and_reject_modified_data_or_settings(self):
        moved = self.root/'moved'
        shutil.copytree(self.artifact, moved)
        cfg = self.config()
        original_id = cfg.data_fingerprint()['data']['prepared_id']
        doc = copy.deepcopy(cfg.raw)
        doc['data']['prepared_root'] = str(moved)
        self.assertEqual(original_id, Config(doc).data_fingerprint()['data']['prepared_id'])
        self.assertEqual(len(build_bundle(Config(doc)).train), 32)
        doc['data']['val_budget'] = 6
        with self.assertRaisesRegex(ValueError, 'settings differ'):
            build_bundle(Config(doc))
        entry = self.manifest['train'][0]
        with (self.artifact/entry['file']).open('ab') as f:
            f.write(b'changed')
        with self.assertRaisesRegex(ValueError, 'changed'):
            build_bundle(self.config())
        with self.assertRaisesRegex(ValueError, 'not empty'):
            prepare_grid(self.doc, self.artifact)

    def test_grid_controls_config_overrides_and_preflight(self):
        spec = importlib.util.spec_from_file_location('grid_cli', ROOT/'tools'/'train_grid.py')
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        config = self.root/'training.json'
        supplied = {'model': {'name': 'dlinear', 'kernel_size': 7},
                    'training': {'epochs': 2, 'seeds': [5], 'lr': .002},
                    'selection': {'arms': ['random']}}
        config.write_text(json.dumps(supplied))
        common = ['--config', str(config), '--data', str(self.artifact),
                  '--output', str(self.root/'controlled')]
        with mock.patch.object(cli.sweep, 'run') as run, contextlib.redirect_stdout(io.StringIO()):
            cli.main(common + ['--model', 'dlinear', '--methods', 'greats', 'mmd_val',
                               '--seeds', '0', '2', '--epochs', '3', '--gpu', '1',
                               '--set', 'training.lr=0.003', '--cells', '0', '2', '--dry-run', '--resume',
                               '--reuse-shared-data'])
        experiment = run.call_args.args[0]
        options = run.call_args.kwargs
        self.assertEqual(experiment['model'], {'name': 'dlinear', 'kernel_size': 7})
        self.assertEqual(experiment['training']['epochs'], 3)
        self.assertEqual(experiment['training']['lr'], .003)
        self.assertEqual(experiment['training']['gpu'], 1)
        self.assertEqual(experiment['training']['seeds'], [0, 2])
        self.assertEqual(experiment['selection']['arms'], ['greats', 'mmd_val'])
        self.assertEqual(options['indices'], [0, 2])
        self.assertTrue(options['dry_run'])
        self.assertTrue(options['resume'])
        self.assertTrue(experiment['reuse_shared_data'])
        with mock.patch.object(cli.sweep, 'run') as run, contextlib.redirect_stdout(io.StringIO()):
            cli.main(common + ['--num-seeds', '3', '--trains', 'A:', '--vals', 'C:',
                               '--max-cells', '1', '--dry-run'])
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0]['training']['seeds'], [0, 1, 2])
        self.assertEqual(run.call_args.kwargs['trains'], ['A:'])
        self.assertEqual(run.call_args.kwargs['vals'], ['C:'])
        self.assertEqual(run.call_args.kwargs['limit'], 1)
        new_methods = ['mmd_val_no_window_norm', 'wasserstein_val_no_window_norm']
        with mock.patch.object(cli.sweep, 'run') as run, contextlib.redirect_stdout(io.StringIO()):
            cli.main(common + ['--methods', *new_methods, '--stages', 'train', '--dry-run'])
        self.assertEqual(run.call_args.args[0]['selection']['arms'], new_methods)
        self.assertEqual(run.call_args.args[0]['distance']['repr'], 'revin')
        self.assertEqual(run.call_args.kwargs['stages'], ['train'])
        supplied.update(data={'prepared_root': 'prepared'}, out_dir='configured_results')
        config.write_text(json.dumps(supplied))
        with mock.patch.object(cli.sweep, 'run') as run, contextlib.redirect_stdout(io.StringIO()):
            cli.main(['--config', str(config), '--dry-run'])
        self.assertEqual(run.call_args.args[0]['out_dir'], str((self.root/'configured_results').resolve()))
        self.assertEqual(run.call_args.args[0]['training']['seeds'], [5])
        with mock.patch.object(cli.sweep, 'run') as run, contextlib.redirect_stdout(io.StringIO()):
            cli.main(common + ['--models', 'cats', '--set', 'model.d_model=32', '--dry-run'])
        self.assertEqual(run.call_args.args[0]['model'], {'name': 'cats', 'd_model': 32})
        supplied['models'] = ['timexer', 'mlf', 'pdf']
        config.write_text(json.dumps(supplied))
        with mock.patch.object(cli.sweep, 'run') as run, contextlib.redirect_stdout(io.StringIO()):
            cli.main(common + ['--dry-run'])
        self.assertEqual([call.args[0]['model']['name'] for call in run.call_args_list], supplied['models'])
        self.assertTrue(all(call.args[0]['model'] == {'name': name}
                            for call, name in zip(run.call_args_list, supplied['models'])))
        for extra in (['--models', 'pdf'], ['--set', 'model.name=mlf']):
            with mock.patch.object(cli.sweep, 'run') as run, contextlib.redirect_stdout(io.StringIO()):
                cli.main(common + extra + ['--dry-run'])
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.args[0]['model']['name'], 'pdf' if extra[0] == '--models' else 'mlf')
        supplied['models'] = 'pdf'
        config.write_text(json.dumps(supplied))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(common + ['--dry-run'])
        supplied.pop('models')
        config.write_text(json.dumps(supplied))
        with mock.patch.object(cli.sweep, 'run') as run, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.main(common + ['--set', 'data.val_budget=6', '--dry-run'])
            run.assert_not_called()
        for extra in (['--num-seeds', '0'], ['--seeds', '-1'], ['--methods', 'typo']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.main(common + extra + ['--dry-run'])

    def test_used_data_plot_exact_counts_values_and_config_order(self):
        spec = importlib.util.spec_from_file_location('plot_grid_data', ROOT/'tools'/'plot_grid_data.py')
        plot = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(plot)
        # Config order, rather than filesystem or manifest order, determines rows.
        config = self.root/'plot.json'
        config.write_text(json.dumps({'data': {'prepared_root': 'prepared'},
                                      'sweep': {'train': list(reversed(self.doc['sweep']['train']))}}))
        shutil.rmtree(self.csv)
        root, manifest, cfg, trains, vals, test = plot.load_design(config)
        self.assertEqual(trains[0]['selector'], 'B:x:0:8')
        expected = build_bundle(self.config(2)).train
        values, column = plot.trace(root, trains[0], cfg.data['label_len'], 'last-input')
        self.assertEqual(column, 15)
        self.assertEqual(len(values), 32)
        for i in range(len(expected)):
            self.assertEqual(values[i], float(expected[i][0][-1, 0]))
        output = self.root/'used_data.png'
        records = plot.draw(root, manifest, cfg, trains, vals, test, output, dpi=40)
        self.assertEqual([r['n_windows'] for r in records], [32, 7, 32, 7, 5])
        self.assertGreater(output.stat().st_size, 0)
        import csv
        with output.with_suffix('.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2*32+2*7+5)
        meta = json.loads(output.with_suffix('.json').read_text())
        self.assertEqual(meta['layout'], {'train_column': 0, 'validation_column': 1, 'test_bottom': True})
        self.assertEqual(meta['dataset_id'], self.manifest['dataset_id'])

    def test_two_distance_rankings_and_exact_wasserstein(self):
        spec = importlib.util.spec_from_file_location('ranked_grid_data', ROOT/'tools'/'plot_grid_data.py')
        plot = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(plot)
        self.assertAlmostEqual(plot.wasserstein2([[0.], [2.]], [[1.], [1.], [4.]]), np.sqrt(2))
        self.assertAlmostEqual(plot.wasserstein2([[1.], [1.], [4.]], [[0.], [2.]]), np.sqrt(2))
        self.assertAlmostEqual(plot.wasserstein2([[0.,0.], [0.,0.]], [[3.,4.]]), 5.)
        self.assertEqual(plot.wasserstein2([[0.], [2.]], [[0.], [2.]]), 0.)
        with self.assertRaisesRegex(ValueError, 'cost arrays'):
            plot.wasserstein2([[0.], [2.]], [[1.], [1.], [4.]], max_cost_mb=.0001)
        shutil.rmtree(self.csv)
        output = self.root/'ranked.png'
        with contextlib.redirect_stdout(io.StringIO()):
            plot.main(['--config', str(self.artifact/'experiment.json'), '--output', str(output), '--dpi', '40'])
        plotted = []
        for metric in ['mmd', 'wasserstein']:
            path = output.with_name('ranked_'+metric+'.png')
            self.assertGreater(path.stat().st_size, 0)
            meta = json.loads(path.with_suffix('.json').read_text())
            self.assertEqual(meta['dataset_id'], self.manifest['dataset_id'])
            self.assertEqual(meta['rank_by'], metric)
            for role in ['train', 'val']:
                rr = [r for r in meta['panels'] if r['role'] == role]
                self.assertEqual([r['distance_to_test'] for r in rr], sorted(r['distance_to_test'] for r in rr))
                self.assertEqual([r['rank_in_column'] for r in rr], [1, 2])
            import csv
            with path.with_suffix('.csv').open() as f:
                plotted.append(sorted(list(csv.DictReader(f)), key=lambda r:(r['role'],r['selector'],int(r['used_window']))))
        self.assertEqual(plotted[0], plotted[1])  # Only panel order changes, not data.

    def test_window_norm_only_changes_selection_and_not_model_inputs(self):
        from mmdproxy.training.evaluate import mse_loss
        original_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, original_threads)
        shutil.rmtree(self.csv)
        doc = copy.deepcopy(self.config().raw)
        doc['selection']['options']['greats'] = {'start_step': 0, 'guiding_size': 4}
        baseline_inputs = build_bundle(Config(doc)).train.values[:, :16]
        allowed = {row.tobytes() for row in baseline_inputs}
        results = {}
        for representation in ('revin', 'raw'):
            doc['distance']['repr'] = representation
            doc['out_dir'] = str(self.root/representation)
            cfg = Config(doc)
            bundle = build_bundle(cfg)
            np.testing.assert_array_equal(bundle.train.values[:, :16], baseline_inputs)
            seen = []

            def check_inputs(model, batch, device, pred_len):
                for row in batch[0].numpy():
                    self.assertIn(row.tobytes(), allowed)
                seen.append(len(batch[0]))
                return mse_loss(model, batch, device, pred_len)

            with mock.patch('mmdproxy.training.loop.mse_loss', side_effect=check_inputs), \
                 contextlib.redirect_stdout(io.StringIO()):
                result = train.run(cfg, bundle, cfg.out_dir, device=torch.device('cpu'))
            self.assertTrue(seen)
            self.assertEqual(result['fingerprint']['distance']['repr'], representation)
            results[representation] = {row['arm']: row for row in result['runs']}
            self.assertEqual(set(results[representation]), set(cfg.arms))
        for arm in ('random', 'greats'):
            self.assertEqual(results['raw'][arm]['epochs'], results['revin'][arm]['epochs'])
            self.assertEqual(results['raw'][arm]['summary'], results['revin'][arm]['summary'])
        self.assertGreater(results['raw']['greats']['selector']['active_steps'], 0)

    def test_prepared_kernel_refits_for_raw_representation_without_test(self):
        from mmdproxy.distance import shared_gamma
        from mmdproxy.data.prepared import prepared_representations
        from mmdproxy.experiment import sweep
        doc = json.loads((self.artifact/'experiment.json').read_text())
        doc['data']['prepared_root'] = str(self.artifact)
        doc['distance'].update(repr='raw', gamma=None)
        root = str(self.root/'kernel')
        trains, vals, _ = sweep._axis_sels(doc)
        expected_reps = [R for selectors, role in ((trains, 'train'), (vals, 'val'))
                         for _, R in prepared_representations(selectors, role, doc, doc['distance']['pool'])]
        expected = shared_gamma(expected_reps, doc['distance']['seed'], cap=4000)
        (self.artifact/self.manifest['test']['file']).unlink()
        shutil.rmtree(self.csv)
        actual, _ = sweep.grid_gamma(doc, root)
        self.assertEqual(actual, expected)
        with mock.patch('mmdproxy.distance.shared_gamma', side_effect=AssertionError('cache missed')):
            self.assertEqual(sweep.grid_gamma(doc, root)[0], actual)
        self.assertEqual(json.loads((Path(root)/'kernel.json').read_text())['key']['repr'], 'raw')

    def test_new_methods_extend_existing_results_without_retraining_old_methods(self):
        from mmdproxy.experiment import io as disk, last_eval, report, subset
        from mmdproxy.training.evaluate import mse_loss
        original_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, original_threads)
        shutil.rmtree(self.csv)
        doc = copy.deepcopy(self.config().raw)
        doc['out_dir'] = str(self.root/'continued')
        doc['selection']['record'] = True
        doc['selection']['options']['greats'] = {'start_step': 0, 'guiding_size': 4}
        cfg = Config(doc)
        bundle = build_bundle(cfg)
        with contextlib.redirect_stdout(io.StringIO()):
            subset.run(cfg, bundle)
            train.run(cfg, bundle, cfg.out_dir, device=torch.device('cpu'))
        original = disk.read(cfg.out_dir, 'results.json')
        paths = list(Path(cfg.out_dir, 'runs').rglob('*'))
        saved_files = {p: p.read_bytes() for p in paths if p.is_file()}
        attraction = Path(cfg.shared_dir, 'attraction_val.npz').read_bytes()
        old_subsets = copy.deepcopy(disk.read(cfg.shared_dir, 'subsets.json')['subsets'])
        new_methods = ['mmd_val_no_window_norm', 'wasserstein_val_no_window_norm',
                       'mmd_val_history_norm', 'wasserstein_val_history_norm']
        doc['selection']['arms'] += new_methods
        extended = Config(doc)
        self.assertEqual(extended.fingerprint(), original['fingerprint'])
        allowed = {row[:bundle.seq_len].tobytes() for row in bundle.train.values}
        seen = []

        def check_inputs(model, batch, device, pred_len):
            for row in batch[0].numpy():
                self.assertIn(row.tobytes(), allowed)
            seen.append(len(batch[0]))
            return mse_loss(model, batch, device, pred_len)

        with mock.patch.object(train, 'train_arm', wraps=train.train_arm) as trained, \
             mock.patch('mmdproxy.training.loop.mse_loss', side_effect=check_inputs), \
             contextlib.redirect_stdout(io.StringIO()):
            combined = train.run(extended, bundle, extended.out_dir, device=torch.device('cpu'), resume=True)
        self.assertEqual([c.args[0] for c in trained.call_args_list], new_methods)
        self.assertTrue(seen)
        self.assertEqual(combined['runs'][:len(original['runs'])], original['runs'])
        self.assertEqual(len(combined['runs']), 8)
        for path, before in saved_files.items():
            self.assertEqual(path.read_bytes(), before)
        self.assertEqual(Path(cfg.shared_dir, 'attraction_val.npz').read_bytes(), attraction)
        cached = disk.read(cfg.shared_dir, 'subsets.json')
        for arm, row in old_subsets.items():
            self.assertEqual(cached['subsets'][arm], row)
        for arm in new_methods:
            representation = 'history' if arm.endswith('_history_norm') else 'raw'
            self.assertEqual(cached['subsets'][arm]['repr'], representation)
            self.assertEqual(cached['subsets'][arm]['n_selected'], 16)
            self.assertEqual(combined['runs'][-len(new_methods) + new_methods.index(arm)]['selector']['repr'], representation)
        self.assertTrue(Path(cfg.shared_dir, 'attraction_val_history_norm.npz').is_file())
        self.assertTrue(Path(cfg.shared_dir, 'attraction_val_no_window_norm.npz').is_file())
        with mock.patch.object(train, 'train_arm', side_effect=AssertionError('retrained')), \
             contextlib.redirect_stdout(io.StringIO()):
            resumed = train.run(extended, bundle, extended.out_dir, device='cpu', resume=True)
        self.assertEqual(resumed['runs'], json.loads(json.dumps(combined['runs'])))
        with mock.patch.object(bundle, 'windows', side_effect=AssertionError('cache missed')), \
             contextlib.redirect_stdout(io.StringIO()):
            subset.run(extended, bundle)
        with contextlib.redirect_stdout(io.StringIO()), mock.patch('mmdproxy.experiment.plots.draw', return_value=[]):
            summary = report.run(extended, bundle, extended.out_dir, skip_distribution=True)
            final = last_eval.run(extended, bundle, extended.out_dir, device='cpu')
        self.assertEqual(set(summary['outcome']['arms']), set(extended.arms))
        self.assertTrue(all(arm+'_seed0' in summary['windows'] for arm in new_methods))
        self.assertEqual({r['arm'] for r in final['runs']}, set(extended.arms))

    def test_gap_tool_and_training_without_raw_csvs(self):
        shutil.rmtree(self.csv)
        cfg = self.config()
        cfg.raw['out_dir'] = str(self.root/'training')
        cfg = Config(cfg.raw)
        bundle = build_bundle(cfg)
        result = train.run(cfg, bundle, cfg.out_dir, seeds=[0], device=torch.device('cpu'))
        self.assertEqual({r['arm'] for r in result['runs']}, set(cfg.arms))
        self.assertTrue(all('selected_test_mse' in r['summary'] for r in result['runs']))
        self.assertEqual(result['meta']['prepared_dataset_id'], self.manifest['dataset_id'])
        proc = subprocess.run([sys.executable, str(ROOT/'tools'/'plot_gaps_to_test.py'),
                               '--config', str(self.artifact/'experiment.json'), '--exact',
                               '--compact', '--device', 'cpu', '--data_path', str(self.csv),
                               '--output', str(self.root/'gaps.png')], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)
        gaps = json.loads((self.root/'gaps.json').read_text())
        self.assertEqual(gaps['test_n_windows'], 5)
        self.assertEqual({r['n_windows'] for r in gaps['train']}, {32})
        self.assertEqual({r['n_windows'] for r in gaps['val']}, {7})
        proc = subprocess.run([sys.executable, str(ROOT/'tools'/'train_grid.py'), '--data', str(self.artifact),
                               '--output', str(self.root/'dryrun'), '--models', 'cats', 'dlinear', '--dry-run'],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)

    def test_matrix_orders_axes_and_values_by_matching_proxy(self):
        from mmdproxy.experiment import matrix, matrix_order
        from mmdproxy.experiment import io as disk
        doc = json.loads((self.artifact/'experiment.json').read_text())
        doc['data']['prepared_root'] = str(self.artifact)
        doc['out_dir'] = str(self.root/'results')
        for i, _, cell in cells(doc):
            cfg = Config(cell)
            disk.ensure(cfg.out_dir)
            runs = [{'arm': arm, 'seed': 0,
                     'summary': {'selected_test_mse': 10*i + offset}}
                    for offset, arm in enumerate(self.doc['selection']['arms'])]
            disk.write(cfg.out_dir, 'results.json', {'runs': runs})
        cfg = Config(cells(doc)[0][2])
        # Load the real budgeted windows, then verify that later models reuse
        # exactly those scores without another distance calculation.
        tn, vn, rows, _ = matrix.read_grid(doc)
        root = self.root/'plots'
        disk.ensure(root)
        scores, definition = matrix_order.measure(doc, cfg, tn, vn, ['mmd', 'wasserstein'], root)
        with mock.patch.object(matrix_order, 'distances_to_test', side_effect=AssertionError('cache missed')):
            cached, _ = matrix_order.measure(doc, cfg, tn, vn, ['mmd', 'wasserstein'], root)
        self.assertEqual(cached, scores)
        # Force distinct axis orders so accidental config ordering cannot pass.
        scores = {('train', tn[0]): {'mmd': 2., 'wasserstein': 1.},
                  ('train', tn[1]): {'mmd': 1., 'wasserstein': 2.},
                  ('val', vn[0]): {'mmd': 1., 'wasserstein': 2.},
                  ('val', vn[1]): {'mmd': 2., 'wasserstein': 1.}}
        shutil.rmtree(self.csv)
        with mock.patch.object(matrix_order, 'measure', return_value=(scores, definition)):
            outputs = matrix.run(doc, cfg, out_dir=str(root), dpi=40, seeds=[0])
        for metric, output in outputs.items():
            self.assertEqual(output['trains'], matrix_order.ordered(tn, 'train', metric, scores))
            self.assertEqual(output['vals'], matrix_order.ordered(vn, 'val', metric, scores))
            self.assertEqual(output['delta_spearman']['arms'], ['greats', metric+'_val'])
            for i, t in enumerate(output['trains']):
                for j, v in enumerate(output['vals']):
                    # Values must follow their labels after permutation.
                    expected = rows[(t, v)]['runs'][0]['summary']['selected_test_mse']
                    self.assertEqual(output['loss']['random'][i][j], expected)
            self.assertEqual(output['ordering']['metric'], metric)
            figs = root/'comparisons'/(metric+'_val')/'dlinear'/'figures'
            self.assertEqual(len(list(figs.glob('*.png'))), 7)
            import csv
            csv_path = figs.parent/'matrix_spearman_cases__dlinear__selected__seeds0.csv'
            with csv_path.open() as handle:
                cases = list(csv.DictReader(handle))
            self.assertEqual(len(cases), 5)
            self.assertEqual({r['y_arm'] for r in cases}, {metric+'_val'})
            self.assertEqual([r['name'] for r in cases if r['scope'] == 'fixed_train'], output['trains'])
        with mock.patch.object(matrix_order, 'measure', side_effect=AssertionError('config order measured data')), mock.patch.object(matrix, 'draw', return_value=[]):
            original = matrix.run(doc, cfg, out_dir=str(root/'config'), sort_by='config')
        self.assertEqual(original['trains'], tn)
        self.assertEqual(original['vals'], vn)
        with self.assertRaisesRegex(ValueError, 'missing/invalid'):
            matrix_order.ordered(tn, 'train', 'mmd', {})
        # Exercise the public command with a partial training config, as used
        # by train_grid, and no raw CSVs left on disk.
        runtime = self.root/'training.json'
        runtime.write_text(json.dumps({'data': {'prepared_root': str(self.artifact)},
                                       'model': {'name': 'dlinear'}}))
        proc = subprocess.run([sys.executable, str(ROOT/'run.py'), 'matrix',
                               '--config', str(runtime), '--out_dir', doc['out_dir'],
                               '--arms', 'random', 'greats', 'mmd_val', '--seeds', '0',
                               '--sort-by', 'mmd', '--dpi', '40'],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)
        written = json.loads((self.root/'results'/'_sweep'/'matrix__dlinear__selected__seeds0.json').read_text())
        self.assertEqual(written['ordering']['metric'], 'mmd')
        self.assertEqual(written['ordering']['reference'], definition['reference'])

    def test_explicit_shared_cache_reuse_across_prepared_ids(self):
        from mmdproxy.experiment import gap, subset
        from mmdproxy.experiment import io as disk
        cfg = self.config()
        cfg.raw['out_dir'] = str(self.root/'cache_reuse')
        cfg = Config(cfg.raw)
        disk.ensure(cfg.shared_dir)
        legacy = copy.deepcopy(cfg.data_fingerprint())
        legacy['data']['prepared_id'] = 'old-manifest-id'
        gap_doc = {'fingerprint': legacy, 'gamma': cfg.distance['gamma']}
        # Keep this test's subset cache independent of transport extension.
        cfg.raw['selection']['arms'] = ['random', 'greats', 'mmd_val']
        cfg = Config(cfg.raw)
        subset_doc = {'fingerprint': legacy,
                      'subsets': {'mmd_val': {'positions': list(range(16))}}}
        disk.write(cfg.shared_dir, 'gap.json', gap_doc)
        disk.write(cfg.shared_dir, 'subsets.json', subset_doc)
        with self.assertRaises(SystemExit):
            disk.check_fingerprint(cfg.shared_dir, 'gap.json', cfg, 'data_fingerprint')
        cfg.raw['reuse_shared_data'] = True
        cfg.raw['model'] = {'name': 'timexer'}
        cfg = Config(cfg.raw)
        bundle = build_bundle(cfg)
        with mock.patch.object(gap, 'measure', side_effect=AssertionError('recomputed gap')), mock.patch.object(subset, 'measure', side_effect=AssertionError('recomputed subset')):
            self.assertEqual(gap.run(cfg, bundle), gap_doc)
            self.assertEqual(subset.run(cfg, bundle), subset_doc)
        selector = train._selector_for('mmd_val', cfg, 0, cfg.out_dir, bundle)
        self.assertIsNotNone(selector)
        # Original cache provenance is preserved, and assertions are recorded.
        self.assertEqual(disk.read(cfg.shared_dir, 'gap.json'), gap_doc)
        self.assertEqual(disk.read(cfg.shared_dir, 'subsets.json'), subset_doc)
        assertions = disk.read(cfg.shared_dir, 'shared_data_reuse.json')['assertions']
        self.assertEqual(len(assertions), 2)
        self.assertTrue(all(a['original_prepared_id'] == 'old-manifest-id' for a in assertions))
        for change in ('quota', 'kernel', 'selector', 'order'):
            changed = copy.deepcopy(legacy)
            if change == 'quota':
                changed['data']['budget'] += 1
            elif change == 'kernel':
                changed['distance']['gamma'] *= 2
            elif change == 'selector':
                changed['val'][1] = 'other-channel'
            else:
                changed['data']['budget_seed'] += 1
            disk.write(cfg.shared_dir, 'gap.json', {'fingerprint': changed})
            with self.subTest(change=change), self.assertRaises(SystemExit):
                disk.check_fingerprint(cfg.shared_dir, 'gap.json', cfg, 'data_fingerprint')
        # Resume accepts an ID-only change, but never architecture/training changes.
        disk.ensure(cfg.out_dir)
        result_fp = copy.deepcopy(cfg.fingerprint())
        result_fp['data']['prepared_id'] = 'old-manifest-id'
        disk.write(cfg.out_dir, 'results.json', {'fingerprint': result_fp})
        self.assertIsNotNone(disk.check_fingerprint(cfg.out_dir, 'results.json', cfg))
        for field in ('model', 'training'):
            changed = copy.deepcopy(result_fp)
            if field == 'model':
                changed['model']['name'] = 'dlinear'
            else:
                changed['training']['lr'] *= 2
            disk.write(cfg.out_dir, 'results.json', {'fingerprint': changed})
            with self.subTest(field=field), self.assertRaises(SystemExit):
                disk.check_fingerprint(cfg.out_dir, 'results.json', cfg)
        # Current prepared files still have to pass their own checksum checks.
        train_file = self.artifact/self.manifest['train'][0]['file']
        train_file.write_bytes(b'changed data')
        with self.assertRaisesRegex(ValueError, 'prepared data file changed'):
            build_bundle(cfg)

    def test_resume_partial_model_across_id_then_extend_last_evaluation(self):
        from mmdproxy.experiment import io as disk, last_eval
        cfg = self.config()
        cfg.raw['out_dir'] = str(self.root/'resume_partial')
        cfg = Config(cfg.raw)
        bundle = build_bundle(cfg)
        first = train.run(cfg, bundle, cfg.out_dir, arms=['random'], device=torch.device('cpu'))
        first['fingerprint']['data']['prepared_id'] = 'old-manifest-id'
        disk.write(cfg.out_dir, 'results.json', first)
        # Reproduce an existing partial results_last.json from the legacy ID.
        last_eval.run(cfg, bundle, cfg.out_dir, device='cpu')
        original_random = copy.deepcopy(first['runs'][0])
        cfg.raw['reuse_shared_data'] = True
        cfg = Config(cfg.raw)
        with mock.patch.object(train, 'train_arm', wraps=train.train_arm) as run_arm:
            complete = train.run(cfg, bundle, cfg.out_dir, resume=True, device=torch.device('cpu'))
        self.assertEqual({call.args[0] for call in run_arm.call_args_list},
                         {'greats', 'mmd_val', 'wasserstein_val'})
        self.assertEqual(next(r for r in complete['runs'] if r['arm'] == 'random'), original_random)
        self.assertEqual(complete['fingerprint'], cfg.fingerprint())
        finished = last_eval.run(cfg, bundle, cfg.out_dir, device='cpu')
        self.assertEqual({r['arm'] for r in finished['runs']}, set(cfg.arms))
        self.assertTrue(all(r['summary'].get('last_test_mse') is not None for r in finished['runs']))
        self.assertEqual(finished['source_fingerprint'], complete['fingerprint'])
        audit = disk.read(cfg.out_dir, 'prepared_data_reuse.json')['assertions']
        self.assertEqual({row['cache'] for row in audit}, {'results.json', 'results_last.json'})
        self.assertTrue(all(row['original_prepared_id'] == 'old-manifest-id' for row in audit))


if __name__ == '__main__':
    unittest.main()
