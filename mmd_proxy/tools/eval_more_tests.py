#!/usr/bin/env python3
"""Score saved final models on more test sets. Nothing is retrained.

By default the test sets are block 9 of every training source in the grid (the
same place as the ETTh1 test). Models train on blocks 0-7 and are guided by
block 8, so block 9 is unseen. Windows use the same scaling, count and even
spacing as the grid's own data.

Existing results are only read. Scores go to OUTPUT/<grid>/<cell>/<model>.json,
and finished scores are skipped when the command is repeated. The grid's own
test is scored again too, and compared with the saved value as a check.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from mmdproxy.config import Config
from mmdproxy.data.bundle import Bundle
from mmdproxy.experiment.last_eval import _device
from mmdproxy.models import build_model
from mmdproxy.spec import parse_sel, sel_name
from mmdproxy.training.evaluate import evaluate

CLOCK = 'timestamp_(min)'   # every normalised window is the same line


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', type=Path, nargs='+', required=True, help='Grid result folders holding the saved models')
    p.add_argument('--output', type=Path, default=ROOT.parent/'results'/'more_tests')
    p.add_argument('--data-path', type=Path, default=ROOT.parent/'demos'/'local_data', help='Folder with the raw CSVs')
    p.add_argument('--arms', nargs='+', default=['random', 'mmd_val_stepwise', 'greats', 'opus'])
    p.add_argument('--models', nargs='+', help='Default: every model found')
    p.add_argument('--seeds', type=int, nargs='+', default=[0])
    p.add_argument('--tests', nargs='+', metavar='DATA:CHANNEL', help='Replace the default test sets')
    p.add_argument('--also', nargs='+', default=[], metavar='DATA:CHANNEL', help='Add test sets to the default ones')
    p.add_argument('--gpu', type=int)
    p.add_argument('--dry-run', action='store_true', help='Only count the saved models')
    return p


def load_config(doc):
    """A run's saved settings, without needing its prepared-data folder."""
    doc = json.loads(json.dumps(doc))
    doc['data'].pop('prepared_root', None)
    return Config(doc)


def read_config(path):
    """config.json, ignoring leftover text after the complete document.

    Two processes resuming one grid at the same moment could write this file
    over each other, leaving the tail of the longer version behind.
    """
    doc, _ = json.JSONDecoder().raw_decode(path.read_text())
    return doc


def find_runs(root, args):
    """Finished runs with a final checkpoint, and how many lack one."""
    found, missing = [], 0
    for path in sorted(root.glob('*/*/runs/*/run.json')):
        arm, _, seed = path.parent.name.rpartition('_seed')
        model = path.parents[2].name
        if arm not in args.arms or int(seed) not in args.seeds or (args.models and model not in args.models):
            continue
        run = json.loads(path.read_text())
        cfg_doc = read_config(path.parents[2]/'config.json')
        epochs = int(cfg_doc['training']['epochs'])
        if len(run.get('epochs') or []) != epochs:
            continue
        checkpoint = path.parent/f'e{epochs}.pth'
        if checkpoint.exists():
            found.append((path.parents[2], model, arm, int(seed), checkpoint, cfg_doc))
        else:
            missing += 1
    return found, missing


def grid_sources(runs):
    return list(dict.fromkeys(f'{s[0]}:{s[1]}' for *_, doc in runs for s in train_sources(doc)))


def train_sources(doc):
    return [(s.data, s.channel) for s in load_config(doc).train_sels]


def build_tests(cfg, names, data_path):
    """The new windows, scaled exactly as the grid scaled each series."""
    d = cfg.data
    base = Bundle(cfg.train_sels, cfg.val_sel, cfg.test_sel, seq_len=d['seq_len'], label_len=d['label_len'],
                  pred_len=d['pred_len'], n_blocks=d['n_blocks'], data_path=str(data_path), cache_dir=d['cache_dir'],
                  budget=d['budget'], budget_mode=d['budget_mode'], seed=d['budget_seed'], overlap=d['overlap'],
                  scale=d['scale'], context=d['context'], held_out=d['held_out'],
                  val_budget=d['val_budget'], test_budget=d['test_budget'])
    last = d['n_blocks'] - 1
    tests = {}
    for name in names:
        data, channel = name.split(':', 1)
        tests[name] = base._eval_dataset(parse_sel([data, channel, f'{last}:{last+1}'], 'test'), 'test')
    own = f'{cfg.test_sel.data}:{cfg.test_sel.channel}'
    tests.setdefault(own, base.test)
    return tests, own


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.gpu is not None and args.gpu < 0:
        p.error('--gpu must be nonnegative')
    for root in args.results:
        root = root.resolve()
        if not root.is_dir():
            p.error(f'{root} is not a folder')
        runs, missing = find_runs(root, args)
        print(f'\n{root.name}: {len(runs)} saved models to score, {missing} finished runs without a checkpoint', flush=True)
        if args.dry_run or not runs:
            continue
        names = args.tests or [s for s in grid_sources(runs) if CLOCK not in s]
        names = list(dict.fromkeys(names + args.also))
        cache, drift, done, start = {}, {}, 0, time.time()
        for n, (cell, model_name, arm, seed, checkpoint, doc) in enumerate(runs, 1):
            cfg = load_config(doc)
            key = json.dumps({k: cfg.data.get(k) for k in ('held_out', 'budget', 'val_budget', 'test_budget', 'n_blocks',
                              'seq_len', 'pred_len', 'scale', 'budget_mode', 'budget_seed')}, sort_keys=True)
            if key not in cache:
                cache[key] = build_tests(cfg, names, args.data_path.resolve())
                print('  test sets: ' + ', '.join(f'{k} ({len(v)})' for k, v in cache[key][0].items()), flush=True)
            tests, own = cache[key]
            out = args.output/root.name/cell.parent.name/f'{model_name}.json'
            record = json.loads(out.read_text()) if out.exists() else {
                'grid': root.name, 'model': model_name, 'train': sel_name(cfg.train_sels[0]),
                'guide': sel_name(cfg.val_sel), 'original_test': own, 'runs': {}}
            stamp = [checkpoint.stat().st_size, int(checkpoint.stat().st_mtime)]
            entry = record['runs'].get(f'{arm}_seed{seed}')
            if not entry or entry['checkpoint'] != stamp:
                entry = {'checkpoint': stamp, 'mse': {}, 'mae': {}}
            todo = [t for t in tests if t not in entry['mse']]
            if todo:
                device = _device(cfg, f'cuda:{args.gpu}' if args.gpu is not None and torch.cuda.is_available() else None)
                sample = tests[own][0][0]
                model = build_model(cfg.model, sample.shape[-1], cfg.data['seq_len'], cfg.data['pred_len'],
                                    device=device).to(device)
                model.load_state_dict(torch.load(checkpoint, map_location=device))
                for t in todo:
                    torch.manual_seed(0)   # some models draw random numbers even when testing
                    m = evaluate(model, tests[t], device, cfg.data['pred_len'], cfg.training['batch_size']*2)
                    entry['mse'][t], entry['mae'][t] = float(m['mse']), float(m['mae'])
                record['runs'][f'{arm}_seed{seed}'] = entry
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix('.tmp')
                tmp.write_text(json.dumps(record, indent=1)+'\n')
                tmp.replace(out)
                done += 1
            saved = cell/'results_last.json'
            if saved.exists():
                for r in json.loads(saved.read_text())['runs']:
                    old = (r.get('summary') or {}).get('last_test_mse')
                    if r['arm'] == arm and int(r['seed']) == seed and old:
                        drift.setdefault(model_name, []).append(abs(entry['mse'][own]/old - 1))
            if n % 50 == 0 or n == len(runs):
                print(f'  {n}/{len(runs)} done, {time.time()-start:.0f}s', flush=True)
        print(f'  scored {done}, already finished {len(runs)-done}. Scores -> {args.output/root.name}')
        for m, v in sorted(drift.items()):
            print(f'  check {m}: {own} error matches the saved value within {100*max(v):.3f}% ({len(v)} models)')


if __name__ == '__main__':
    main()
