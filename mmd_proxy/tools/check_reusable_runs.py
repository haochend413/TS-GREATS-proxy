#!/usr/bin/env python3
"""Check whether runs from another results tree match the current 8x8 grid.

This tool is read-only. A matching cell name alone is insufficient: scaling,
held-out blocks, model, training, and selector settings must also match.
"""

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmdproxy.config import Config, load_doc
from mmdproxy.experiment.sweep import cells, grid_held_out


def completed(run, cfg):
    key = f'{cfg.report["summary"]}_test_{cfg.report["metric"]}'
    value = (run.get('summary') or {}).get(key)
    return (run.get('test_evaluations') == 1
            and len(run.get('epochs') or []) == int(cfg.training['epochs'])
            and isinstance(value, (int, float)) and math.isfinite(value))


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        print(f'Cannot read {path}: {exc}', file=sys.stderr)
        return None


def differences(old, new, prefix=''):
    """Show the settings behind a fingerprint mismatch, not just its section."""
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new)):
            yield from differences(old.get(key), new.get(key),
                                   f'{prefix}.{key}' if prefix else key)
    elif old != new:
        left, right = repr(old), repr(new)
        yield (prefix, left[:150], right[:150])


def checkpoint_counts(folder, model, cfg):
    """Count complete checkpoint directories for full/GREATS/random seeds."""
    runs_dir = folder / model / 'runs'
    counts = []
    for arm in ('full', 'greats', 'random'):
        counts.append(sum(
            (run_dir / 'best_val.pth').is_file()
            and (run_dir / f'e{cfg.training["epochs"]}.pth').is_file()
            for run_dir in runs_dir.glob(f'{arm}_seed*') if run_dir.is_dir()
        ))
    return '/'.join(str(n) for n in counts)


def current_results(root, slug, model, cfg):
    """Report completed current runs, with seed 0 marked explicitly."""
    path = root / slug / model / 'results.json'
    result = read(path) if path.is_file() else None
    if result is None:
        return 'no results.json'
    if result.get('fingerprint') != cfg.fingerprint():
        return 'fingerprint mismatch'
    runs = result.get('runs') or []
    counts = []
    for arm in ('full', 'greats', 'random'):
        done = {r.get('seed') for r in runs
                if r.get('arm') == arm and completed(r, cfg)}
        counts.append(f'{len(done)}/{len(cfg.training["seeds"])}'
                      f' (seed0 {"yes" if 0 in done else "no"})')
    return ', '.join(f'{arm}={count}' for arm, count in
                     zip(('full', 'greats', 'random'), counts))


def inspect_folders(root, current_root, expected, cell_rows):
    """Inspect every configured cell, including those without an old folder."""
    slugs = {slug for slug, _ in expected}
    found = []
    for dirpath, dirnames, _ in os.walk(root):
        folder = Path(dirpath)
        if folder.name in slugs:
            found.append(folder)
            dirnames[:] = []
        else:
            dirnames[:] = [d for d in dirnames if d not in ('runs', 'figures')]
    by_slug = {}
    for folder in found:
        by_slug.setdefault(folder.name, []).append(folder)
    print('\nAll configured cells (complete best_val + final-epoch checkpoint '
          'directories, full/GREATS/random):')
    print('cell  old folder  cats F/G/R  dlinear F/G/R  setting')
    for index, name, slug in cell_rows:
        folders = by_slug.get(slug, [])
        counts = []
        for model in ('cats', 'dlinear'):
            cfg = expected[(slug, model)]
            per_folder = [checkpoint_counts(folder, model, cfg)
                          for folder in folders if (folder / model).is_dir()]
            counts.append('/'.join(str(sum(int(part) for part in parts))
                                   for parts in zip(*(s.split('/') for s in per_folder)))
                          if per_folder else '-')
        print(f'{index + 1:>4}  {"yes" if folders else "no ":>10}  '
              f'{counts[0]:>10}  {counts[1]:>13}  {name}')
    print('\nCurrent completed results for cells with matching old folders:')
    for index, name, slug in cell_rows:
        if slug not in by_slug:
            continue
        print(f'  cell {index + 1}: {name}')
        for model in ('cats', 'dlinear'):
            print(f'    {model}: '
                  f'{current_results(current_root, slug, model, expected[(slug, model)])}')
    print(f'\nMatching cell folders (including those without results.json): {len(found)}')
    for folder in sorted(found):
        print(f'  {folder}')
        for model in ('cats', 'dlinear'):
            model_dir = folder / model
            if not model_dir.is_dir():
                continue
            cfg = expected[(folder.name, model)]
            result_path = model_dir / 'results.json'
            result = read(result_path) if result_path.exists() else None
            saved = (result or {}).get('runs', [])
            print(f'    {model}: results={len(saved)} saved runs')
            old_fingerprint = (result or {}).get('fingerprint')
            if old_fingerprint is None:
                config_path = model_dir / 'config.json'
                old_config = read(config_path) if config_path.exists() else None
                if old_config:
                    try:
                        old_fingerprint = Config(old_config).fingerprint()
                    except (KeyError, ValueError, SystemExit) as exc:
                        print(f'      cannot resolve old config: {exc}')
            if old_fingerprint is not None:
                for name, old, new in differences(old_fingerprint,
                                                  cfg.fingerprint()):
                    print(f'      mismatch {name}: old={old} current={new}')
            runs_dir = model_dir / 'runs'
            if not runs_dir.is_dir():
                print('      no checkpoint directories')
                continue
            for run_dir in sorted(p for p in runs_dir.iterdir()
                                  if p.is_dir() and p.name.split('_seed')[0]
                                  in ('full', 'greats', 'random')):
                checkpoints = list(run_dir.glob('*.pth'))
                last = run_dir / f'e{cfg.training["epochs"]}.pth'
                best = run_dir / 'best_val.pth'
                saved_run = next((r for r in saved
                                  if run_dir.name == f'{r.get("arm")}_seed{r.get("seed")}'),
                                 None)
                test = {k: v for k, v in
                        ((saved_run or {}).get('summary') or {}).items()
                        if k.endswith('_test_mse')}
                print(f'      {run_dir.name}: checkpoints={len(checkpoints)} '
                      f'best_val={best.is_file()} final_epoch={last.is_file()} '
                      f'result={saved_run is not None} test_MSE={test or "-"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old-root', type=Path, required=True)
    parser.add_argument('--current-root', type=Path, required=True)
    parser.add_argument('--config', default='configs/grid_8x8_proxy.json')
    parser.add_argument('--inspect-checkpoints', action='store_true',
                        help='list matching cell folders, setting differences, '
                             'and saved checkpoint files')
    args = parser.parse_args()
    if not args.old_root.is_dir():
        parser.error(f'old results directory not found: {args.old_root}')

    expected = {}
    cell_rows = []
    for model, overrides in [('cats', None),
                             ('dlinear', ['model={"name":"dlinear"}'])]:
        doc = load_doc(args.config, overrides)
        doc['out_dir'] = str(args.current_root)
        held = grid_held_out(doc)
        for index, name, cell in cells(doc):
            cell.setdefault('data', {})['held_out'] = held
            cfg = Config(cell)
            expected[(cfg.slug, model)] = cfg
            if model == 'cats':
                cell_rows.append((index, name, cfg.slug))

    matches = Counter()
    reusable = Counter()
    mismatches = Counter()
    duplicate_matches = Counter()
    seen = set()
    candidates = 0
    for path in args.old_root.rglob('results.json'):
        key = (path.parent.parent.name, path.parent.name)
        cfg = expected.get(key)
        if cfg is None:
            continue
        candidates += 1
        old = read(path)
        if old is None:
            continue
        want = cfg.fingerprint()
        have = old.get('fingerprint') or {}
        if have != want:
            for field in set(have) | set(want):
                if have.get(field) != want.get(field):
                    mismatches[field] += 1
            continue
        if key in seen:
            duplicate_matches[key[1]] += 1
        seen.add(key)
        model = key[1]
        matches[model] += 1
        current_path = args.current_root / key[0] / model / 'results.json'
        current = read(current_path) if current_path.exists() else None
        if current and current.get('fingerprint') != want:
            print(f'Current fingerprint mismatch: {current_path}',
                  file=sys.stderr)
            continue
        existing = {(r.get('arm'), r.get('seed')) for r in
                    (current or {}).get('runs', []) if completed(r, cfg)}
        for run in old.get('runs', []):
            run_key = (run.get('arm'), run.get('seed'))
            if completed(run, cfg) and run_key not in existing:
                reusable[(model, run_key[0])] += 1
                existing.add(run_key)

    print(f'Old results files in matching 8x8 cell paths: {candidates}')
    print('Exact-fingerprint cells: ' +
          ', '.join(f'{m}={matches[m]}' for m in ('cats', 'dlinear')))
    print('Completed runs absent from current results: ' +
          (', '.join(f'{m}/{a}={n}' for (m, a), n in sorted(reusable.items()))
           or 'none'))
    if mismatches:
        print('Fingerprint mismatch fields: ' +
              ', '.join(f'{field}={n}' for field, n in
                        mismatches.most_common()))
    if duplicate_matches:
        print('Multiple matching old files for the same cell: ' +
              ', '.join(f'{m}={n}' for m, n in duplicate_matches.items()))
    if args.inspect_checkpoints:
        inspect_folders(args.old_root, args.current_root, expected, cell_rows)
    print('No files were changed.')


if __name__ == '__main__':
    main()
