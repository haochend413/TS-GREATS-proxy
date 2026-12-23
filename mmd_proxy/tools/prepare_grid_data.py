#!/usr/bin/env python3
"""Stage 1: freeze grid datasets, then draw their gaps to the fixed test."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mmdproxy.config import load_doc
from mmdproxy.data.generation import prepare_grid


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--data-path', type=Path)
    p.add_argument('--no-gaps', action='store_true', help='Save datasets without running the gap diagnostic')
    p.add_argument('--device', default='auto', help='Device for blockwise gap calculation')
    args = p.parse_args()
    doc = load_doc(str(args.config))
    if args.data_path:
        doc.setdefault('data', {})['path'] = str(args.data_path.resolve())
    manifest = prepare_grid(doc, args.output)
    print(f'Data ready: {args.output.resolve()}\nDataset ID: {manifest["dataset_id"]}', flush=True)
    if not args.no_gaps:
        subprocess.run([sys.executable, str(ROOT/'tools'/'plot_gaps_to_test.py'),
                        '--config', str(args.output.resolve()/'experiment.json'),
                        '--exact', '--compact', '--device', args.device,
                        '--output', str(args.output.resolve()/'gaps_to_test.png')], check=True)


if __name__ == '__main__':
    main()
