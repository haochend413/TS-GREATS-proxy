"""Run the 7 × 7 CATS experiment measuring GREATS selection overlap."""

import argparse
from pathlib import Path

from mmdproxy.config import load_doc
from mmdproxy.experiment import sweep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path,
                        default=Path.home() / 'results' / 'cats_7x7_overlap_x40',
                        help='Root for per-cell results and overlap curves.')
    parser.add_argument('--dry-run', action='store_true',
                        help='List the train/validation pairs and run count.')
    args = parser.parse_args()

    config = Path(__file__).parent / 'configs' / 'cats_7x7_overlap_x40.json'
    experiment = load_doc(str(config))
    experiment['out_dir'] = str(args.out_dir.expanduser().resolve())
    sweep.run(experiment, stages=['train'], resume=True, dry_run=args.dry_run)


if __name__ == '__main__':
    main()
