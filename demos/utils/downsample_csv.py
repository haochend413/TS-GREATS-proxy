#!/usr/bin/env python3
"""Randomly downsample a CSV file to a given fraction of its rows.

The header row is always kept. Rows are sampled without replacement using
a fixed seed for reproducibility. The output file is written to the same
directory as the input with the rate and seed appended to the filename.

Usage:
    python downsample_csv.py --input electricity.csv --rate 0.1
    python downsample_csv.py --input ../local_data/weather.csv --rate 0.5 --seed 0
    python downsample_csv.py --input m4-monthly.csv --rate 0.2 --out /tmp/m4_small.csv
"""

import argparse
import os
import numpy as np
import pandas as pd


def downsample_csv(input_path: str, rate: float, seed: int, output_path: str | None = None) -> str:
    assert 0 < rate < 1, f"rate must be in (0, 1), got {rate}"

    df = pd.read_csv(input_path)
    n = len(df)
    k = max(1, round(rate * n))

    rng = np.random.default_rng(seed)
    indices = sorted(rng.choice(n, size=k, replace=False).tolist())
    out_df = df.iloc[indices].reset_index(drop=True)

    if output_path is None:
        stem, ext = os.path.splitext(input_path)
        pct = int(rate * 100)
        remainder = round((rate * 100) % 1 * 10)
        rate_tag = f"{pct}p{remainder}" if remainder else f"{pct}pct"
        output_path = f"{stem}_ds{rate_tag}_seed{seed}{ext}"

    if os.path.abspath(output_path) == os.path.abspath(input_path):
        raise ValueError("Output path must differ from input path.")

    out_df.to_csv(output_path, index=False)
    return output_path


def main():
    p = argparse.ArgumentParser(description='Randomly downsample a CSV by row fraction')
    p.add_argument('--input', required=True, help='Path to the input CSV file')
    p.add_argument('--rate',  type=float, required=True,
                   help='Fraction of rows to keep, e.g. 0.1 keeps 10%%')
    p.add_argument('--seed',  type=int, default=42, help='Random seed (default: 42)')
    p.add_argument('--out',   type=str, default=None,
                   help='Output path (default: auto-named next to the input file)')
    args = p.parse_args()

    input_path = os.path.abspath(args.input)
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    n_in = sum(1 for _ in open(input_path)) - 1  # fast row count without loading
    k = max(1, round(args.rate * n_in))

    out_path = downsample_csv(input_path, args.rate, args.seed, args.out)

    print(f"Input : {input_path}  ({n_in:,} rows)")
    print(f"Output: {out_path}  ({k:,} rows, {args.rate:.1%}, seed={args.seed})")


if __name__ == '__main__':
    main()
