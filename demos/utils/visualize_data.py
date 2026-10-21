"""Visualize a window of samples from any local_data CSV.

Usage examples:
    python visualize_data.py --dataset ETTh1
    python visualize_data.py --dataset electricity --channels 8 --start 500
    python visualize_data.py --dataset weather --length 336 --out weather.png
    python visualize_data.py --csv /path/to/custom.csv --channels 12
    python visualize_data.py --csv /Users/haochending/time-series-study/TSFM-Data-Mixture/demos/utils/dataset/m4-quarterly.csv --length 500 --start 500
"""

import argparse
import os
import sys
import random
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'local_data')

KNOWN_DATASETS = [
    'ETTh1', 'ETTh2', 'ETTm1', 'ETTm2',
    'weather', 'electricity', 'exchange_rate',
    'national_illness', 'traffic',
]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_csv(path: str):
    """Load CSV, parse date column, return (df_values, dates, col_names)."""
    df = pd.read_csv(path)
    date_col = df.columns[0]
    try:
        dates = pd.to_datetime(df[date_col])
    except Exception:
        dates = pd.RangeIndex(len(df))

    value_cols = [c for c in df.columns if c != date_col]
    values = df[value_cols].values.astype(float)
    return values, dates, value_cols


# ---------------------------------------------------------------------------
# Channel selection
# ---------------------------------------------------------------------------

def pick_channels(col_names: list, n_show: int, seed: int = 0):
    """Return indices of channels to display.

    Always includes OT (last column). Fills remaining slots with a random
    sample from the rest so the plot stays readable.
    """
    n_total = len(col_names)
    ot_idx  = n_total - 1   # OT is always the last column

    if n_total <= n_show:
        return list(range(n_total))

    other = list(range(n_total - 1))   # everything except OT
    rng   = random.Random(seed)
    chosen = rng.sample(other, min(n_show - 1, len(other)))
    chosen.sort()
    chosen.append(ot_idx)
    return chosen


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_window(
    values:    np.ndarray,
    dates,
    col_names: list,
    title:     str,
    channels:  int,
    start:     int,
    length:    int,
    seed:      int,
    out:       str | None,
):
    n_rows, n_cols_total = values.shape

    # Clamp window
    start  = max(0, min(start, n_rows - 1))
    length = min(length, n_rows - start)
    end    = start + length

    window_vals  = values[start:end]               # [T, C]
    window_dates = dates[start:end] if hasattr(dates, '__len__') else range(length)

    sel_idx  = pick_channels(col_names, channels, seed)
    n_panels = len(sel_idx)

    # Layout: at most 4 columns of sub-panels
    ncols_layout = min(4, n_panels)
    nrows_layout = (n_panels + ncols_layout - 1) // ncols_layout

    fig_w = 5 * ncols_layout
    fig_h = 2.5 * nrows_layout + 0.8   # extra for suptitle

    fig, axes = plt.subplots(
        nrows_layout, ncols_layout,
        figsize=(fig_w, fig_h),
        squeeze=False,
    )
    fig.suptitle(title, fontsize=13, fontweight='bold', y=1.0)

    use_dates = hasattr(window_dates, 'dtype') and np.issubdtype(
        window_dates.dtype, np.datetime64
    )

    for panel_i, col_i in enumerate(sel_idx):
        row = panel_i // ncols_layout
        col = panel_i %  ncols_layout
        ax  = axes[row][col]

        y    = window_vals[:, col_i]
        name = col_names[col_i]
        is_ot = (col_i == n_cols_total - 1)

        color = '#e05c5c' if is_ot else '#4c72b0'
        lw    = 1.6 if is_ot else 1.0

        if use_dates:
            ax.plot(window_dates.values, y, color=color, linewidth=lw)
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(
                ax.xaxis.get_major_locator()))
            plt.setp(ax.get_xticklabels(), rotation=30, ha='right', fontsize=7)
        else:
            ax.plot(y, color=color, linewidth=lw)
            ax.set_xlabel('timestep', fontsize=7)

        label = f'{name} (OT)' if is_ot else name
        ax.set_title(label, fontsize=8, pad=3)
        ax.tick_params(axis='both', labelsize=7)
        ax.grid(True, alpha=0.3, linewidth=0.5)
        ax.spines[['top', 'right']].set_visible(False)

        # Show channel index for anonymous numeric columns
        if name.isdigit() or name in [str(k) for k in range(n_cols_total)]:
            ax.set_title(f'ch {name}{"  (OT)" if is_ot else ""}', fontsize=8, pad=3)

    # Hide unused panels
    for panel_i in range(n_panels, nrows_layout * ncols_layout):
        row = panel_i // ncols_layout
        col = panel_i %  ncols_layout
        axes[row][col].set_visible(False)

    info = (
        f'{n_cols_total} channels total'
        + (f', showing {n_panels}' if n_panels < n_cols_total else '')
        + f'  |  timesteps {start}–{end-1}  ({length} steps)'
    )
    fig.text(0.5, -0.01, info, ha='center', fontsize=8, color='gray')

    plt.tight_layout()

    if out:
        plt.savefig(out, dpi=150, bbox_inches='tight')
        print(f'Saved to {out}')
    else:
        plt.show()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(description='Visualize a CSV sample window')

    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--dataset', choices=KNOWN_DATASETS,
                     help='Dataset name (loaded from local_data/)')
    src.add_argument('--csv', type=str,
                     help='Path to any CSV file')

    p.add_argument('--start',    type=int, default=0,
                   help='First timestep to show (default: 0)')
    p.add_argument('--length',   type=int, default=192,
                   help='Number of timesteps to show (default: 192)')
    p.add_argument('--channels', type=int, default=8,
                   help='Max channels to display; OT is always included (default: 8)')
    p.add_argument('--seed',     type=int, default=0,
                   help='Random seed for channel sampling (default: 0)')
    p.add_argument('--out',      type=str, default=None,
                   help='Save figure to this path instead of showing it')
    p.add_argument('--no-display', action='store_true',
                   help='Use non-interactive backend (for headless environments)')
    return p.parse_args()


def main():
    args = build_args()

    if args.no_display or not os.environ.get('DISPLAY') and sys.platform != 'darwin':
        matplotlib.use('Agg')

    if args.dataset:
        csv_path = os.path.join(DATA_DIR, f'{args.dataset}.csv')
        title    = args.dataset
    else:
        csv_path = args.csv
        title    = os.path.splitext(os.path.basename(csv_path))[0]

    if not os.path.exists(csv_path):
        sys.exit(f'File not found: {csv_path}')

    values, dates, col_names = load_csv(csv_path)
    n_rows, n_cols = values.shape
    print(f'{title}: {n_rows} timesteps × {n_cols} channels')

    plot_window(
        values    = values,
        dates     = dates,
        col_names = col_names,
        title     = f'{title}  —  sample window',
        channels  = args.channels,
        start     = args.start,
        length    = args.length,
        seed      = args.seed,
        out       = args.out,
    )


if __name__ == '__main__':
    main()
