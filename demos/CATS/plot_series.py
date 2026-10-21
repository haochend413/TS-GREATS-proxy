#!/usr/bin/env python3
"""Plot a dataset's full series for one or more channels, with the split borders.

Draws every timestep of the chosen channel(s) so the long-run trend is visible,
and shades the train / val / test spans using the *same* `resolve_split_borders`
the data provider uses — so what you see is exactly the geometry training runs
on, including any `--train_range` / `--val_range` / `--test_range` you pass.

Why the shading matters. A forecasting split is chronological, so the picture
answers questions a metric cannot: is the test span a regime the model has ever
seen? Does the level trend across the borders? Is the val span representative of
test, or is it sitting in a quiet stretch before a jump?

Two views of the same data
--------------------------
    raw       the series in its original units (default).
    --scaled  after the train-fitted StandardScaler — i.e. the units every loss
              in this project is computed in. Drift shows up here as val/test
              drifting off zero, which is invisible in the raw view when the
              absolute values are large.

    --stats   adds a second panel per channel with the rolling mean and rolling
              std. This separates the two kinds of drift: a moving rolling mean
              is level drift, a moving rolling std is volatility drift. The
              model's RevIN removes both per window (`model.py:63-65`), so a
              series can look wildly non-stationary here and still be easy —
              which is worth knowing before blaming distribution shift.

Channels can be given by index or by column name (`--channel OT`). For the
wide-format `m4-*` files, where each CSV row is its own series rather than a
channel, `--channel` selects the row.

Usage
-----
    python plot_series.py --data ETTh1 --dataset_path ../local_data --channel 0
    python plot_series.py --data ETTh1 --dataset_path ../local_data --channel OT --stats
    python plot_series.py --data ETTh1 --dataset_path ../local_data --channels 0 3 6 --scaled
    python plot_series.py --data weather --dataset_path ../local_data --channel 0 \
        --train_range 0 0.7 --val_range 0.7 0.85 --test_range 0.85 1.0
"""

import sys
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from data_provider.dataset import (
    _download_dataset, _WIDE_FORMAT_PREFIXES, resolve_split_borders,
    add_range_args, CACHE_DIR,
)

SPLIT_STYLE = {                     # span shading: (colour, label)
    'train': ('#4C72B0', 'train'),
    'val':   ('#DD8452', 'val'),
    'test':  ('#55A868', 'test'),
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_raw(args):
    """Return (dataframe, channel names, is_wide) without building a matrix yet.

    Names are column names for long-format files, and series ids for the
    wide-format `m4-*` files where each *row* is a series.
    """
    name = args.data[0] if isinstance(args.data, list) else args.data
    df = _download_dataset(name, args.cache_dir, args.dataset_path)
    wide = any(name.lower().startswith(p) for p in _WIDE_FORMAT_PREFIXES)
    if wide:
        return df, [str(v) for v in df.iloc[:, 0].tolist()], True
    date_col = 'date' if 'date' in df.columns else df.columns[0]
    return df, [c for c in df.columns if c != date_col], False


def build_matrix(df, names, idx, wide):
    """Values for the selected channels only, as [n, len(idx)], plus the x-axis.

    Wide-format files are stored transposed (one row per series) and NaN-padded
    to a common width, so a series has to be lifted out row-wise and trimmed —
    reading a column there would take one timestep across every series.
    """
    if wide:
        rows = []
        for i in idx:
            r = df.iloc[i, 1:].to_numpy(dtype=np.float64)
            rows.append(r[~np.isnan(r)])
        lens = {len(r) for r in rows}
        if len(lens) > 1:
            m = min(lens)
            print(f'  note: selected series have lengths {sorted(lens)}; '
                  f'trimming all to {m} so they share one time axis', flush=True)
            rows = [r[:m] for r in rows]
        return np.stack(rows, axis=1), None

    V = df[[names[i] for i in idx]].to_numpy(dtype=np.float64)
    date_col = 'date' if 'date' in df.columns else df.columns[0]
    try:
        x = pd.to_datetime(df[date_col])
        x = None if x.isna().any() else x
    except Exception:
        x = None
    return V, x


def pick_channels(spec, cols, wide):
    """Resolve --channel/--channels entries (index or name) to integer indices."""
    out = []
    for s in spec:
        if s in cols:
            out.append(cols.index(s))
            continue
        try:
            i = int(s)
        except ValueError:
            raise SystemExit(
                f'channel {s!r} is neither an index nor a known '
                f'{"series id" if wide else "column"}. Available: '
                + ', '.join(cols[:12]) + (' ...' if len(cols) > 12 else ''))
        if not 0 <= i < len(cols):
            raise SystemExit(f'channel index {i} out of range (0..{len(cols) - 1}).')
        out.append(i)
    return out


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def rolling(a, w):
    """Centred rolling mean and std, NaN-padded at the edges."""
    s = pd.Series(a)
    r = s.rolling(w, center=True, min_periods=max(2, w // 4))
    return r.mean().to_numpy(), r.std().to_numpy()


def draw_spans(ax, spans, xs, show_labels):
    """Shade the three target spans and mark their borders.

    Every x position is taken by *indexing* xs, never computed as a number.
    On a datetime axis a bare index is read as days-since-epoch, which silently
    stretches the axis by decades and squeezes the data into a sliver.
    """
    ymax = ax.get_ylim()[1]
    last = len(xs) - 1
    for key, (a, b) in spans.items():
        colour, label = SPLIT_STYLE[key]
        a, b = min(a, last), min(b, last)
        ax.axvspan(xs[a], xs[b], color=colour, alpha=0.10, lw=0, zorder=0)
        if show_labels:
            ax.text(xs[(a + b) // 2], ymax, f' {label} ',
                    ha='center', va='top', fontsize=9,
                    color=colour, fontweight='bold',
                    bbox=dict(fc='white', ec=colour, alpha=0.8, pad=1.5))
    for key in ('val', 'test'):
        ax.axvline(xs[min(spans[key][0], last)], color='0.35', ls='--', lw=1.0,
                   zorder=1)
    # Pin the view to the data so nothing an annotation does can widen it.
    ax.set_xlim(xs[0], xs[last])
    ax.margins(x=0)


def plot(args):
    df, cols, wide = load_raw(args)
    idx = pick_channels(args.channels or [args.channel], cols, wide)
    V, xdate = build_matrix(df, cols, idx, wide)
    n = len(V)

    # Same borders the data provider computes, so the picture matches training.
    b1s, b2s = resolve_split_borders(
        n, args.seq_len, args.pred_len,
        args.train_range, args.val_range, args.test_range,
        name=args.data[0], require_windows=not wide,
    )
    # Shade the *target* spans — the part each split actually owns. b1 reaches
    # seq_len earlier only to give the first window its input context.
    spans = {k: (b1s[i] + (args.seq_len if i else 0), b2s[i])
             for i, k in enumerate(('train', 'val', 'test'))}

    xs = xdate.to_numpy() if xdate is not None else np.arange(n)
    win = args.rolling or max(8, n // 200)

    rows = len(idx) * (2 if args.stats else 1)
    fig, axes = plt.subplots(rows, 1, figsize=(args.width, args.height * rows),
                             squeeze=False, sharex=True)
    axes = [a[0] for a in axes]

    print(f'{args.data[0]}: {n:,} timesteps, {len(cols)} '
          f'{"series" if wide else "channels"}', flush=True)
    for k, (a, b) in spans.items():
        print(f'  {k:<5} [{a:>7,},{b:>7,})  {b - a:>8,} steps', flush=True)

    for j, ci in enumerate(idx):
        y = V[:, j].astype(np.float64)      # V holds only the selected channels
        label = cols[ci]

        if args.scaled:
            tr = y[b1s[0]:b2s[0]]
            mu, sd = tr.mean(), tr.std()
            y = (y - mu) / (sd if sd > 0 else 1.0)

        ax = axes[j * (2 if args.stats else 1)]
        ax.plot(xs, y, lw=0.6, color='0.35', alpha=0.85, zorder=2)
        rm, rs = rolling(y, win)
        ax.plot(xs, rm, lw=1.8, color='#C44E52', zorder=3,
                label=f'rolling mean (w={win})')
        draw_spans(ax, spans, xs, show_labels=(j == 0))
        ax.set_ylabel(('scaled ' if args.scaled else '') + label, fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc='upper left')
        if args.scaled:
            ax.axhline(0, color='0.6', lw=0.8, ls=':', zorder=1)

        # per-split summary, printed alongside the picture
        for k, (a, b) in spans.items():
            seg = y[a:b]
            print(f'    {label:<10} {k:<5} mean={seg.mean():+9.3f}  '
                  f'std={seg.std():7.3f}  min={seg.min():+9.3f}  max={seg.max():+9.3f}',
                  flush=True)

        if args.stats:
            ax2 = axes[j * 2 + 1]
            ax2.plot(xs, rm, lw=1.4, color='#C44E52', label='rolling mean')
            ax2.plot(xs, rs, lw=1.4, color='#4C72B0', label='rolling std')
            draw_spans(ax2, spans, xs, show_labels=False)
            ax2.set_ylabel(f'{label} — rolling', fontsize=9)
            ax2.grid(alpha=0.25)
            ax2.legend(fontsize=8, loc='upper left')

    if xdate is not None:
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        fig.autofmt_xdate()
    axes[-1].set_xlabel('date' if xdate is not None else 'timestep', fontsize=10)

    fig.suptitle(
        f'{args.data[0]} — {"series" if wide else "channel"}'
        f'{"s" if len(idx) > 1 else ""} {", ".join(cols[i] for i in idx)}'
        f'{"  (train-scaled)" if args.scaled else ""}',
        fontsize=12, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.98])

    out = args.out or os.path.join(
        args.out_dir,
        f'series_{args.data[0]}_{"_".join(cols[i] for i in idx)}'
        f'{"_scaled" if args.scaled else ""}.png')
    os.makedirs(os.path.dirname(os.path.abspath(out)) or '.', exist_ok=True)
    plt.savefig(out, dpi=args.dpi, bbox_inches='tight')
    plt.close(fig)
    print(f'\nPlot saved -> {out}', flush=True)


def build_args():
    p = argparse.ArgumentParser(
        description='Plot a dataset channel over its full length, with split borders',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=str, nargs=1, default=['ETTh1'],
                   help='Dataset name (one).')
    p.add_argument('--dataset_path', type=str, default=None)
    p.add_argument('--cache_dir', type=str, default=CACHE_DIR)
    p.add_argument('--channel', type=str, default='0',
                   help='Channel index or column name (e.g. 0 or OT). For m4-* '
                        'files, the series row index.')
    p.add_argument('--channels', type=str, nargs='+', default=None,
                   help='Several channels, one panel each. Overrides --channel.')
    p.add_argument('--scaled', action='store_true',
                   help='Plot after the train-fitted StandardScaler — the units the '
                        'losses use. Drift appears as val/test leaving zero.')
    p.add_argument('--stats', action='store_true',
                   help='Add a rolling mean/std panel per channel: a moving mean is '
                        'level drift, a moving std is volatility drift.')
    p.add_argument('--rolling', type=int, default=None,
                   help='Rolling window in timesteps (default: series length / 200).')
    # split geometry — identical flags to the training scripts
    p.add_argument('--seq_len', type=int, default=96)
    p.add_argument('--pred_len', type=int, default=96)
    add_range_args(p)
    # output
    p.add_argument('--out', type=str, default=None, help='Output PNG path.')
    p.add_argument('--out_dir', type=str, default='./plots')
    p.add_argument('--width', type=float, default=15.0)
    p.add_argument('--height', type=float, default=3.6, help='Height per panel.')
    p.add_argument('--dpi', type=int, default=140)
    return p.parse_args()


if __name__ == '__main__':
    plot(build_args())
