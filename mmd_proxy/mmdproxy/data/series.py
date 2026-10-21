"""Loading one channel of one dataset, cut into blocks and standardised.

A dataset here is a CSV whose first column is a date and whose remaining columns
are channels — the LTSF / Time-Series-Library layout. Point `--data_path` at a
directory of them, or leave it unset and they are downloaded and cached.

Adding a data source means adding a CSV to that directory; nothing in this
package knows the names of any particular dataset.
"""

import os
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

CACHE_DIR = os.path.expanduser('~/.cache/tsfm_data')


def load_frame(name, data_path=None, cache_dir=CACHE_DIR):
    """The raw dataframe for `name`, from a local directory or the cache."""
    if data_path is not None:
        csv_path = os.path.join(data_path, f'{name}.csv')
        if not os.path.exists(csv_path):
            have = sorted(f[:-4] for f in os.listdir(data_path)
                          if f.endswith('.csv')) if os.path.isdir(data_path) else []
            raise SystemExit(f'{name}.csv not found in {data_path}'
                             + (f'; have {have}' if have else ''))
        return pd.read_csv(csv_path)

    os.makedirs(cache_dir, exist_ok=True)
    csv_path = os.path.join(cache_dir, f'{name}.csv')
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    print(f'Downloading {name} from thuml/Time-Series-Library ...', flush=True)
    from datasets import load_dataset
    df = load_dataset('thuml/Time-Series-Library',
                      data_files=f'{name}.csv', split='train').to_pandas()
    df.to_csv(csv_path, index=False)
    print(f'Cached to {csv_path}', flush=True)
    return df


def time_features(dates):
    """month, day, weekday, hour, each normalised to [-0.5, 0.5]."""
    return np.column_stack([
        (dates.month - 1) / 11.0 - 0.5,
        (dates.day - 1) / 30.0 - 0.5,
        dates.dayofweek / 6.0 - 0.5,
        dates.hour / 23.0 - 0.5,
    ]).astype(np.float32)


def resolve_channel(channel, cols):
    """A channel given as an index or as a column name -> the column name."""
    # CSV headers are always strings and some datasets use numeric headers
    # (for example, a single column literally named ``"6"``).  Prefer an
    # exact header match before interpreting numeric text as a positional
    # index.  Positional numeric strings remain supported when no such header
    # exists, which preserves selectors such as ``ETTh1:6``.
    if isinstance(channel, str):
        if channel in cols:
            return channel
        if not channel.lstrip('-').isdigit():
            raise SystemExit(f'channel {channel!r} is not a column; have {cols}')
    i = int(channel)
    if not 0 <= i < len(cols):
        raise SystemExit(f'channel {i} out of range for {len(cols)} columns {cols}')
    return cols[i]


def block_geometry(n, n_blocks=10):
    """`n_blocks` equal chronological spans, the last absorbing the remainder.

    Block length is `n // n_blocks` and the final block is that plus at most
    `n_blocks - 1` leftover steps, so "cut into ten equal pieces, test on the
    last" is exact rather than approximate.
    """
    if n_blocks < 3:
        raise SystemExit(f'n_blocks must be >= 3, got {n_blocks}')
    blk = n // n_blocks
    if blk <= 0:
        raise SystemExit(f'a series of length {n} is too short for {n_blocks} blocks')
    blocks = [(i * blk, (i + 1) * blk) for i in range(n_blocks - 1)]
    return blocks + [((n_blocks - 1) * blk, n)]


def _date_column(df):
    """(the date column or None, its parsed DatetimeIndex or None).

    Only a column that really is a date is treated as one. Taking column 0 on
    faith — which is what the convention "first column is the date" invites —
    silently eats a data column in any CSV that has no date at all: pandas will
    happily read a float column as nanoseconds since the epoch, so `SWaT.csv`
    loses `FIT101` and every channel index after it shifts by one, with nothing
    anywhere to say so.

    So: the column named `date`, or a *non-numeric* first column that parses to
    datetimes. Anything else means the file has no date axis, every column is a
    channel, and the time features fall back to zeros.
    """
    if 'date' in df.columns:
        col = 'date'
    else:
        col = df.columns[0]
        if pd.api.types.is_numeric_dtype(df[col]):
            return None, None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            dates = pd.DatetimeIndex(pd.to_datetime(df[col]))
    except Exception:
        return (col, None) if col == 'date' else (None, None)
    return col, dates


def load_series(data, channel, data_path=None, cache_dir=CACHE_DIR,
                n_blocks=10, exclude=(), scale=True):
    """One channel, cut into blocks and standardised on the un-evaluated region.

    `exclude` are the block indices this series is *evaluated* on — its val and
    test blocks. They are held out of the scaler fit, so nothing about the blocks
    being scored informs the units the losses are measured in.

    When `exclude` covers the whole series the scaler falls back to fitting on
    all of it and `scaler_on_all` says so. That case is a series that is only
    ever evaluated on, never trained on; `Bundle` refuses the combination if that
    stops being true.
    """
    df = load_frame(data, data_path, cache_dir)
    date_col, dates = _date_column(df)
    cols = [c for c in df.columns if c != date_col]
    if not cols:
        raise SystemExit(f'{data}: no data columns besides {date_col!r}')
    col = resolve_channel(channel, cols)
    raw = df[[col]].values.astype(np.float64)
    n = len(raw)
    blocks = block_geometry(n, n_blocks)

    fit_idx = [i for i in range(len(blocks)) if i not in set(exclude)]
    on_all = not fit_idx
    if on_all:
        fit_idx = list(range(len(blocks)))
    if scale:
        fit_on = np.concatenate([raw[a:b] for a, b in (blocks[i] for i in fit_idx)])
        scaler = StandardScaler().fit(fit_on)
        values = scaler.transform(raw)
    else:
        scaler, values = None, raw.copy()

    stamps = (time_features(dates) if dates is not None and len(dates) == n
              else np.zeros((n, 4), dtype=np.float32))
    return dict(name=data, channel=str(channel), col=col, n=n, blocks=blocks,
                excluded=sorted(set(exclude)), scaler_blocks=fit_idx,
                scaler_on_all=on_all, values=values.astype(np.float32),
                raw=raw, dates=dates, stamps=stamps, scaler=scaler)
