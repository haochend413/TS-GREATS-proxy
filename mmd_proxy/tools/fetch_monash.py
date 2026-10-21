#!/usr/bin/env python3
"""Fetch Monash TSF datasets and write them as wide CSVs this package can read.

    https://huggingface.co/datasets/Monash-University/monash_tsf

Why a converter is needed
-------------------------
Monash ships `.tsf` files: a long-format archive of many series, each with its
own start timestamp, often of *different lengths*, sometimes with gaps. What
`mmdproxy.data.series` reads is the LTSF wide layout — one CSV, first column a
date, every other column a channel, all the same length — because a channel here
has to be indexable by block, and blocks only mean anything on a shared time
axis.

So the conversion is lossy by necessity, and the losses are the flags:

    --max_channels   keep the N longest series. A Monash file can hold 862 of
                     them; a 862-column CSV is unwieldy and no experiment here
                     reads more than a handful of channels.
    --min_length     drop series shorter than this. Every series is then
                     truncated to the shortest survivor, so one short series
                     would otherwise truncate the whole file.
    --fill           what to do with the missing values several of these
                     datasets carry. Interpolation is the default; `drop`
                     discards any series that has a gap at all.

The date index is rebuilt from each file's declared `@frequency` and the
earliest start timestamp among the kept series. Series that start later are left
aligned to that index by their own offset, so a channel is never silently
time-shifted against its neighbours.

Every output is named `monash_<key>.csv`, which keeps the namespace clear of the
CSVs already in `local_data` — `traffic` and `weather` exist in both collections
and are not the same data.

Usage
-----
    python tools/fetch_monash.py --list
    python tools/fetch_monash.py --all
    python tools/fetch_monash.py australian_electricity pedestrian_counts
    python tools/fetch_monash.py --all --out ../demos/local_data --max_channels 12

After fetching, a dataset is usable immediately — nothing registers it:

    "train": ["monash_pedestrian_counts", 3, "0:8"]

`--list` prints each one's length and channel count so a geometry can be checked
before it is used: a series needs `n_blocks * (seq_len + pred_len)` steps at
minimum, which at the defaults (10, 96, 96) is 1,920.
"""

import argparse
import io as _io
import os
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd

BASE = ('https://huggingface.co/datasets/Monash-University/monash_tsf/'
        'resolve/main/data')

# A curated subset: the files whose series are long enough to be cut into ten
# blocks at the default geometry, and which add something the LTSF collection
# does not already have. `channels` and `length` are what the archive holds
# before any truncation; the comment says what the data is, since "is this a
# sensible corpus to train on" is not answerable from a name.
CATALOG = {
    'australian_electricity': dict(
        file='australian_electricity_demand_dataset.zip',
        note='half-hourly electricity demand, 5 Australian states, ~230k steps'),
    'pedestrian_counts': dict(
        file='pedestrian_counts_dataset.zip',
        note='hourly pedestrian counts at 66 Melbourne sensors, ~96k steps'),
    'traffic_hourly': dict(
        file='traffic_hourly_dataset.zip',
        note='hourly road occupancy, 862 SF Bay Area sensors, 17.5k steps'),
    'solar_10_minutes': dict(
        file='solar_10_minutes_dataset.zip',
        note='10-minute solar power, 137 Alabama plants, 52.5k steps'),
    'oikolab_weather': dict(
        file='oikolab_weather_dataset.zip',
        note='hourly weather (8 variables incl. temperature, wind), ~100k steps'),
    'saugeen_river': dict(
        file='saugeenday_dataset.zip',
        note='daily Saugeen river flow, 1 series, 23.7k steps'),
    'us_births': dict(
        file='us_births_dataset.zip',
        note='daily US births, 1 series, 7.3k steps'),
    'sunspot': dict(
        file='sunspot_dataset_with_missing_values.zip',
        note='daily sunspot numbers, 1 series, 73.9k steps (has gaps)'),
    'wind_farms': dict(
        file='wind_farms_minutely_dataset_with_missing_values.zip',
        note='minutely wind power, 339 Australian farms, ~527k steps (has gaps)'),
    'kdd_cup_2018': dict(
        file='kdd_cup_2018_dataset_with_missing_values.zip',
        note='hourly air quality, 270 Beijing/London series, 10.9k steps (has gaps)'),
    'london_smart_meters': dict(
        file='london_smart_meters_dataset_with_missing_values.zip',
        note='half-hourly household electricity, 5560 meters (has gaps)'),
    'temperature_rain': dict(
        file='temperature_rain_dataset_with_missing_values.zip',
        note='daily temperature and rain forecasts, 32k series, 725 steps (short)'),
    'bitcoin': dict(
        file='bitcoin_dataset_with_missing_values.zip',
        note='daily bitcoin-related series, 18 series, 4.1k steps (has gaps)'),
    'solar_4_seconds': dict(
        file='solar_4_seconds_dataset.zip',
        note='4-second solar power, 1 series, 7.4M steps'),
    'wind_4_seconds': dict(
        file='wind_4_seconds_dataset.zip',
        note='4-second wind power, 1 series, 7.4M steps'),
}

# `@frequency` -> a pandas offset. Monash spells these as words.
FREQ = {
    '4_seconds': '4s', 'minutely': 'min', '10_minutes': '10min',
    'half_hourly': '30min', 'hourly': 'h', 'daily': 'D', 'weekly': 'W',
    'monthly': 'MS', 'quarterly': 'QS', 'yearly': 'YS',
}


# ---------------------------------------------------------------------------
# The .tsf format
# ---------------------------------------------------------------------------

def parse_tsf(text):
    """(rows, meta) from a Monash `.tsf` file.

    Header lines are `@attribute NAME TYPE`, `@frequency`, `@missing`, plus
    comments; after `@data` each line is the attribute values and the series,
    colon-separated, with the series last:

        T1:NSW:2002-01-01 00-00-00:5714.045,5360.189,...

    The number of leading fields is the number of declared attributes, which
    varies per file (this one carries an extra `state`), so the split is driven
    by the header rather than assumed.
    """
    attrs, meta, rows, in_data = [], {}, [], False
    for line in text.splitlines():
        if not line or line.startswith('#'):
            continue
        if not in_data and line.startswith('@'):
            tag, _, rest = line[1:].partition(' ')
            tag = tag.lower()
            if tag == 'attribute':
                parts = rest.split()
                attrs.append((parts[0], parts[1] if len(parts) > 1 else 'string'))
            elif tag == 'data':
                in_data = True
            else:
                meta[tag] = rest.strip()
            continue
        if not in_data:
            continue
        parts = line.split(':')
        if len(parts) < len(attrs) + 1:
            continue
        head, series = parts[:len(attrs)], parts[len(attrs)]
        row = {name: val for (name, _), val in zip(attrs, head)}
        vals = np.array([np.nan if v in ('?', '') else float(v)
                         for v in series.split(',')], dtype=np.float64)
        row['_values'] = vals
        rows.append(row)
    meta['_attrs'] = [a for a, _ in attrs]
    return rows, meta


def _start_of(row):
    """The series' start timestamp, whatever the file called that attribute."""
    for key in ('start_timestamp', 'start_time', 'timestamp'):
        if key in row:
            try:
                return pd.Timestamp(str(row[key]).replace('-', ':', 0)
                                    .replace(' 00-00-00', ' 00:00:00')
                                    .replace('-00-00', ':00:00'))
            except Exception:
                try:
                    return pd.to_datetime(row[key], format='%Y-%m-%d %H-%M-%S')
                except Exception:
                    return None
    return None


def _name_of(row, i):
    for key in ('series_name', 'series_id', 'name'):
        if key in row:
            return str(row[key])
    return f's{i}'


# ---------------------------------------------------------------------------
# Wide conversion
# ---------------------------------------------------------------------------

def to_wide(rows, meta, max_channels=16, min_length=1920, fill='interpolate'):
    """A wide [T, C] frame with a `date` column, from the parsed series."""
    freq = FREQ.get(str(meta.get('frequency', '')).strip().lower())
    if freq is None:
        raise SystemExit(f'unknown @frequency {meta.get("frequency")!r}; '
                         f'known: {sorted(FREQ)}')

    kept = []
    for i, r in enumerate(rows):
        v = r['_values']
        if len(v) < min_length:
            continue
        if fill == 'drop' and not np.isfinite(v).all():
            continue
        kept.append((len(v), i, r))
    if not kept:
        raise SystemExit(
            f'no series of at least {min_length} steps'
            + (' with no gaps' if fill == 'drop' else '')
            + f' (longest is {max(len(r["_values"]) for r in rows):,}). '
              'Lower --min_length, or pick another dataset.')

    # Longest first, then back to file order so the columns read predictably.
    kept.sort(key=lambda x: -x[0])
    kept = sorted(kept[:max_channels], key=lambda x: x[1])

    starts = [_start_of(r) for _, _, r in kept]
    if any(s is None for s in starts):
        starts = [pd.Timestamp('2000-01-01')] * len(kept)
    t0 = min(starts)
    # Each series is placed at its own offset from the shared origin, so a
    # channel that begins later sits at the right place on the axis rather than
    # being silently shifted to the front. Counted by stepping the index rather
    # than by dividing durations: `MS` / `QS` / `YS` are not fixed-length, and
    # `pd.Timedelta` rejects a bare unit like `D` outright.
    offsets = [max(0, len(pd.date_range(t0, s, freq=freq)) - 1) if s > t0 else 0
               for s in starts]
    total = max(o + len(r['_values']) for o, (_, _, r) in zip(offsets, kept))

    data, names = {}, []
    for off, (_, _, r) in zip(offsets, kept):
        col = np.full(total, np.nan)
        v = r['_values']
        col[off:off + len(v)] = v
        name = _name_of(r, len(names))
        while name in data:
            name += '_'
        data[name] = col
        names.append(name)

    df = pd.DataFrame(data)
    if fill == 'interpolate':
        df = df.interpolate(limit_direction='both')
    df = df.dropna(how='any').reset_index(drop=True)
    if len(df) < min_length:
        raise SystemExit(
            f'only {len(df)} steps survive once the {len(names)} kept channels '
            'are aligned to a common index — their coverage barely overlaps. '
            'Try --max_channels 1, or another dataset.')
    df.insert(0, 'date', pd.date_range(t0, periods=len(df), freq=freq))
    return df


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def download(key, cache_dir):
    entry = CATALOG[key]
    os.makedirs(cache_dir, exist_ok=True)
    zpath = os.path.join(cache_dir, entry['file'])
    if not os.path.exists(zpath):
        url = f'{BASE}/{entry["file"]}'
        print(f'  downloading {url}', flush=True)
        urllib.request.urlretrieve(url, zpath)
    with zipfile.ZipFile(zpath) as z:
        name = next(n for n in z.namelist() if n.endswith('.tsf'))
        with z.open(name) as f:
            return f.read().decode('utf-8', errors='replace')


def fetch(key, out_dir, cache_dir, max_channels, min_length, fill,
          overwrite=False):
    dest = os.path.join(out_dir, f'monash_{key}.csv')
    if os.path.exists(dest) and not overwrite:
        print(f'  {os.path.basename(dest)} exists — skipped (--overwrite to redo)',
              flush=True)
        return dest
    rows, meta = parse_tsf(download(key, cache_dir))
    df = to_wide(rows, meta, max_channels, min_length, fill)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(dest, index=False)
    cols = list(df.columns)[1:]
    print(f'  -> {os.path.basename(dest)}   {len(df):,} steps x {len(cols)} '
          f'channels   freq {meta.get("frequency")}   '
          f'blocks of {len(df) // 10:,}', flush=True)
    print(f'     channels: {", ".join(cols[:8])}'
          + (f' … (+{len(cols) - 8})' if len(cols) > 8 else ''), flush=True)
    return dest


def build_args():
    p = argparse.ArgumentParser(
        description=__doc__.split('\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('keys', nargs='*', help=f'which to fetch; {sorted(CATALOG)}')
    p.add_argument('--all', action='store_true')
    p.add_argument('--list', action='store_true',
                   help='Print the catalogue, or — for what is already fetched — '
                        'each CSV\'s real length and channel count.')
    p.add_argument('--out', type=str,
                   default=os.path.join(os.path.dirname(os.path.dirname(
                       os.path.abspath(__file__))), '..', 'demos', 'local_data'),
                   help='Where the CSVs go. Default: demos/local_data, which is '
                        'what the shipped configs point data.path at.')
    p.add_argument('--cache_dir', type=str,
                   default=os.path.expanduser('~/.cache/monash_tsf'),
                   help='Where the downloaded archives are kept, so a re-run with '
                        'different --max_channels does not re-download.')
    p.add_argument('--max_channels', type=int, default=16,
                   help='Keep the N longest series as channels (default 16).')
    p.add_argument('--min_length', type=int, default=1920,
                   help='Drop series shorter than this. 1920 = n_blocks 10 x '
                        '(seq_len 96 + pred_len 96), the minimum the default '
                        'geometry can cut into ten blocks.')
    p.add_argument('--fill', type=str, default='interpolate',
                   choices=['interpolate', 'drop'],
                   help='Missing values: interpolate them, or drop any series '
                        'that has one.')
    p.add_argument('--overwrite', action='store_true')
    return p.parse_args()


def main():
    args = build_args()
    out = os.path.abspath(args.out)

    if args.list:
        print(f'{"key":<26}{"on disk":>26}   note')
        for k, v in CATALOG.items():
            p = os.path.join(out, f'monash_{k}.csv')
            state = '-'
            if os.path.exists(p):
                df = pd.read_csv(p, nrows=0)
                n = sum(1 for _ in open(p)) - 1
                state = f'{n:,} x {len(df.columns) - 1}ch'
            print(f'{k:<26}{state:>26}   {v["note"]}')
        print(f'\nout: {out}')
        print('a series needs n_blocks * (seq_len + pred_len) steps — '
              '1,920 at the defaults')
        return

    keys = list(CATALOG) if args.all else args.keys
    if not keys:
        raise SystemExit('name at least one dataset, or pass --all / --list')
    unknown = [k for k in keys if k not in CATALOG]
    if unknown:
        raise SystemExit(f'unknown: {unknown}\nhave: {sorted(CATALOG)}')

    print(f'out: {out}\n', flush=True)
    done, failed = [], []
    for k in keys:
        print(f'{k}', flush=True)
        try:
            done.append(fetch(k, out, args.cache_dir, args.max_channels,
                              args.min_length, args.fill, args.overwrite))
        except (SystemExit, Exception) as e:   # one bad archive must not stop the rest
            print(f'  FAILED: {e}', flush=True)
            failed.append((k, str(e)))
    print(f'\n{len(done)} written, {len(failed)} failed', flush=True)
    for k, why in failed:
        print(f'  {k}: {why.splitlines()[0]}', flush=True)
    if done:
        print('\nUse one as: "train": ["monash_<key>", <channel>, "0:8"]',
              flush=True)


if __name__ == '__main__':
    main()
