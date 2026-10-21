import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Subset
from sklearn.preprocessing import StandardScaler

LOCAL_DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "local_data"
)

CACHE_DIR = os.path.expanduser("~/.cache/tsfm_data")

# Chronological split fractions, applied uniformly to every dataset:
# the oldest 80% of timesteps is train, the next 10% val, the newest 10% test.
TRAIN_FRAC = 0.8
VAL_FRAC = 0.1

# Optional explicit spans, overriding the fractions above. Each is (start, end)
# over the *target* timeline; values <= 1.0 are read as fractions of the series,
# so (0.0, 0.8) and (0, 13936) mean the same thing on a 17,420-row file.
# Leave as None to use TRAIN_FRAC / VAL_FRAC. Set all three or none.
#
# The training scripts expose these as --train_range / --val_range / --test_range
# (see add_range_args); a value passed there wins over the macro.
TRAIN_RANGE = None      # e.g. (0, 13936)  or  (0.0, 0.8)
VAL_RANGE = None
TEST_RANGE = None


def _as_span(rng, n):
    """(start, end) in timesteps; both values <= 1.0 are read as fractions of n."""
    if rng is None:
        return None
    a, b = rng
    if float(a) <= 1.0 and float(b) <= 1.0:
        return int(round(float(a) * n)), int(round(float(b) * n))
    return int(a), int(b)


def resolve_split_borders(n, seq_len, pred_len,
                          train_range=None, val_range=None, test_range=None,
                          name="", require_windows=True):
    """Borders (b1s, b2s) for train / val / test.

    Each split owns a *target* span [start, end). `b1` reaches `seq_len` steps
    earlier so the span's first window has a full input context — that history is
    read-only, and without it the first seq_len steps of every span would never
    be predicted by anyone.

    Ranges come from the arguments, else the module macros, else TRAIN_FRAC /
    VAL_FRAC. The chronological contract train < val < test is enforced: spans
    that overlap would put one window in two roles, and out-of-order spans mean
    the "train is the past" assumption no longer holds.
    """
    spans = [
        _as_span(train_range if train_range is not None else TRAIN_RANGE, n),
        _as_span(val_range if val_range is not None else VAL_RANGE, n),
        _as_span(test_range if test_range is not None else TEST_RANGE, n),
    ]
    given = [s for s in spans if s is not None]

    if not given:
        n_train, n_val = int(n * TRAIN_FRAC), int(n * VAL_FRAC)
        spans = [(0, n_train), (n_train, n_train + n_val), (n_train + n_val, n)]
    elif len(given) != 3:
        raise ValueError(
            f"{name}: give all three of train/val/test range, or none — a custom "
            "span mixed with a default one splits the series under two conventions."
        )

    need = seq_len + pred_len
    labels = ("train", "val", "test")
    for lab, (a, b) in zip(labels, spans):
        if a >= b:
            raise ValueError(f"{name}: {lab} span start ({a}) must be < end ({b}).")
        if a < 0 or b > n:
            raise ValueError(
                f"{name}: {lab} span [{a},{b}) is outside the series [0,{n})."
            )
        # For one long series a too-short span is certainly a mistake. For the
        # per-series wide format it is routine — a short series can still supply
        # train windows while being too short for a val window — so the caller
        # passes require_windows=False and simply gets an empty segment there.
        if require_windows and b - a < need:
            raise ValueError(
                f"{name}: {lab} span [{a},{b}) is {b - a} steps but a window needs "
                f"seq_len+pred_len = {need}; it would contain zero windows."
            )
    if spans[0][1] > spans[1][0]:
        raise ValueError(
            f"{name}: train ends at {spans[0][1]} but val starts at {spans[1][0]} — "
            "train must come before val."
        )
    if spans[1][1] > spans[2][0]:
        raise ValueError(
            f"{name}: val ends at {spans[1][1]} but test starts at {spans[2][0]} — "
            "val must come before test."
        )

    b1s = [max(0, a - seq_len) for a, _ in spans]
    b2s = [b for _, b in spans]
    return b1s, b2s


def add_range_args(p):
    """Attach --train_range / --val_range / --test_range to an argparse parser.

    One call per training script keeps the flags and their help text identical
    everywhere. Omitting them keeps the default 0.8 / 0.1 / 0.1 split.
    """
    g = p.add_argument_group("split ranges (default: 0.8 / 0.1 / 0.1 chronological)")
    g.add_argument(
        "--train_range", type=float, nargs=2, default=None, metavar=("START", "END"),
        help="Train span, as raw timestep indices or as fractions of the series "
             "when both values are <= 1.0 (e.g. 0 0.8). Give all three ranges "
             "together or none. Spans must satisfy train < val < test.",
    )
    g.add_argument("--val_range", type=float, nargs=2, default=None,
                   metavar=("START", "END"), help="Validation span; see --train_range.")
    g.add_argument("--test_range", type=float, nargs=2, default=None,
                   metavar=("START", "END"), help="Test span; see --train_range.")
    return p


def add_loader_args(p):
    """Attach --no_shuffle. Kept separate from the range flags: one describes
    which data exists, the other the order it is consumed in."""
    p.add_argument(
        "--no_shuffle", action="store_true",
        help="Feed training batches in chronological order instead of shuffling. "
             "Consecutive batches are then adjacent in time, so the model sees the "
             "series as it unfolds — useful for watching how training data order "
             "interacts with drift, but note that it also correlates the gradients "
             "within an epoch and is not the standard training setup.",
    )
    return p


def _range_kwargs(args):
    """Pull the three range flags off an args namespace, tolerating their absence."""
    return dict(
        train_range=getattr(args, "train_range", None),
        val_range=getattr(args, "val_range", None),
        test_range=getattr(args, "test_range", None),
    )


def _download_dataset(
    name: str, cache_dir: str = CACHE_DIR, dataset_path: str = None
) -> pd.DataFrame:
    """Load a dataset CSV.

    If dataset_path is provided, load directly from {dataset_path}/{name}.csv.
    Otherwise download from thuml/Time-Series-Library and cache locally.
    """
    if dataset_path is not None:
        csv_path = os.path.join(dataset_path, f"{name}.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"{name}.csv not found in {dataset_path}")
        return pd.read_csv(csv_path)

    os.makedirs(cache_dir, exist_ok=True)
    csv_path = os.path.join(cache_dir, f"{name}.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    print(f"Downloading {name} from thuml/Time-Series-Library ...")
    from datasets import load_dataset

    ds = load_dataset(
        "thuml/Time-Series-Library",
        data_files=f"{name}.csv",
        split="train",
    )
    df = ds.to_pandas()
    df.to_csv(csv_path, index=False)
    print(f"Cached to {csv_path}")
    return df


def _time_features(dates: pd.DatetimeIndex) -> np.ndarray:
    """4-dimensional time features normalized to [-0.5, 0.5]: month, day, weekday, hour."""
    return np.column_stack(
        [
            (dates.month - 1) / 11.0 - 0.5,
            (dates.day - 1) / 30.0 - 0.5,
            dates.dayofweek / 6.0 - 0.5,
            dates.hour / 23.0 - 0.5,
        ]
    ).astype(np.float32)


class TSFMDataset(Dataset):
    """Unified sliding-window dataset for all TSFM demo models.

    Loads data from thuml/Time-Series-Library, applies standard LTSF-Linear
    train/val/test splits, fits a StandardScaler on the train split, and
    returns (seq_x, seq_y, seq_x_mark, seq_y_mark) tuples.
    """

    def __init__(
        self,
        name: str,
        flag: str,
        seq_len: int,
        label_len: int,
        pred_len: int,
        features: str = "M",
        target: str = "OT",
        scale: bool = True,
        cache_dir: str = CACHE_DIR,
        dataset_path: str = None,
        train_range=None,
        val_range=None,
        test_range=None,
        require_windows=True,
    ):
        assert flag in (
            "train",
            "val",
            "test",
        ), f"flag must be train/val/test, got {flag!r}"
        assert features in ("M", "S", "MS")

        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len
        self.features = features
        self.target = target
        self.scale = scale

        df = _download_dataset(name, cache_dir, dataset_path)

        # Identify date column (first column)
        date_col = "date" if "date" in df.columns else df.columns[0]
        try:
            df[date_col] = pd.to_datetime(df[date_col])
        except Exception:
            df[date_col] = pd.RangeIndex(len(df))

        # Select feature columns
        all_data_cols = [c for c in df.columns if c != date_col]
        if features in ("M", "MS"):
            data_cols = all_data_cols
        else:  # 'S'
            data_cols = [target] if target in df.columns else [all_data_cols[-1]]

        data_values = df[data_cols].values.astype(np.float32)
        dates = df[date_col].values

        n = len(data_values)

        # Chronological split, same rule for every dataset: the explicit spans if
        # any were given, otherwise TRAIN_FRAC / VAL_FRAC of the series.
        b1s, b2s = resolve_split_borders(
            n, seq_len, pred_len, train_range, val_range, test_range, name=name,
            require_windows=require_windows,
        )

        split_idx = {"train": 0, "val": 1, "test": 2}[flag]
        b1, b2 = b1s[split_idx], b2s[split_idx]

        # Fit scaler on train split only
        train_data = data_values[b1s[0] : b2s[0]]
        if scale:
            self.scaler = StandardScaler()
            self.scaler.fit(train_data)
            data_values = self.scaler.transform(data_values)
        else:
            self.scaler = None

        self.data_x = data_values[b1:b2]
        # For MS, predict only the target column # ?
        if features == "MS":
            target_idx = data_cols.index(target) if target in data_cols else -1
            self.data_y = data_values[b1:b2, target_idx : target_idx + 1]
        else:
            self.data_y = data_values[b1:b2]

        date_idx = pd.DatetimeIndex(dates[b1:b2])
        self.data_stamp = _time_features(date_idx)  # [T, 4]
        self.enc_in = self.data_x.shape[1]

    def __len__(self) -> int:
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def __getitem__(self, index: int):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return (
            torch.tensor(seq_x, dtype=torch.float32),
            torch.tensor(seq_y, dtype=torch.float32),
            torch.tensor(seq_x_mark, dtype=torch.float32),
            torch.tensor(seq_y_mark, dtype=torch.float32),
        )

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        if self.scaler is not None:
            return self.scaler.inverse_transform(data)
        return data


def data_provider(args, flag: str):
    """Return (TSFMDataset, DataLoader) for the requested split.

    args.data may be a str or a list of str. If a list, returns a MultiTSFMDataset.
    """
    names = args.data if isinstance(args.data, list) else [args.data]
    if getattr(args, "channels", None) is not None:
        raise ValueError(
            "--channels selects among the per-channel samples produced by "
            "--univariate, so it needs --univariate as well. For a single column "
            "of a multivariate dataset use --features S --target <column> instead."
        )
    ds_kwargs = dict(
        flag=flag,
        seq_len=args.seq_len,
        label_len=args.label_len,
        pred_len=args.pred_len,
        features=getattr(args, "features", "M"),
        target=getattr(args, "target", "OT"),
        scale=getattr(args, "scale", True),
        cache_dir=getattr(args, "cache_dir", CACHE_DIR),
        dataset_path=getattr(args, "dataset_path", None),
        **_range_kwargs(args),
    )
    if len(names) == 1:
        dataset = TSFMDataset(name=names[0], **ds_kwargs)
    else:
        dataset = MultiTSFMDataset(names=names, **ds_kwargs)
    # Chronological order is the default only when asked for: sequential
    # batches mean each step sees data adjacent in time to the last, which
    # changes the optimisation problem, not just the sample order.
    shuffle = (flag == "train") and not getattr(args, "no_shuffle", False)
    drop_last = flag == "train"
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=getattr(args, "num_workers", 0),
        drop_last=drop_last,
    )
    return dataset, loader


class MultiTSFMDataset(ConcatDataset):
    """ConcatDataset over multiple named TSFMDatasets, exposing enc_in."""

    def __init__(
        self,
        names: list,
        flag: str,
        seq_len: int,
        label_len: int,
        pred_len: int,
        features: str = "M",
        target: str = "OT",
        scale: bool = True,
        cache_dir: str = CACHE_DIR,
        dataset_path: str = None,
        train_range=None,
        val_range=None,
        test_range=None,
    ):
        # Fractional ranges apply per dataset, so mixed-length series each get
        # the same proportional split; absolute indices apply to all of them
        # alike and will raise for any series shorter than the span.
        datasets = [
            TSFMDataset(
                name=n,
                flag=flag,
                seq_len=seq_len,
                label_len=label_len,
                pred_len=pred_len,
                features=features,
                target=target,
                scale=scale,
                cache_dir=cache_dir,
                dataset_path=dataset_path,
                train_range=train_range,
                val_range=val_range,
                test_range=test_range,
            )
            for n in names
        ]
        enc_ins = [d.enc_in for d in datasets]
        if len(set(enc_ins)) != 1:
            raise ValueError(
                f"All datasets must have the same enc_in; got {dict(zip(names, enc_ins))}"
            )
        super().__init__(datasets)
        self.enc_in = enc_ins[0]


def multi_data_provider(args, flag: str, data_attr: str = "data"):
    """Like data_provider but always reads args.<data_attr> as a list of names."""
    names = getattr(args, data_attr)
    if isinstance(names, str):
        names = [names]
    tmp = __import__("argparse").Namespace(**vars(args))
    tmp.data = names
    return data_provider(tmp, flag)


class UnivariateTSFMDataset(Dataset):
    """Expand a TSFMDataset (or MultiTSFMDataset) so each channel becomes
    an independent sample with shape [T, 1].

    This makes all datasets compatible regardless of their original channel
    count: the model is always built with enc_in=1, and a C-channel dataset
    of N windows becomes N*C independent univariate samples.

    `channels` keeps only those source channels (by index). Selecting here
    rather than by wrapping the result in a Subset matters: the selection then
    travels with the dataset, so every consumer — including `val.py`, which
    builds its data straight from the providers — sees the same channels the
    training run used. It also composes with --downsample / --random, which the
    Subset-wrapping approach could not.

    Indices out of range for a given dataset are dropped rather than raising, so
    a mixed run like `--data ETTh1 electricity --channels 0 3` keeps channels
    0 and 3 of each dataset that has them; it raises only when a dataset ends up
    with no channels at all.
    """

    def __init__(self, base: Dataset, channels=None):
        self.base = base
        self.C = base.enc_in
        self.N = len(base)
        self.enc_in = 1

        if channels is None:
            self.channels = list(range(self.C))
        else:
            self.channels = sorted({int(c) for c in channels if 0 <= int(c) < self.C})
            if not self.channels:
                raise ValueError(
                    f"--channels {list(channels)}: none are valid for a dataset with "
                    f"C={self.C} channels (valid range 0..{self.C - 1})."
                )
        self.n_channels = len(self.channels)

    def __len__(self) -> int:
        return self.N * self.n_channels

    def __getitem__(self, idx: int):
        window_idx = idx // self.n_channels
        channel_idx = self.channels[idx % self.n_channels]
        seq_x, seq_y, seq_x_mark, seq_y_mark = self.base[window_idx]
        return (
            seq_x[:, channel_idx : channel_idx + 1],
            seq_y[:, channel_idx : channel_idx + 1],
            seq_x_mark,
            seq_y_mark,
        )


_WIDE_FORMAT_PREFIXES = ("m4-",)


class WideFormatTSFMDataset(Dataset):
    """Wide-format dataset where each CSV row is an independent time series.

    Designed for M4-style files: first column = series ID, remaining columns
    = time-step values (NaN-padded to align rows of different lengths).

    Always enc_in=1. The chronological split is applied *per series*, so series
    of different lengths each get the same proportional split. Fractional ranges
    are the natural choice here; absolute indices are applied to every series
    alike, and any series too short for them is skipped along with the ones too
    short to hold a single window.
    """

    def __init__(
        self,
        name: str,
        flag: str,
        seq_len: int,
        label_len: int,
        pred_len: int,
        features: str = "M",
        target: str = "OT",
        scale: bool = True,
        cache_dir: str = CACHE_DIR,
        dataset_path: str = None,
        train_range=None,
        val_range=None,
        test_range=None,
    ):
        assert flag in ("train", "val", "test")
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len
        self.enc_in = 1

        df = _download_dataset(name, cache_dir, dataset_path)
        raw = df.iloc[:, 1:].values.astype(np.float32)  # skip ID column

        window_len = seq_len + pred_len
        windows = []

        split_idx = {"train": 0, "val": 1, "test": 2}[flag]
        for row in raw:
            series = row[~np.isnan(row)]
            n = len(series)
            if n < window_len:
                continue

            # Same rule as the long-format path, resolved per series so a
            # fractional range gives every series the same proportional split.
            # require_windows=False: a series too short for one split still
            # contributes to the others, which is the pre-existing behaviour.
            b1s, b2s = resolve_split_borders(
                n, seq_len, pred_len, train_range, val_range, test_range,
                name=name, require_windows=False,
            )

            if scale:
                scaler = StandardScaler()
                scaler.fit(series[b1s[0] : b2s[0]].reshape(-1, 1))
                series = scaler.transform(series.reshape(-1, 1)).flatten()

            seg = series[b1s[split_idx] : b2s[split_idx]]
            for i in range(len(seg) - window_len + 1):
                windows.append(seg[i : i + window_len].copy())

        self.windows = windows

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int):
        w = self.windows[idx]
        seq_x = torch.tensor(w[: self.seq_len, None], dtype=torch.float32)
        r_beg = self.seq_len - self.label_len
        seq_y = torch.tensor(w[r_beg:, None], dtype=torch.float32)
        x_mark = torch.zeros(self.seq_len, 4, dtype=torch.float32)
        y_mark = torch.zeros(self.label_len + self.pred_len, 4, dtype=torch.float32)
        return seq_x, seq_y, x_mark, y_mark


def _make_base_dataset(name: str, **ds_kwargs) -> Dataset:
    """Return the right base dataset class for the given dataset name."""
    if any(name.lower().startswith(p) for p in _WIDE_FORMAT_PREFIXES):
        return WideFormatTSFMDataset(name=name, **ds_kwargs)
    return TSFMDataset(name=name, **ds_kwargs)


def univariate_data_provider(args, flag: str, data_attr: str = "data"):
    """Return a univariate dataset (enc_in=1) and DataLoader.

    Each named dataset is loaded independently as a TSFMDataset, wrapped in
    UnivariateTSFMDataset (enc_in=1 always), then concatenated. This bypasses
    the enc_in consistency check in MultiTSFMDataset, so datasets with any
    number of channels can be mixed freely.
    """
    names = getattr(args, data_attr)
    if isinstance(names, str):
        names = [names]

    ds_kwargs = dict(
        flag=flag,
        seq_len=args.seq_len,
        label_len=args.label_len,
        pred_len=args.pred_len,
        features=getattr(args, "features", "M"),
        target=getattr(args, "target", "OT"),
        scale=getattr(args, "scale", True),
        cache_dir=getattr(args, "cache_dir", CACHE_DIR),
        dataset_path=getattr(args, "dataset_path", None),
        require_windows=getattr(args, "require_windows", True),
        **_range_kwargs(args),
    )

    channels = getattr(args, "channels", None)

    uni_datasets = []
    for n in names:
        base = _make_base_dataset(n, **ds_kwargs)
        if base.enc_in == 1:
            # WideFormatTSFMDataset is already single-channel — each row is its
            # own series, so there is no channel axis for --channels to select.
            if channels is not None:
                print(f"  note: --channels does not apply to {n} (already "
                      "single-channel); it is used in full.", flush=True)
            uni_datasets.append(base)
        else:
            uni_datasets.append(UnivariateTSFMDataset(base, channels=channels))

    if len(uni_datasets) == 1:
        dataset = uni_datasets[0]
    else:
        dataset = ConcatDataset(uni_datasets)
        dataset.enc_in = 1
    # Marks the selection as already done, so the legacy post-hoc
    # _channel_subset() call sites in the training scripts become no-ops
    # instead of filtering a second time.
    dataset.channels_applied = channels is not None

    # Chronological order is the default only when asked for: sequential
    # batches mean each step sees data adjacent in time to the last, which
    # changes the optimisation problem, not just the sample order.
    shuffle = (flag == "train") and not getattr(args, "no_shuffle", False)
    drop_last = flag == "train"
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=getattr(args, "num_workers", 0),
        drop_last=drop_last,
    )
    return dataset, loader


def shuffle_dataset(dataset: Dataset, seed: int = 42) -> Dataset:
    """Return a globally shuffled view of dataset (all indices randomly permuted).

    Level-1 randomness: samples from different sub-datasets are interleaved rather
    than blocked together, so even a sequential scan sees a mixed distribution.
    """
    n = len(dataset)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n).tolist()
    result = Subset(dataset, indices)
    result.enc_in = getattr(dataset, "enc_in", 1)
    # Carry the marker through, or a later _channel_subset() call would see a
    # bare Subset and filter channels a second time.
    result.channels_applied = getattr(dataset, "channels_applied", False)
    return result


def downsample_dataset(dataset: Dataset, ratio: float, seed: int = 42) -> Dataset:
    """Randomly keep `ratio` fraction of samples from dataset.

    Sampling is without replacement at the sample (window) level — no window
    is split. Returns a torch Subset with enc_in forwarded.
    """
    assert 0 < ratio <= 1.0, f"downsample ratio must be in (0, 1], got {ratio}"
    n = len(dataset)
    k = max(1, int(round(ratio * n)))
    rng = np.random.default_rng(seed)
    indices = sorted(rng.choice(n, size=k, replace=False).tolist())
    result = Subset(dataset, indices)
    result.enc_in = getattr(dataset, "enc_in", 1)
    # Carry the marker through, or a later _channel_subset() call would see a
    # bare Subset and filter channels a second time.
    result.channels_applied = getattr(dataset, "channels_applied", False)
    return result
