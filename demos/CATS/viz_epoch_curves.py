#!/usr/bin/env python3
"""Evaluate every saved checkpoint and plot train/val/test curves across epochs.

The sweeps save only per-step TRAIN loss (loss_log.json) plus one checkpoint per
epoch (best_e1.pth ... best_e15.pth) under

    <runs_root>/<method>/<dataset>/

They never evaluate val or test.  This tool fills that gap: for one dataset it
loads each method's per-epoch checkpoint, runs it through val.py's exact
evaluation on the train / val / test splits, and draws three panels (one per
split) with one line per method across epochs.

Evaluation is the expensive part (methods x epochs x 3 splits forward passes), so
results are cached to <runs_root>/eval_<dataset>.json.  Re-running reads the cache
and only computes (method, epoch, split) triples not already present; pass
--force to recompute everything, or --no_eval to plot the cache as-is.

Each run's own config.json is the source of truth for how to rebuild the model
and data — so seq_len, univariate, pred_len, model dims, dataset_path etc. are
taken from the run itself, never guessed.  Evaluation uses the FULL split (the
--downsample applied during training does not affect val.py's data provider), so
the train curve is honest generalization on the whole training distribution.

Usage
-----
  # evaluate (once) and plot ETTh1 across all four methods
  python viz_epoch_curves.py --dataset ETTh1

  # re-plot instantly from cache, no evaluation
  python viz_epoch_curves.py --dataset ETTh1 --no_eval

  # only MAE, only val+test, on GPU 1
  python viz_epoch_curves.py --dataset weather --metric mae --splits val test --gpu 1

MSE and MAE are both cached by every evaluation, so plotting both is free. The
default draws a single PNG with one row per metric and one column per split —
a 2 x 3 grid of panels for the default splits. Pass --metric mse (or mae) for
just that one row.
"""

import sys
import os
import io
import json
import argparse
import contextlib

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from data_provider import add_range_args


# Default method dir -> display label. Order controls legend/line order.
DEFAULT_METHODS = [
    ("baseline", "baseline (random 0.5)"),
    ("greats", "GREATS"),
    ("greats_saga", "GREATS+SAGA"),
    ("greats_saba", "GREATS+SABA"),
    ("greats_saba_noval", "GREATS+SABA"),
    ("B1", "B1"),
    ("C1", "C1"),
    ("E1", "E1"),
    ("B5", "B5"),
    ("loss", "loss"),
    ("greats_div", "greats_div"),
]

SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------


def build_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--dataset",
        required=True,
        help="Dataset name; the <method>/<dataset> subdir under --runs_root.",
    )
    p.add_argument(
        "--runs_root",
        default="./runs",
        help="Root holding <method>/<dataset>/best_e*.pth (default ./runs).",
    )
    p.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Subset of methods to show, by subdir name, in the order "
        "given (default: all four). Known names keep their pretty "
        "label; any other name is used as-is. "
        "e.g. --methods greats greats_saga",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Highest epoch index best_e<N>.pth to look for (default 15).",
    )
    p.add_argument(
        "--splits",
        nargs="+",
        default=list(SPLITS),
        choices=list(SPLITS),
        help="Which splits to PLOT (default: train val test).",
    )
    p.add_argument(
        "--eval_splits",
        nargs="+",
        default=None,
        choices=list(SPLITS),
        help="Which splits to EVALUATE (default: same as --splits). "
        "Decouples the two so you can e.g. evaluate all three once "
        "then re-plot just one with --no_eval. "
        "e.g. --eval_splits test  evaluates only the test split.",
    )
    p.add_argument(
        "--metric",
        default="both",
        choices=["mse", "mae", "both"],
        help="Quantity to plot. Both are always cached, so 'both' (the default) "
        "costs nothing extra and writes one figure per metric.",
    )
    g = p.add_argument_group(
        "evaluation slice (default: exactly what each run was trained on)"
    )
    g.add_argument(
        "--channels",
        type=int,
        nargs="+",
        default=None,
        help="Evaluate on these channel indices only, e.g. --channels 5. Requires "
        "univariate data (the run's own setting, or --univariate here). Results "
        "go to a separate cache and PNG so they cannot be confused with a "
        "full-channel evaluation.",
    )
    g.add_argument(
        "--univariate",
        dest="univariate",
        action="store_true",
        default=None,
        help="Force univariate evaluation regardless of what the run recorded.",
    )
    g.add_argument(
        "--multivariate",
        dest="univariate",
        action="store_false",
        help="Force multivariate evaluation. Note a model trained with enc_in=1 "
        "cannot be scored on multi-channel data — the checkpoint will not load.",
    )
    # --train_range / --val_range / --test_range, identical to the training scripts.
    # Overriding these evaluates on a different geometry than the run trained on,
    # which is why an overlap with the run's train span is warned about loudly.
    add_range_args(p)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument(
        "--no_eval",
        action="store_true",
        help="Skip evaluation; plot whatever is already cached.",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Recompute every checkpoint even if cached.",
    )
    p.add_argument(
        "--out",
        default=None,
        help="Output PNG (default: <runs_root>/eval_<dataset>.png). One file "
        "regardless of --metric; metrics become extra rows in it.",
    )
    p.add_argument(
        "--cache",
        default=None,
        help="Cache JSON path (default: <runs_root>/eval_<dataset>.json).",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Config -> args namespace for val.py
# ---------------------------------------------------------------------------


def _load_config(method_dir):
    cfg_path = os.path.join(method_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return None
    with open(cfg_path) as f:
        cfg = json.load(f)
    return cfg


def _args_from_config(cfg, method_dir, epoch, gpu, args=None):
    """Build the Namespace val.validate expects from a run's saved config.

    checkpoints/ckpt are overridden to point at this method dir and epoch; gpu is
    taken from the caller so evaluation can run on a different device than training.

    `--univariate` / `--multivariate` / `--channels` override the run's own data
    config, so a model can be scored on a narrower slice than it trained on — e.g.
    channel 5 of electricity only. Anything not overridden is left exactly as the
    run recorded it, including the split ranges, so the evaluation geometry still
    matches training unless you deliberately change it.
    """
    ns = argparse.Namespace(**cfg)
    ns.checkpoints = method_dir
    ns.ckpt = f"best_e{epoch}"
    ns.gpu = gpu
    if args is not None:
        if args.univariate is not None:
            ns.univariate = args.univariate
        if args.channels is not None:
            ns.channels = args.channels
        for k in ("train_range", "val_range", "test_range"):
            v = getattr(args, k, None)
            if v is not None:
                setattr(ns, k, v)
    # config.json may serialize data as a list already; val.py handles both.
    return ns


def _fmt_span(rng):
    a, b = rng
    f = lambda v: f"{v:g}" if float(v) <= 1.0 else f"{int(v)}"
    return f"{f(a)}-{f(b)}"


def warn_range_override(cfg, args, method):
    """Flag the case where overridden eval spans overlap what the run trained on.

    Evaluating on a span the model was fitted to is leakage, and it is silent —
    the numbers simply come out good. Only fires when the two are comparable
    (both fractions or both absolute); a mixed pair cannot be compared without
    knowing the series length, so it is reported as unverified rather than safe.
    """
    if args.test_range is None and args.val_range is None:
        return
    cfg_train = cfg.get("train_range")
    if cfg_train is None:
        cfg_train = [0.0, 0.8]                     # the provider default
    same_units = lambda p, q: (max(p) <= 1.0) == (max(q) <= 1.0)

    for lab, span in (("val", args.val_range), ("test", args.test_range)):
        if span is None:
            continue
        if not same_units(span, cfg_train):
            print(f"  ! {method}: cannot check {lab} span {_fmt_span(span)} against "
                  f"the run's train span {_fmt_span(cfg_train)} — one is a fraction "
                  "and the other absolute. Verify by hand that they do not overlap.",
                  flush=True)
        elif span[0] < cfg_train[1]:
            print(f"  ! {method}: {lab} span {_fmt_span(span)} starts before the "
                  f"run's train span ends ({_fmt_span(cfg_train)}). The model was "
                  f"FITTED on part of this {lab} data — the scores will be "
                  "optimistic.", flush=True)


def _eval_suffix(args):
    """Filename tag describing the evaluation slice.

    Results for different slices must not share a cache file or a plot: the same
    checkpoint scored on channel 5 and on all channels gives different numbers,
    and silently reusing one for the other would be invisible in the output.
    """
    bits = []
    if args.univariate is True:
        bits.append("uni")
    elif args.univariate is False:
        bits.append("multi")
    if args.channels:
        bits.append("ch" + "-".join(str(c) for c in args.channels))
    for tag, rng in (("tr", getattr(args, "train_range", None)),
                     ("va", getattr(args, "val_range", None)),
                     ("te", getattr(args, "test_range", None))):
        if rng is not None:
            bits.append(tag + _fmt_span(rng))
    return ("_" + "_".join(bits)) if bits else ""


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _evaluate(ns, split):
    """Run val.validate quietly; return (mse, mae) or None on failure."""
    from val import validate

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            mse, mae = validate(ns, split)
        return float(mse), float(mae)
    except Exception as e:  # missing ckpt, empty split, shape error, ...
        print(f"      ! {split}: {type(e).__name__}: {e}", flush=True)
        return None


def _cache_load(path):
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    return {"methods": {}}


def _cache_save(path, cache):
    with open(path, "w") as f:
        json.dump(cache, f, indent=2)


def evaluate_all(args, methods, cache_path, eval_splits):
    """Populate the cache with (method, epoch, split) -> {mse, mae}. Incremental."""
    cache = _cache_load(cache_path)
    cache.setdefault("dataset", args.dataset)
    cache.setdefault("methods", {})

    for mdir, _label in methods:
        method_dir = os.path.join(args.runs_root, mdir, args.dataset)
        cfg = _load_config(method_dir)
        m_entry = cache["methods"].setdefault(mdir, {})

        if cfg is None:
            print(f"[skip] {mdir}: no config.json in {method_dir}", flush=True)
            continue

        print(f"[eval] {mdir}  ({method_dir})", flush=True)
        warn_range_override(cfg, args, mdir)
        for epoch in range(1, args.epochs + 1):
            ckpt = os.path.join(method_dir, f"best_e{epoch}.pth")
            if not os.path.isfile(ckpt):
                continue

            ep_key = str(epoch)
            ep_entry = m_entry.setdefault(ep_key, {})

            need = [s for s in eval_splits if args.force or s not in ep_entry]
            if not need:
                continue

            ns = _args_from_config(cfg, method_dir, epoch, args.gpu, args)
            for split in need:
                res = _evaluate(ns, split)
                if res is not None:
                    mse, mae = res
                    ep_entry[split] = {"mse": mse, "mae": mae}
                    print(
                        f"    e{epoch:<2} {split:<5} mse={mse:.4f} mae={mae:.4f}",
                        flush=True,
                    )
            # Persist after each epoch so a crash never loses finished work.
            _cache_save(cache_path, cache)

    _cache_save(cache_path, cache)
    return cache


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def _series(cache, mdir, split, metric, max_epoch):
    """Return (epochs, values) for one method/split, sorted by epoch."""
    m = cache.get("methods", {}).get(mdir, {})
    xs, ys = [], []
    for ep in range(1, max_epoch + 1):
        e = m.get(str(ep))
        if e and split in e and e[split].get(metric) is not None:
            xs.append(ep)
            ys.append(e[split][metric])
    return xs, ys


def _metrics(args):
    """Metrics to plot, in order."""
    return ["mse", "mae"] if args.metric == "both" else [args.metric]


def _build_palette():
    """Colors long enough that indexing never wraps — the default cycle is only
    10 colors, so the 11th method used to reuse the 1st method's color.
    tab10 comes first so previously-plotted methods keep their colors."""
    colors = list(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    seen = {mcolors.to_hex(c).lower() for c in colors}
    for name in ("tab20b", "tab20c", "Dark2", "Set2"):
        for c in plt.get_cmap(name).colors:
            h = mcolors.to_hex(c).lower()
            if h not in seen:
                seen.add(h)
                colors.append(h)
    return colors


def plot(cache, args, methods):
    """One figure: rows are metrics (MSE, MAE), columns are splits."""
    splits = args.splits
    metrics = _metrics(args)
    fig, axes = plt.subplots(
        len(metrics),
        len(splits),
        figsize=(6 * len(splits), 5 * len(metrics)),
        squeeze=False,
    )
    colors = _build_palette()

    # Pin each method to a fixed color by its position in the canonical list, so
    # a subset plot uses the same colors as the full one. Methods not in the
    # canonical list fall back to their order among the extras.
    canon = [m for m, _ in DEFAULT_METHODS]

    def _color(mdir):
        idx = (
            canon.index(mdir)
            if mdir in canon
            else len(canon) + [m for m, _ in methods if m not in canon].index(mdir)
        )
        if idx < len(colors):
            return colors[idx]
        # More series than the palette: evenly spaced hues, still no repeats.
        return mcolors.hsv_to_rgb(((idx - len(colors)) * 0.618034 % 1.0, 0.85, 0.85))

    any_data = False
    for row, metric in enumerate(metrics):
        for col, split in enumerate(splits):
            ax = axes[row][col]
            for mdir, label in methods:
                xs, ys = _series(cache, mdir, split, metric, args.epochs)
                if not xs:
                    continue
                any_data = True
                color = _color(mdir)
                ax.plot(xs, ys, "-o", ms=4, lw=1.8, color=color, label=label)
                # mark the best (lowest) epoch
                j = int(np.argmin(ys))
                ax.scatter(
                    [xs[j]],
                    [ys[j]],
                    s=90,
                    facecolors="none",
                    edgecolors=color,
                    linewidths=1.6,
                    zorder=5,
                )

            ax.set_title(f"{split.upper()}  {metric.upper()}", fontsize=11)
            ax.set_xlabel("epoch", fontsize=10)
            ax.set_ylabel(metric.upper(), fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.xaxis.get_major_locator().set_params(integer=True)

    # One legend for the whole figure — every panel draws the same methods.
    axes[0][0].legend(fontsize=8, loc="upper right")
    fig.suptitle(
        f"{args.dataset} — per-epoch {'/'.join(m.upper() for m in metrics)} "
        f"(open circle = best epoch)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out = args.out or os.path.join(
        args.runs_root, f"eval_{args.dataset}{_eval_suffix(args)}.png"
    )
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot saved -> {out}", flush=True)

    if not any_data:
        print(
            "WARNING: nothing plotted — no checkpoints evaluated. "
            "Check --runs_root and that best_e*.pth exist.",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------


def print_summary(cache, args, methods):
    for metric in _metrics(args):
        print(f"\nBest per-epoch {metric.upper()} for {args.dataset}:")
        header = f"  {'method':<22}" + "".join(f"{s:>14}" for s in args.splits)
        print(header)
        print("  " + "-" * (len(header) - 2))
        for mdir, label in methods:
            cells = ""
            for split in args.splits:
                xs, ys = _series(cache, mdir, split, metric, args.epochs)
                if ys:
                    j = int(np.argmin(ys))
                    cells += f"{ys[j]:>10.4f}@e{xs[j]:<2}"
                else:
                    cells += f"{'—':>14}"
            print(f"  {label:<22}{cells}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = build_args()

    # Resolve which methods to plot. --methods selects a subset by subdir name,
    # in the order given; known names keep their pretty label, unknown ones fall
    # back to the raw name so arbitrary run dirs still work.
    label_of = dict(DEFAULT_METHODS)
    if args.methods:
        methods = [(m, label_of.get(m, m)) for m in args.methods]
    else:
        methods = DEFAULT_METHODS

    suffix = _eval_suffix(args)
    cache_path = args.cache or os.path.join(
        args.runs_root, f"eval_{args.dataset}{suffix}.json"
    )
    if suffix:
        slice_desc = []
        if args.univariate is not None:
            slice_desc.append("univariate" if args.univariate else "multivariate")
        if args.channels:
            slice_desc.append("channels " + " ".join(str(c) for c in args.channels))
        print(f"Evaluation slice: {', '.join(slice_desc)}  "
              f"(overrides each run's own data config)", flush=True)
        print(f"  cache -> {cache_path}", flush=True)

    if args.no_eval:
        cache = _cache_load(cache_path)
        if not cache.get("methods"):
            print(f"No cache at {cache_path}; run without --no_eval first.", flush=True)
            return
    else:
        eval_splits = args.eval_splits or args.splits
        cache = evaluate_all(args, methods, cache_path, eval_splits)

    print_summary(cache, args, methods)
    plot(cache, args, methods)


if __name__ == "__main__":
    main()
