#!/usr/bin/env python3
"""How far apart are the train / val / test window distributions?

The splits are chronological — train oldest, then val, then test — so if the
series drifts, val should sit *closer to test* than train does. This measures
that directly, on the windows the training scripts actually consume: everything
comes from the same `_data_provider`, so the split borders, the train-fitted
StandardScaler and the univariate/channel expansion are identical.

Why the headline number is block-based, not split-based
-------------------------------------------------------
Comparing the whole train split against test is confounded: train spans 80% of
the timeline and test 10%, so train is a far *broader* distribution. Breadth
alone shrinks MMD/energy — a wide distribution overlaps a narrow one almost by
construction — and the comparison would measure span length as much as drift.

So the primary analysis cuts the entire timeline into **equal-length
chronological blocks** (default: 10% each, so 8 train blocks + val + test) and
measures each against the test block. If drift is real, that sequence decreases
monotonically and val — the block immediately before test — is the closest. The
whole-split comparison is still printed underneath, with the caveat attached.

Three representations, because "distance" means different things to the data
and to the model
----------------------------------------------------------------------------
    raw    the scaled window, flattened. The honest picture of the data, and it
           is dominated by *level and scale* drift: under a train-fitted scaler,
           a later regime with a higher mean shows up as a large offset.

    revin  the same window after per-window instance normalisation (mean/std
           over time, per channel) — exactly `model.py:63-65`. **This is the
           shift that can hurt the model**, because RevIN strips out the
           level/scale drift that dominates `raw`. If `raw` moves a lot and
           `revin` barely does, the backbone is already insulated from it.

    stats  interpretable per-window summaries — level, spread, trend,
           lag-1/2/4 autocorrelation, low/mid/high spectral energy. Low
           dimensional, so it is the only representation where the classifier
           test stays informative.

Four distances, and the two controls that make them readable
------------------------------------------------------------
    MMD^2   unbiased kernel two-sample statistic, RBF, median-heuristic width.
    energy  distance-based, kernel-free, nothing to tune.
    SWD     sliced Wasserstein-1 — catches pure location shift, which MMD can miss.
    AUC     classifier two-sample test; 0.5 = indistinguishable. **Saturates at
            1.0 in high dimensions**, so read it on `stats`, or with `--pca`.

    NULL 1  adjacent train blocks — the distance produced by time simply passing
            *without* crossing a split boundary. Any block-to-test number should
            be judged against this, never against zero.
    NULL 2  a random (non-chronological) partition of a single block — the floor
            from finite samples alone.

Note on overlap: consecutive windows share `seq_len - 1` steps, so 500 adjacent
windows carry far less information than 500 independent ones. Samples are
therefore spread evenly across each block rather than taken consecutively, and
both nulls inherit the same structure — so the *comparisons* stay fair even
though the absolute values are inflated.

Usage
-----
    python measure_split_distance.py --data ETTh1 --dataset_path ../local_data
    python measure_split_distance.py --data ETTh1 --dataset_path ../local_data \
        --univariate --repr raw revin stats --n_samples 600 --repeats 8
    python measure_split_distance.py --data weather --dataset_path ../local_data \
        --on xy --pca 32 --json weather_drift.json
"""

import sys
import os
import json
import argparse
import numpy as np
import torch

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from train_greats import _data_provider
from data_provider.dataset import _download_dataset, TRAIN_FRAC, VAL_FRAC


# ---------------------------------------------------------------------------
# Split ranges
#
# Timestep indices into the raw series. Leave as None to take the borders the
# data provider itself would use (the 80/10/10 rule), which is the default and
# reproduces the training splits exactly. Set them — here or with
# --train_range / --val_range / --test_range — to probe a different geometry:
# a test block in the middle of the series, a val block deliberately far from
# test, unequal widths, and so on.
#
# Values <= 1.0 are read as fractions of the series length, so
#   TRAIN_RANGE = (0.0, 0.8)  ==  TRAIN_RANGE = (0, 13936)  on ETTh1.
# ---------------------------------------------------------------------------

TRAIN_RANGE = None      # e.g. (0, 13936)  or  (0.0, 0.8)
VAL_RANGE = None        # e.g. (13936, 15678)
TEST_RANGE = None       # e.g. (15678, 17420)


def _resolve_range(rng, n):
    """(start, end) in timesteps; values <= 1.0 are fractions of n."""
    if rng is None:
        return None
    a, b = rng
    if float(a) <= 1.0 and float(b) <= 1.0 and (a, b) != (0, 1):
        return int(round(float(a) * n)), int(round(float(b) * n))
    return int(a), int(b)


def resolve_ranges(args, n):
    """Ranges for the three splits, from the CLI, the macros, or the 80/10/10 default.

    Returns (dict of (start, end), source_label). All three must be given
    together or none at all — mixing a custom val with a default train would
    silently compare spans built under different conventions.
    """
    cli = (args.train_range, args.val_range, args.test_range)
    mac = (TRAIN_RANGE, VAL_RANGE, TEST_RANGE)
    given = [r for r in cli if r is not None] or [r for r in mac if r is not None]
    src = cli if any(r is not None for r in cli) else mac

    if not given:
        n_tr, n_va = int(n * TRAIN_FRAC), int(n * VAL_FRAC)
        return ({'train': (0, n_tr), 'val': (n_tr, n_tr + n_va),
                 'test': (n_tr + n_va, n)},
                f'default {TRAIN_FRAC:.0%}/{VAL_FRAC:.0%}/'
                f'{1 - TRAIN_FRAC - VAL_FRAC:.0%}')
    if len(given) != 3:
        raise SystemExit(
            'Give all three of --train_range / --val_range / --test_range (or set '
            'all three macros), not a subset — a custom span mixed with a default '
            'one compares blocks built under different conventions.')
    return ({k: _resolve_range(r, n)
             for k, r in zip(('train', 'val', 'test'), src)}, 'custom')


def validate_ranges(R, n, seq_len, pred_len, allow_any_order=False):
    """Reject range sets that cannot mean what the analysis assumes.

    The chronological contract is train < val < test: train is the oldest span,
    val the next, test the newest. Overlap between spans is leakage — a window
    would appear in two roles — and out-of-order spans invert the drift question
    the script exists to answer. --allow_any_order downgrades the ordering and
    overlap checks to warnings, for deliberately probing odd geometries; the
    bounds and size checks are never skipped, since violating those produces
    empty or malformed window sets rather than a strange-but-valid comparison.
    """
    need = seq_len + pred_len
    for k, (a, b) in R.items():
        if a >= b:
            raise SystemExit(f'{k}_range start ({a}) must be < end ({b}).')
        if a < 0 or b > n:
            raise SystemExit(f'{k}_range [{a},{b}) is outside the series [0,{n}).')
        if b - a < need:
            raise SystemExit(
                f'{k}_range [{a},{b}) spans {b - a} steps but a window needs '
                f'seq_len+pred_len = {need}. It would yield zero windows.')

    problems = []
    if R['train'][1] > R['val'][0]:
        problems.append(f"train ends at {R['train'][1]} but val starts at "
                        f"{R['val'][0]} — train must come before val")
    if R['val'][1] > R['test'][0]:
        problems.append(f"val ends at {R['val'][1]} but test starts at "
                        f"{R['test'][0]} — val must come before test")
    if problems:
        msg = 'Chronological order violated:\n  ' + '\n  '.join(problems)
        if not allow_any_order:
            raise SystemExit(msg + '\n(pass --allow_any_order to measure anyway)')
        print('WARNING: ' + msg + '\n', file=sys.stderr)


# ---------------------------------------------------------------------------
# Building windows from explicit ranges
# ---------------------------------------------------------------------------

def load_series(args):
    """Raw [n, C] values, with the same column selection TSFMDataset uses."""
    if len(args.data) != 1:
        raise SystemExit('Custom ranges need exactly one --data (got '
                         f'{len(args.data)}); ranges are indices into one series.')
    df = _download_dataset(args.data[0], args.cache_dir, args.dataset_path)
    date_col = 'date' if 'date' in df.columns else df.columns[0]
    cols = [c for c in df.columns if c != date_col]
    if args.features == 'S':
        cols = [args.target] if args.target in df.columns else [cols[-1]]
    return df[cols].values.astype(np.float64)


def windows_from_range(Z, start, end, args, context=True):
    """[N, T, C] windows whose *targets* fall inside [start, end).

    With `context=True` the first window reaches `seq_len` steps before `start`
    when the series allows it, so target coverage begins exactly at `start` —
    the same convention `dataset.py` uses for the val and test borders. Without
    it, the first `seq_len` steps of the span are only ever read as input and
    never predicted.
    """
    b1 = max(0, start - args.seq_len) if context else start
    seg = Z[b1:end]
    N = len(seg) - args.seq_len - args.pred_len + 1
    if N <= 0:
        return None
    idx = np.arange(N) if N <= args.pool else np.linspace(0, N - 1, args.pool).astype(int)
    if args.on == 'x':
        W = np.stack([seg[i:i + args.seq_len] for i in idx])
    elif args.on == 'y':
        W = np.stack([seg[i + args.seq_len:i + args.seq_len + args.pred_len] for i in idx])
    else:
        W = np.stack([seg[i:i + args.seq_len + args.pred_len] for i in idx])
    if args.univariate:                        # each channel becomes its own window
        W = W.transpose(0, 2, 1).reshape(-1, W.shape[1], 1)
    return W


# ---------------------------------------------------------------------------
# Window extraction
# ---------------------------------------------------------------------------

def collect(ds, n_max: int, pred_len: int, which: str):
    """Stack up to n_max windows, spread evenly over the split, as [N, T, C].

    Even spreading (rather than the first n_max) matters: windows are ordered in
    time, so a prefix would sample one sub-era of the split instead of all of it.
    """
    n = len(ds)
    idx = np.arange(n) if n <= n_max else np.linspace(0, n - 1, n_max).astype(int)
    xs = []
    for i in idx:
        x, y, _, _ = ds[int(i)]
        if which == 'x':
            xs.append(x)
        elif which == 'y':
            xs.append(y[-pred_len:])
        else:
            xs.append(torch.cat([x, y[-pred_len:]], dim=0))
    return torch.stack(xs).numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# Representations
# ---------------------------------------------------------------------------

def rep_raw(W):
    return W.reshape(len(W), -1)


def rep_revin(W, eps=1e-5):
    """Per-window instance normalisation — what the model sees (model.py:63-65)."""
    m = W.mean(axis=1, keepdims=True)
    s = np.sqrt(W.var(axis=1, keepdims=True) + eps)
    return ((W - m) / s).reshape(len(W), -1)


def rep_stats(W):
    """Per-(window, channel) summaries: level, spread, trend, ACF, spectral bands."""
    N, T, C = W.shape
    t_c = np.arange(T) - (T - 1) / 2.0
    feats = []
    for c in range(C):
        x = W[:, :, c]
        mu, sd = x.mean(1), x.std(1)
        xc = x - mu[:, None]
        slope = (xc * t_c).sum(1) / (t_c ** 2).sum()
        denom = (xc ** 2).sum(1) + 1e-12
        acf = [(xc[:, :-k] * xc[:, k:]).sum(1) / denom for k in (1, 2, 4)]
        P = np.abs(np.fft.rfft(xc, axis=1)) ** 2
        tot = P.sum(1) + 1e-12
        b = max(1, P.shape[1] // 3)
        bands = [P[:, :b].sum(1) / tot, P[:, b:2 * b].sum(1) / tot, P[:, 2 * b:].sum(1) / tot]
        feats += [mu, sd, slope] + acf + bands
    return np.stack(feats, axis=1)


REPS = {'raw': rep_raw, 'revin': rep_revin, 'stats': rep_stats}


# ---------------------------------------------------------------------------
# Two-sample distances
# ---------------------------------------------------------------------------

def _pd2(A, B):
    """Squared euclidean distances, [m, n]."""
    # numpy on macOS/Accelerate raises spurious divide/overflow/invalid warnings
    # from inside matmul even for finite, well-scaled input — verified against
    # plain random matrices, where the result is exact. Silenced narrowly here so
    # genuine numerical trouble anywhere else still surfaces.
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        return np.maximum(
            (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0.0)


def mmd2(A, B, gamma=None):
    """Unbiased MMD^2, RBF kernel. Unbiased => ~0 under the null, not positively biased."""
    Kaa, Kbb, Kab = _pd2(A, A), _pd2(B, B), _pd2(A, B)
    if gamma is None:
        med = np.median(Kab)
        gamma = 1.0 / max(med, 1e-12)
    Kaa, Kbb, Kab = np.exp(-gamma * Kaa), np.exp(-gamma * Kbb), np.exp(-gamma * Kab)
    m, n = len(A), len(B)
    a = (Kaa.sum() - np.trace(Kaa)) / (m * (m - 1))
    b = (Kbb.sum() - np.trace(Kbb)) / (n * (n - 1))
    return float(a + b - 2 * Kab.mean())


def energy_distance(A, B):
    return float(2 * np.sqrt(_pd2(A, B)).mean()
                 - np.sqrt(_pd2(A, A)).mean() - np.sqrt(_pd2(B, B)).mean())


def sliced_wasserstein(A, B, n_proj, rng):
    d = A.shape[1]
    P = rng.normal(size=(d, n_proj))
    P /= np.linalg.norm(P, axis=0, keepdims=True) + 1e-12
    q = np.linspace(0, 1, min(len(A), len(B), 200))
    # Same spurious Accelerate matmul warnings as in _pd2 — see the note there.
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        qa = np.quantile(A @ P, q, axis=0)
        qb = np.quantile(B @ P, q, axis=0)
    return float(np.abs(qa - qb).mean())


def c2st_auc(A, B, seed):
    """Cross-validated AUC of separating A from B. Saturates at 1.0 in high dim."""
    import warnings
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    X = np.concatenate([A, B])
    # Drop near-constant columns: StandardScaler would divide by ~0 and hand the
    # solver infinities, which is where the overflow warnings come from.
    keep = X.std(axis=0) > 1e-10
    if keep.sum() == 0:
        return 0.5
    X = X[:, keep]
    y = np.concatenate([np.zeros(len(A)), np.ones(len(B))])
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=1000, C=0.1))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return float(cross_val_score(clf, X, y, cv=cv, scoring='roc_auc').mean())


def compare(A, B, args, rng):
    out = {'mmd2': mmd2(A, B), 'energy': energy_distance(A, B),
           'swd': sliced_wasserstein(A, B, args.n_proj, rng)}
    if not args.no_c2st:
        out['auc'] = c2st_auc(A, B, args.seed)
    return out


def sub(X, n, rng):
    return X if len(X) <= n else X[rng.choice(len(X), n, replace=False)]


def boot(A, B, args, tag=''):
    """Mean ± std of every distance over `repeats` independent subsamples."""
    acc = {}
    for r in range(args.repeats):
        rng = np.random.default_rng(args.seed + 1000 * r + len(tag))
        for k, v in compare(sub(A, args.n_samples, rng),
                            sub(B, args.n_samples, rng), args, rng).items():
            acc.setdefault(k, []).append(v)
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in acc.items()}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run(args):
    if args.downsample:
        print('REFUSING --downsample: it shrinks train only, which biases every '
              'comparison here. Re-run without it.', file=sys.stderr)
        return

    W, n_real = {}, {}
    custom = any(r is not None for r in
                 (args.train_range, args.val_range, args.test_range,
                  TRAIN_RANGE, VAL_RANGE, TEST_RANGE))

    if custom:
        V = load_series(args)
        n = len(V)
        R, src = resolve_ranges(args, n)
        validate_ranges(R, n, args.seq_len, args.pred_len, args.allow_any_order)

        # Scaler on the train range only — same discipline as dataset.py:131-135,
        # so val/test carry whatever offset the train statistics give them.
        from sklearn.preprocessing import StandardScaler
        Z = StandardScaler().fit(V[R['train'][0]:R['train'][1]]).transform(V)

        print(f'{"+".join(args.data)}: {n:,} timesteps, ranges = {src}', flush=True)
        for f in ('train', 'val', 'test'):
            a, b = R[f]
            W[f] = windows_from_range(Z, a, b, args, context=not args.no_context)
            if W[f] is None:
                raise SystemExit(f'{f}_range [{a},{b}) yields no windows.')
            n_real[f] = b - a
            print(f'  {f:<5} [{a:>7,},{b:>7,})  {b - a:>8,} steps '
                  f'({(b - a) / n:5.1%})  -> sampled {W[f].shape}', flush=True)
        gaps = [R['val'][0] - R['train'][1], R['test'][0] - R['val'][1]]
        if any(g > 0 for g in gaps):
            print(f'  gaps: train->val {gaps[0]}, val->test {gaps[1]} steps '
                  '(unused data between spans)', flush=True)
    else:
        print(f'Loading {"+".join(args.data)} through the training data provider ...',
              flush=True)
        for f in ('train', 'val', 'test'):
            ds, _ = _data_provider(args, f)
            n_real[f] = len(ds)
            W[f] = collect(ds, args.pool, args.pred_len, args.on)
            print(f'  {f:<5} {len(ds):>8,} windows -> sampled {W[f].shape}', flush=True)

    # --- equal-length chronological blocks -------------------------------
    # val and test are each one block; train is cut into the same-sized pieces so
    # every comparison is between spans of equal duration. The count comes from
    # the *real* split sizes, not the sampled ones — --pool caps train harder
    # than test, so sampled sizes would understate the ratio.
    n_blocks = max(1, int(round(n_real['train'] / max(n_real['test'], 1))))
    tr_blocks = np.array_split(W['train'], n_blocks)
    blocks = [(f'train[{i}/{n_blocks}]', b) for i, b in enumerate(tr_blocks)]
    blocks += [('val', W['val']), ('test', W['test'])]
    print(f'\nBlocks: {n_blocks} train + val + test, '
          f'~{len(tr_blocks[0])} sampled windows each '
          f'(equal duration, so breadth cannot confound distance)', flush=True)
    print(f'Sampling {args.n_samples}/block x {args.repeats} repeats, on={args.on}', flush=True)

    results = {}
    for rep_name in args.repr:
        fn = REPS[rep_name]
        R = [(nm, fn(b)) for nm, b in blocks]
        if args.pca and R[0][1].shape[1] > args.pca:
            from sklearn.decomposition import PCA
            p = PCA(n_components=args.pca, random_state=args.seed)
            p.fit(np.concatenate([r[1] for r in R]))
            R = [(nm, p.transform(v)) for nm, v in R]
        dim = R[0][1].shape[1]
        test_rep = R[-1][1]

        print(f'\n{"=" * 82}\n{rep_name.upper()}   (dim={dim})\n{"=" * 82}')
        hdr = f'{"block":<18}{"MMD^2 vs test":>18}{"energy vs test":>20}{"SWD":>15}'
        if not args.no_c2st:
            hdr += f'{"AUC":>13}'
        print(hdr); print('-' * len(hdr))

        results[rep_name] = {'blocks': {}}
        for nm, V in R[:-1]:                       # every block except test itself
            s = boot(V, test_rep, args, nm)
            results[rep_name]['blocks'][nm] = s
            line = (f'{nm:<18}{s["mmd2"][0]:>12.4f}±{s["mmd2"][1]:<5.3f}'
                    f'{s["energy"][0]:>13.4f}±{s["energy"][1]:<6.3f}'
                    f'{s["swd"][0]:>9.4f}±{s["swd"][1]:<5.3f}')
            if not args.no_c2st:
                line += f'{s["auc"][0]:>8.3f}±{s["auc"][1]:<4.3f}'
            print(line + ('   <-- val' if nm == 'val' else ''))

        # --- controls -----------------------------------------------------
        adj = [boot(R[i][1], R[i + 1][1], args, f'a{i}')
               for i in range(min(len(R) - 2, 6))]
        null_adj = {k: float(np.mean([a[k][0] for a in adj])) for k in adj[0]}
        half = len(test_rep) // 2
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(test_rep))
        null_rand = boot(test_rep[perm[:half]], test_rep[perm[half:]], args, 'rand')
        results[rep_name]['null_adjacent'] = null_adj
        results[rep_name]['null_random'] = null_rand
        print(f'{"-" * len(hdr)}')
        print(f'{"NULL adjacent":<18}{null_adj["mmd2"]:>12.4f}      '
              f'{null_adj["energy"]:>13.4f}       {null_adj["swd"]:>9.4f}'
              + (f'{null_adj["auc"]:>13.3f}' if not args.no_c2st else '')
              + '   (one block of time, no border crossed)')
        print(f'{"NULL random":<18}{null_rand["mmd2"][0]:>12.4f}      '
              f'{null_rand["energy"][0]:>13.4f}       {null_rand["swd"][0]:>9.4f}'
              + (f'{null_rand["auc"][0]:>13.3f}' if not args.no_c2st else '')
              + '   (same block split at random = finite-sample floor)')

        # --- the hypothesis ------------------------------------------------
        B = results[rep_name]['blocks']
        val = B['val']
        tr_names = [nm for nm in B if nm.startswith('train')]
        print()
        for key, nice in (('mmd2', 'MMD^2'), ('energy', 'energy'), ('swd', 'SWD')):
            tr_vals = [B[nm][key][0] for nm in tr_names]
            beats = sum(val[key][0] < t for t in tr_vals)
            seq = [B[nm][key][0] for nm in tr_names] + [val[key][0]]
            mono = sum(seq[i] >= seq[i + 1] for i in range(len(seq) - 1))
            print(f'  {nice:<7} val is closer to test than {beats}/{len(tr_vals)} train blocks'
                  f'   | monotone steps {mono}/{len(seq) - 1}'
                  f'   | val/nearest-train = {val[key][0] / max(min(tr_vals), 1e-12):.2f}x'
                  f'   | val/null = {val[key][0] / max(null_adj[key], 1e-12):.2f}x')

        # --- whole-split view, with the caveat -----------------------------
        ws = {p: boot(fn(W[p]), fn(W['test']), args, p) for p in ('train', 'val')}
        results[rep_name]['whole_split'] = ws
        print(f'\n  whole-split (train is 8x wider than test — breadth shrinks these):')
        for p in ('train', 'val'):
            print(f'    {p:<6} vs test   MMD^2={ws[p]["mmd2"][0]:.4f}  '
                  f'energy={ws[p]["energy"][0]:.4f}  SWD={ws[p]["swd"][0]:.4f}')

    if args.json:
        with open(args.json, 'w') as f:
            json.dump({'dataset': args.data, 'config': vars(args), 'results': results},
                      f, indent=2, default=str)
        print(f'\nSaved -> {args.json}', flush=True)


def build_args():
    p = argparse.ArgumentParser(
        description='Distributional distance between chronological data blocks')
    # Data — same flags as the training scripts
    p.add_argument('--data',        type=str, nargs='+', default=['ETTh1'])
    p.add_argument('--features',    type=str,   default='M')
    p.add_argument('--target',      type=str,   default='OT')
    p.add_argument('--seq_len',     type=int,   default=96)
    p.add_argument('--label_len',   type=int,   default=48)
    p.add_argument('--pred_len',    type=int,   default=96)
    p.add_argument('--batch_size',  type=int,   default=32)
    p.add_argument('--num_workers', type=int,   default=0)
    p.add_argument('--cache_dir',    type=str,  default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--dataset_path', type=str,  default=None)
    p.add_argument('--univariate',      action='store_true')
    p.add_argument('--channels',        type=int, nargs='+', default=None)
    p.add_argument('--downsample',      type=float, default=None)
    p.add_argument('--downsample_seed', type=int,   default=42)
    p.add_argument('--random',          action='store_true')
    # Explicit split ranges
    # NB: argparse renders help through `help % params`, so a literal '%' has to
    # be written '%%'. Simplest to avoid percent signs in help text altogether.
    p.add_argument('--train_range', type=float, nargs=2, default=None,
                   metavar=('START', 'END'),
                   help='Train span as raw timestep indices, or as fractions of the '
                        'series if both values are <= 1.0 (e.g. 0 0.8). All three '
                        'ranges must be given together. Default: the same '
                        f'{TRAIN_FRAC:g}/{VAL_FRAC:g}/'
                        f'{1 - TRAIN_FRAC - VAL_FRAC:g} borders the data provider uses.')
    p.add_argument('--val_range',  type=float, nargs=2, default=None,
                   metavar=('START', 'END'))
    p.add_argument('--test_range', type=float, nargs=2, default=None,
                   metavar=('START', 'END'))
    p.add_argument('--allow_any_order', action='store_true',
                   help='Downgrade the train < val < test ordering and overlap checks '
                        'to warnings. Only for deliberately probing odd geometries — '
                        'overlapping spans mean the same window is used in two roles.')
    p.add_argument('--no_context', action='store_true',
                   help='Do not pull seq_len steps of history from before each span. '
                        'Default (context on) matches dataset.py, so a span\'s target '
                        'coverage starts exactly at its start index.')
    # Measurement
    p.add_argument('--on', type=str, default='x', choices=['x', 'y', 'xy'],
                   help='x = input window, y = the pred_len target block, xy = both.')
    p.add_argument('--repr', type=str, nargs='+', default=['raw', 'revin', 'stats'],
                   choices=['raw', 'revin', 'stats'],
                   help='raw = as scaled (level/scale drift dominates); revin = what '
                        'the model sees after instance norm; stats = interpretable '
                        'summaries, and the only one where AUC stays informative.')
    p.add_argument('--pool', type=int, default=6000,
                   help='Max windows sampled per split, spread evenly over it.')
    p.add_argument('--n_samples', type=int, default=400,
                   help='Windows per block per repeat.')
    p.add_argument('--repeats', type=int, default=5,
                   help='Independent subsamples; results are mean ± std.')
    p.add_argument('--pca', type=int, default=0,
                   help='Reduce to this many PCA components before measuring '
                        '(fit on the pooled blocks). Mainly rescues the AUC, which '
                        'saturates at 1.0 on raw/revin dimensions.')
    p.add_argument('--n_proj', type=int, default=200)
    p.add_argument('--no_c2st', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--json', type=str, default=None)
    return p.parse_args()


if __name__ == '__main__':
    run(build_args())
