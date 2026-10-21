#!/usr/bin/env python3
"""Form the test span from a gapped model, chunk by chunk, using only real data.

Chunk k covers test[k*stride, k*stride + pred_len). Its input is the seq_len
steps ending at `origin + k*stride - gap`, which is real data as long as
`k*stride <= gap` — that is what the gap was chosen for. Nothing the model
outputs is ever fed back in, so there is no compounding: every chunk is an
independent forecast at a horizon of `gap + 1 .. gap + pred_len`.

What the numbers mean
---------------------
    chunk MSE      per-chunk error against the smoothed series the model was
                   trained on. This is the model's own task.
    raw MSE        the assembled test against the *unsmoothed* series.
    floor          the smoothed series against the unsmoothed one — the part of
                   raw error the smoothing removed and no model can recover.
    per-chunk      error against test position. Note the horizon is the SAME for
                   every chunk — chunk k's history ends at origin + k*stride - gap
                   and its target starts at origin + k*stride, so the distance is
                   always exactly `gap`. Later chunks use more recent history and
                   predict further into test; they do not forecast further ahead.
                   That constancy is the point: every chunk is the identical task
                   the model trained on, with no compounding and no growing
                   horizon.

Overlapping chunks (`--gen_stride` below pred_len) are averaged where they
overlap, which is why the stride is recorded rather than assumed.

Usage
-----
    python generate_gapped.py --dir ./gapped/ETTh1_c6 \
        --checkpoints ./runs/gapped_ETTh1_c6 --ckpt best_e200
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from pipeline_coarse import load_channel, SPLITS, SHADE, shade, measure_gap
from build_gapped import preprocess, anchor_scale

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model = _cats_train.build_model


def forecast(model, hist, device, norm, ns=None):
    """One chunk. `hist` is [seq_len] in data units; returns [pred_len] likewise.

    When the run was built with a relative target, the same c(x) and s(x) are
    recomputed from this history, the input is fed as (x - c)/s, and the output
    is mapped back with y = s*y' + c. Recomputed rather than stored, because the
    query history at generation time is not one of the training windows.
    """
    x = np.asarray(hist, dtype=np.float64)
    if ns is not None and getattr(ns, 'normalized', False):
        c, sc = anchor_scale(x, ns)
    elif norm == 'input':
        c, sc = x.mean(), x.std() + 1e-5
    else:
        c, sc = 0.0, 1.0
    t = torch.from_numpy(((x - c) / sc).astype(np.float32)).view(1, -1, 1).to(device)
    with torch.no_grad():
        out = model(t)[0, :, 0].cpu().numpy().astype(np.float64)
    return out * sc + c


def generate(model, s, meta, args, device, ns=None):
    """Assemble the test span from independent gapped chunks."""
    L, H = meta['seq_len'], meta['pred_len']
    gap = meta['gap']
    origin = meta['spans']['test'][0]
    n_test = meta['spans']['test'][1] - origin
    stride = args.gen_stride or meta.get('gen_stride') or H

    acc = np.zeros(n_test)
    cnt = np.zeros(n_test)
    chunks, starts = [], []
    k = 0
    while k * stride <= gap and k * stride < n_test:
        t0 = origin + k * stride
        h_end = t0 - gap
        h_beg = h_end - L
        if h_beg < 0:
            break
        if h_end > origin:                      # would need data from inside test
            break
        pred = forecast(model, s[h_beg:h_end], device, args.sample_norm, ns)
        a = k * stride
        b = min(a + H, n_test)
        acc[a:b] += pred[:b - a]
        cnt[a:b] += 1
        chunks.append(pred)
        starts.append(a)
        k += 1

    # The stride rarely divides the test span exactly, so a final chunk is laid
    # flush against the end. Its history requirement is n_test - H <= gap, which
    # is precisely the condition --gap 0 solves for, so whenever the gap was
    # chosen automatically this closes the tail.
    tail = n_test - H
    if cnt[-1] == 0 and tail >= 0 and tail <= gap:
        h_end = origin + tail - gap
        if h_end - L >= 0 and h_end <= origin:
            pred = forecast(model, s[h_end - L:h_end], device, args.sample_norm, ns)
            acc[tail:tail + H] += pred
            cnt[tail:tail + H] += 1
            chunks.append(pred)
            starts.append(tail)

    covered = int((cnt > 0).sum())
    built = np.full(n_test, np.nan)
    ok = cnt > 0
    built[ok] = acc[ok] / cnt[ok]
    return built, np.asarray(starts), chunks, dict(
        gap=gap, stride=int(stride), n_chunks=len(chunks), covered=covered,
        n_test=int(n_test), origin=int(origin),
        max_overlap=int(cnt.max()) if len(cnt) else 0)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', required=True, help='folder written by build_gapped.py')
    p.add_argument('--checkpoints', required=True)
    p.add_argument('--ckpt', default='best_e200')
    p.add_argument('--gen_stride', type=int, default=0,
                   help='0 uses the value recorded by build_gapped.py.')
    p.add_argument('--sample_norm', default=None, choices=['input', 'none'],
                   help='Defaults to whatever the run trained with.')
    p.add_argument('--out_dir', default=None)
    p.add_argument('--gpu', type=int, default=0)
    g4 = p.add_argument_group('reconstruction — put the detail back before comparing')
    g4.add_argument('--residual_source', default='val',
                    choices=['none', 'val', 'train+val', 'test'],
                    help='The generated series lives in the SMOOTHED domain, so '
                         'against raw test it would look distant for that reason '
                         'alone. This adds back z - smooth(z), borrowed from real '
                         'history, so the comparison is like-for-like. "none" '
                         'compares smoothed-to-smoothed instead; "test" is an '
                         'oracle and makes the gap circular.')
    g4.add_argument('--residual_scale', type=float, default=1.0)
    g4.add_argument('--residual_seed', type=int, default=42)
    g5 = p.add_argument_group('distribution gap')
    g5.add_argument('--gap_measure', action='store_true',
                    help='Run the two-sample distances after generating.')
    g5.add_argument('--gap_window', type=int, default=96)
    g5.add_argument('--gap_stride', type=int, default=1)
    g5.add_argument('--gap_samples', type=int, default=400)
    g5.add_argument('--gap_repeats', type=int, default=5)
    g5.add_argument('--gap_seed', type=int, default=0)
    g5.add_argument('--gap_refs', action='store_true')
    args = p.parse_args()

    meta = json.load(open(os.path.join(args.dir, 'meta.json')))
    if meta.get('kind') != 'gapped':
        raise SystemExit(f'{args.dir} was not written by build_gapped.py '
                         f'(kind={meta.get("kind")!r}).')
    cfg = json.load(open(os.path.join(args.checkpoints, 'config.json')))
    if args.sample_norm is None:
        args.sample_norm = cfg.get('sample_norm', 'input')
    out_dir = args.out_dir or os.path.join(args.dir, 'generated')
    os.makedirs(out_dir, exist_ok=True)

    L, H, gap = meta['seq_len'], meta['pred_len'], meta['gap']
    ns = argparse.Namespace(
        data=[meta['dataset']], dataset_path=cfg.get('dataset_path'),
        cache_dir=cfg.get('cache_dir'), channel=meta['channel'], features='M',
        target='OT', seq_len=L, pred_len=H, train_range=None, val_range=None,
        test_range=None, train_on=meta['settings'].get('train_on', 'train+val'),
        **{k: meta['settings'].get(k, d) for k, d in (
            ('smooth_window', 0), ('smooth_kernel', 'hann'),
            ('smooth_method', None), ('smooth_alpha', None), ('savgol_order', 2),
            ('smooth_causal', False), ('outlier_method', 'none'),
            ('outlier_window', 25), ('outlier_threshold', 3.0),
            ('outlier_quantile', 0.001), ('outlier_action', 'median'),
            ('anchor', 'none'), ('anchor_window', 96),
            ('anchor_scale', 'none'))})
    ns.normalized = bool(meta.get('normalized', False))
    if ns.dataset_path is None:
        ns.dataset_path = os.path.join(DEMOS_DIR, 'local_data')
    z, spans, chan_name, _, _ = load_channel(ns)
    # Identical preprocessing to build_gapped.py, replayed from meta.json — the
    # forecast history has to be built the way the training history was.
    s, bad = preprocess(z, ns)

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    mcfg = argparse.Namespace(**{k: cfg[k] for k in
                                 ('seq_len', 'pred_len', 'd_model', 'd_ff', 'n_heads',
                                  'd_layers', 'patch_len', 'stride', 'dropout',
                                  'QAM_start', 'QAM_end', 'query_independence',
                                  'store_attn', 'padding_patch')})
    model = build_model(mcfg, 1).to(device)
    ck = os.path.join(args.checkpoints, f'{args.ckpt}.pth')
    if not os.path.isfile(ck):
        have = sorted(f[:-4] for f in os.listdir(args.checkpoints) if f.endswith('.pth'))
        raise SystemExit(f'no checkpoint {ck}\navailable: {", ".join(have) or "none"}')
    model.load_state_dict(torch.load(ck, map_location=device))
    model.eval()

    print(f'{meta["dataset"]} ch{meta["channel"]} ({chan_name})  '
          f'seq_len={L} pred_len={H} gap={gap:,}', flush=True)
    print(f'  loaded {ck}  on {device}  (sample_norm={args.sample_norm})', flush=True)
    pp = (f'outliers {ns.outlier_method}' if ns.outlier_method != 'none' else 'no despike')
    pp += (f', smooth {ns.smooth_method or ns.smooth_kernel} {ns.smooth_window}'
           if (ns.smooth_window or 0) > 1 else ', no smoothing')
    print(f'  preprocessing replayed from meta.json: {pp}'
          + (f'  ({bad.sum():,} points despiked)' if bad.any() else ''), flush=True)
    if ns.normalized:
        print(f'  relative target: c = {ns.anchor}'
              + (f'(last {ns.anchor_window})' if ns.anchor == 'median_tail' else '')
              + f', s = {ns.anchor_scale}; each chunk is mapped back with '
                f'y = s*y\' + c from its own history', flush=True)

    built, starts, chunks, m = generate(model, s, meta, args, device, ns)
    origin, n_test = m['origin'], m['n_test']
    real_raw = z[origin:origin + n_test]
    real_sm = s[origin:origin + n_test]
    ok = ~np.isnan(built)

    m['chunk_mse'] = float(np.mean((built[ok] - real_sm[ok]) ** 2))
    m['raw_mse'] = float(np.mean((built[ok] - real_raw[ok]) ** 2))
    m['floor_mse'] = float(np.mean((real_sm[ok] - real_raw[ok]) ** 2))
    m['mean_baseline_mse'] = float(np.mean((real_raw[ok] - s[origin - L:origin].mean()) ** 2))
    per_chunk = [float(np.mean((c[:min(H, n_test - a)] -
                                real_sm[a:a + min(H, n_test - a)]) ** 2))
                 for c, a in zip(chunks, starts)]
    m['per_chunk_mse'] = per_chunk

    print(f'  {m["n_chunks"]} chunk(s) of {H} at stride {m["stride"]}'
          f'  -> {m["covered"]:,} of {n_test:,} test steps'
          + (f'  (max overlap {m["max_overlap"]}x)' if m['max_overlap'] > 1 else ''),
          flush=True)
    if m['covered'] < n_test:
        print(f'  ! {n_test - m["covered"]:,} test steps unreachable: chunk k needs '
              f'k*stride <= gap, and gap is {gap:,}. Rebuild with a larger --gap.',
              flush=True)
    print(f'  vs smoothed  MSE {m["chunk_mse"]:.4f}   (the model\'s own task)',
          flush=True)
    print(f'  vs raw       MSE {m["raw_mse"]:.4f}   floor {m["floor_mse"]:.4f}   '
          f'model adds {m["raw_mse"] - m["floor_mse"]:+.4f}', flush=True)
    print(f'  flat-mean baseline on the same span {m["mean_baseline_mse"]:.4f}',
          flush=True)
    m['horizon'] = int(gap)
    if per_chunk:
        print(f'  every chunk forecasts exactly {gap:,} steps ahead of its own '
              f'history; per-chunk MSE {min(per_chunk):.4f} .. {max(per_chunk):.4f}'
              f'  (first {per_chunk[0]:.4f}, last {per_chunk[-1]:.4f})', flush=True)

    t = np.arange(origin, origin + n_test)
    fig, axes = plt.subplots(3, 1, figsize=(16, 11))

    ax = axes[0]
    ax.plot(np.arange(len(z)), z, color='0.75', lw=0.35, label='raw')
    ax.plot(np.arange(len(s)), s, color='0.3', lw=0.5, label='smoothed')
    ax.plot(t[ok], built[ok], color='crimson', lw=0.8, label='generated test')
    shade(ax, spans, len(z))
    ax.set_title(f'{meta["dataset"]} ch{meta["channel"]} — generated test in place '
                 f'(gap={gap:,})', fontsize=11)
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(t, real_raw, color='0.7', lw=0.5, label='real test (raw)')
    ax.plot(t, real_sm, color='forestgreen', lw=1.0, ls='--', label='real test (smoothed)')
    ax.plot(t[ok], built[ok], color='crimson', lw=1.2, label='generated')
    for a in starts:
        ax.axvline(origin + a, color='0.85', lw=0.6, zorder=0)
    ax.set_xlim(origin, origin + n_test)
    ax.margins(x=0)
    ax.set_title(f'test span   vs smoothed {m["chunk_mse"]:.4f}   vs raw '
                 f'{m["raw_mse"]:.4f}   floor {m["floor_mse"]:.4f}   '
                 f'(baseline {m["mean_baseline_mse"]:.4f})', fontsize=11)
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(alpha=0.25)

    ax = axes[2]
    ax.plot([origin + a for a in starts], per_chunk, 'o-', color='crimson',
            lw=1.2, ms=4)
    ax.set_xlim(origin, origin + n_test)
    ax.set_xlabel('test position of the chunk')
    ax.set_ylabel('chunk MSE')
    ax.set_title(f'per-chunk error — every chunk forecasts the same {gap:,} steps '
                 f'ahead, so this is position, not horizon', fontsize=11)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    png = os.path.join(out_dir, 'gapped_test.png')
    fig.savefig(png, dpi=130)
    plt.close(fig)

    np.savetxt(os.path.join(out_dir, 'generated_test.csv'),
               np.stack([t, built, real_raw, real_sm], axis=1),
               delimiter=',', header='t,generated,real_raw,real_smoothed',
               comments='', fmt='%.6f')
    # --- reconstruction + distribution gap -------------------------------
    if args.gap_measure:
        if not ok.all():
            raise SystemExit('the test span is not fully covered, so the windows '
                             'the distances compare would straddle gaps. Rebuild '
                             'with a larger --gap.')
        resid = z - s                      # exactly what the smoothing removed
        if args.residual_source == 'none':
            full = built.copy()
            ref_real = real_sm
            how = 'none (smoothed-vs-smoothed)'
        else:
            src = {'val': spans[1], 'train+val': (spans[0][0], origin),
                   'test': (origin, origin + n_test)}[args.residual_source]
            pool_r = resid[src[0]:src[1]]
            if len(pool_r) >= n_test:
                r = pool_r[-n_test:]
                how = f'last {n_test:,} steps of {args.residual_source}'
            else:
                rng = np.random.default_rng(args.residual_seed)
                blk = max(1, H)
                nb = int(np.ceil(n_test / blk))
                st = rng.integers(0, max(1, len(pool_r) - blk), size=nb)
                r = np.concatenate([pool_r[i:i + blk] for i in st])[:n_test]
                how = f'{nb} bootstrap blocks of {blk} from {args.residual_source}'
            full = built + r * args.residual_scale
            ref_real = real_raw
        m['residual_source'] = args.residual_source
        m['residual_how'] = how
        m['reconstructed_mse'] = float(np.mean((full - ref_real) ** 2))
        m['reconstructed_std'] = float(full.std())
        m['real_std'] = float(ref_real.std())
        print(f'\n[gap] reconstruction: {how}'
              + ('   [ORACLE]' if args.residual_source == 'test' else ''), flush=True)
        print(f'      std real {m["real_std"]:.4f}  vs built {m["reconstructed_std"]:.4f}'
              f'   MSE {m["reconstructed_mse"]:.4f}', flush=True)

        # val is compared in the same domain as the reconstruction, or the
        # comparison would be measuring the smoothing rather than the forecast.
        zc = z.copy() if args.residual_source != 'none' else s.copy()
        m['gap'] = measure_gap(zc, spans, full, args,
                               os.path.join(out_dir, 'gapped_gap.png'),
                               origin=origin, covered=n_test)

    with open(os.path.join(out_dir, 'metrics.json'), 'w') as fh:
        json.dump(m, fh, indent=2)
    print(f'\n-> {png}\n-> {out_dir}/generated_test.csv\n-> {out_dir}/metrics.json',
          flush=True)


if __name__ == '__main__':
    main()
