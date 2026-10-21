#!/usr/bin/env python3
"""Does a temporal operator exist in gradient space?  h_{t+D,s} ~= A h_{t,s}

The question
------------
GREATS steers selection with a validation gradient. If the test distribution has
moved on, we would rather steer with the gradient the *future* data would
produce. So: is there a matrix A that carries a gradient forward in time?

The confounder, and how this rig removes it
-------------------------------------------
A gradient is indexed by two things, not one:

    g_{t,s} = grad_theta L(D_t ; theta_s)      t = data timestamp
                                               s = training stage

Fitting A on pairs (g_{t,s} -> g_{t+D,s+1}) would learn a mixture of temporal
evolution and training-stage evolution, and the second is a nuisance that will
not be present at deployment. So every pair here is formed at a FIXED
checkpoint: both gradients come from the same theta_s, and the only thing that
differs between them is the data block. That isolates the operator we want.

Whether A is then invariant across s is the second question, and it is answered
by fitting A_s per checkpoint and cross-evaluating every fit on every other
checkpoint.

The metric
----------
For held-out blocks,

    delta = cos(A h_t, h_{t+D})  -  cos(h_t, h_{t+D})

Positive means the transform made the current gradient more future-oriented than
it already was. The baseline term matters: if gradients barely drift over D,
cos(h_t, h_{t+D}) is already ~1 and there is no headroom for any A to win.

Variants compared
-----------------
    raw        A fit on the projected gradients as they are
    direction  A fit on unit-normalised features; magnitude is the least stable
               part across training stages and selection uses cosine anyway
    residual   A = I + UV', low rank k: assume val is already useful and only a
               few directions need moving. Reported with its own rank.
    adam       features are D_s g with D_s = 1/(sqrt(v_hat)+eps) from the saved
               optimizer state, i.e. the direction AdamW actually moves in
    stage      A_s fit per checkpoint (the others are fit on pooled pairs)

Usage
-----
    python grad_transform_test.py --dir ./gapped/ETTh1_c6 \
        --out ./gradxf/ETTh1_c6 --epochs 6 --n_ckpt 6 --block 64 --delta 1 --r 32
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

np.seterr(all='ignore')

import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model = _cats_train.build_model


# ---------------------------------------------------------------------------
# Random projection of the full gradient
# ---------------------------------------------------------------------------

def make_proj(params, r, seed, device):
    """One [numel, r] gaussian block per parameter tensor, built once.

    Materialised rather than regenerated per call: the same projection has to be
    used for every block and every checkpoint, or the features are not
    comparable. Scaled by 1/sqrt(r) so the projection is norm-preserving in
    expectation, which keeps the magnitude terms interpretable.
    """
    g = torch.Generator(device='cpu').manual_seed(seed)
    out, tot = [], 0
    for p in params:
        n = p.numel()
        out.append((torch.randn(n, r, generator=g) / np.sqrt(r)).to(device))
        tot += n
    return out, tot


def project(params, proj, precond=None):
    """[r] features from the current .grad of `params`, optionally preconditioned."""
    acc = None
    for i, p in enumerate(params):
        if p.grad is None:
            continue
        g = p.grad.reshape(-1)
        if precond is not None:
            g = g * precond[i].reshape(-1)
        v = g @ proj[i]
        acc = v if acc is None else acc + v
    return acc


def adam_precond(opt, params, eps=1e-8):
    """diag(1/(sqrt(v_hat)+eps)) per parameter, from the optimizer state.

    This is the coordinate scaling AdamW has already applied, so D_s g is the
    direction the model actually moves in — plausibly more stationary across
    training stages than the raw gradient, whose per-coordinate scale drifts.
    """
    out = []
    for p in params:
        st = opt.state.get(p, {})
        if 'exp_avg_sq' not in st:
            out.append(torch.ones_like(p))
            continue
        step = st.get('step', 1)
        step = float(step.item() if torch.is_tensor(step) else step)
        b2 = opt.param_groups[0]['betas'][1]
        vhat = st['exp_avg_sq'] / max(1e-12, 1 - b2 ** max(step, 1))
        out.append(1.0 / (vhat.sqrt() + eps))
    return out


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

@torch.enable_grad()
def _one(model, params, proj, X, Y, a, b, device, pred_len, pre):
    model.zero_grad(set_to_none=True)
    x = torch.from_numpy(X[a:b]).float().unsqueeze(-1).to(device)
    y = torch.from_numpy(Y[a:b]).float().unsqueeze(-1).to(device)
    nn.functional.mse_loss(model(x)[:, -pred_len:, :], y).backward()
    out = project(params, proj).detach().cpu().numpy()
    alt = project(params, proj, pre).detach().cpu().numpy() if pre is not None else None
    return out, alt


def block_features(model, opt, params, proj, X, Y, blocks, device, pred_len,
                   want_adam, split_half=True):
    """h[b] for every block, all at the SAME model state.

    `split_half` also returns the two half-block gradients. That is the control
    the whole experiment turns on: two halves of the SAME block share a
    timestamp, so cos(h_first, h_second) measures sampling noise alone. If that
    is no higher than cos(h_t, h_{t+D}), then adjacent blocks differ only by
    noise, there is no temporal signal to capture, and no operator — linear or
    otherwise — can do better than the identity. Blocks must be large enough for
    this control to be high before any A is worth fitting.
    """
    model.eval()                          # no dropout: the feature must be a
    r = proj[0].shape[1]                  # deterministic function of (block, ckpt)
    raw = np.zeros((len(blocks), r))
    adm = np.zeros_like(raw) if want_adam else None
    hf = np.zeros((len(blocks), 2, r)) if split_half else None
    pre = adam_precond(opt, params) if want_adam else None
    for bi, (a, b) in enumerate(blocks):
        v, w = _one(model, params, proj, X, Y, a, b, device, pred_len, pre)
        raw[bi] = v
        if want_adam:
            adm[bi] = w
        if split_half:
            m = (a + b) // 2
            hf[bi, 0] = _one(model, params, proj, X, Y, a, m, device, pred_len, None)[0]
            hf[bi, 1] = _one(model, params, proj, X, Y, m, b, device, pred_len, None)[0]
    model.zero_grad(set_to_none=True)
    model.train()
    return raw, adm, hf


# ---------------------------------------------------------------------------
# Fitting and scoring
# ---------------------------------------------------------------------------

def fit_A(Hin, Hout, lam):
    """Ridge least squares: argmin_A ||A Hin' - Hout'||^2 + lam||A||^2."""
    r = Hin.shape[1]
    G = Hin.T @ Hin + lam * np.eye(r)
    return np.linalg.solve(G, Hin.T @ Hout).T          # [r, r]


def fit_residual(Hin, Hout, lam, k):
    """A = I + UV' with rank k, fit on the residual Hout - Hin.

    The premise is that the validation gradient is already largely right and only
    needs nudging, so the operator is close to the identity and the correction
    lives in few directions.
    """
    R = Hout - Hin
    B = fit_A(Hin, R, lam)                              # full-rank residual
    U, S, Vt = np.linalg.svd(B, full_matrices=False)
    k = max(1, min(k, len(S)))
    Bk = (U[:, :k] * S[:k]) @ Vt[:k]
    return np.eye(Hin.shape[1]) + Bk


def unit(H):
    return H / (np.linalg.norm(H, axis=1, keepdims=True) + 1e-12)


def cos_rows(A, B):
    return (unit(A) * unit(B)).sum(1)


def score(A, Hin, Hout):
    """Held-out cosine before and after the transform."""
    base = cos_rows(Hin, Hout)
    got = cos_rows(Hin @ A.T, Hout)
    return float(base.mean()), float(got.mean()), float((got - base).mean())


# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', required=True, help='folder from build_gapped.py')
    p.add_argument('--out', required=True)
    p.add_argument('--sources', nargs='+', default=['real'],
                   help='Only real rows carry a timestamp, so synthetic sources '
                        'are excluded by default.')
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--n_ckpt', type=int, default=6)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--learning_rate', type=float, default=1e-4)
    p.add_argument('--block', type=int, default=64,
                   help='Rows averaged into one gradient. Controls ESTIMATOR '
                        'NOISE only — raise it until the same-time control is '
                        'clearly above the D=1 column.')
    p.add_argument('--block_stride', type=int, default=0,
                   help='Rows between consecutive block starts; 0 means --block '
                        '(disjoint). Set it BELOW --block to overlap the blocks, '
                        'which decouples the two things --block alone conflates: '
                        'the stride sets how many blocks (and therefore fit '
                        'pairs) exist and how far apart they sit in time, while '
                        '--block sets how clean each gradient is. Use --delta to '
                        'push the pair apart again: delta*stride >= block makes '
                        'the two members of a pair share no samples.')
    p.add_argument('--delta', type=int, default=1,
                   help='Blocks ahead: the "next timestamp" the operator maps to.')
    p.add_argument('--r', type=int, default=32, help='Projected feature dimension.')
    p.add_argument('--rank', type=int, default=4, help='k for the residual variant.')
    p.add_argument('--ridge', type=float, default=1e-3)
    p.add_argument('--holdout', type=float, default=0.3,
                   help='Fraction of blocks held out, taken from the END so the '
                        'evaluation is on later time than the fit.')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--no_control', action='store_true',
                   help='Skip the split-half noise control. It roughly doubles '
                        'feature-extraction cost and is the single most '
                        'informative number here, so only skip it knowingly.')
    p.add_argument('--gpu', type=int, default=0)
    # model
    p.add_argument('--d_model', type=int, default=256)
    p.add_argument('--d_ff', type=int, default=256)
    p.add_argument('--n_heads', type=int, default=16)
    p.add_argument('--d_layers', type=int, default=3)
    p.add_argument('--patch_len', type=int, default=24)
    p.add_argument('--stride', type=int, default=24)
    p.add_argument('--dropout', type=float, default=0.2)
    p.add_argument('--QAM_start', type=float, default=0.1)
    p.add_argument('--QAM_end', type=float, default=0.2)
    p.add_argument('--query_independence', action='store_true')
    p.add_argument('--store_attn', action='store_true')
    p.add_argument('--padding_patch', type=str, default='end')
    args = p.parse_args()

    meta = json.load(open(os.path.join(args.dir, 'meta.json')))
    L, H = meta['seq_len'], meta['pred_len']
    args.seq_len, args.pred_len = L, H
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)

    rows = []
    for s_ in args.sources:
        f = os.path.join(args.dir, f'{s_}.csv')
        if os.path.isfile(f):
            rows.append(pd.read_csv(f).iloc[:, 1:].values.astype(np.float32))
    D = np.concatenate(rows, 0)
    X, Y = D[:, :L], D[:, L:]
    n = len(X)

    # Blocks are consecutive rows, and rows are ordered by window start, so block
    # index is time order. Pairs are (b, b+delta) — same checkpoint, later data.
    bs = args.block_stride or args.block
    nb = max(0, (n - args.block) // bs + 1)
    blocks = [(i * bs, i * bs + args.block) for i in range(nb)]
    pairs = [(i, i + args.delta) for i in range(nb - args.delta)]
    overlap = max(0, args.block - args.delta * bs)
    cut = int(len(pairs) * (1 - args.holdout))
    tr, te = pairs[:cut], pairs[cut:]
    # Lambda is picked on an inner slice of the fit pairs, never on the held-out
    # set — otherwise the reported delta is a selection artefact.
    icut = int(len(tr) * 0.75)
    tr_in, tr_va = tr[:icut], tr[icut:]

    print(f'{meta["dataset"]} ch{meta["channel"]}  gap={meta.get("gap", "-")}  '
          f'{L}->{H}   {n:,} rows')
    sstr = meta['settings']['sample_stride']
    print(f'  {nb} blocks of {args.block} rows, stride {bs}'
          f'   delta={args.delta} -> {args.delta * bs * sstr:,} raw steps apart')
    if overlap > 0:
        print(f'  ! the two members of a pair share {overlap} of {args.block} rows '
              f'({overlap / args.block:.0%}) — that inflates every cosine. '
              f'Raise --delta to {int(np.ceil(args.block / bs))} to make them '
              f'disjoint.')
    print(f'  pairs: {len(tr)} fit ({len(tr_in)} inner / {len(tr_va)} for lambda)'
          f' / {len(te)} held out (later in time)')
    print(f'  projection r={args.r}, seed {args.seed}')
    per = len(tr) * max(1, args.n_ckpt) / (args.r ** 2)
    print(f'  fit pairs per free parameter of A: {per:.1f}'
          + ('   ! under 3 is badly underdetermined; lower --r or --block'
             if per < 3 else ''))

    model = build_model(args, 1).to(device)
    params = [q for q in model.parameters() if q.requires_grad]
    proj, P = make_proj(params, args.r, args.seed, device)
    print(f'  model {P:,} params -> {args.r} features'
          f'  ({sum(x.numel() for x in proj) * 4 / 1e6:.0f} MB projection)')

    opt = AdamW(model.parameters(), lr=args.learning_rate)
    steps = max(1, n // args.batch_size)
    marks = sorted(set(np.linspace(1, args.epochs * steps, args.n_ckpt).astype(int)))
    print(f'  {args.epochs} epochs x {steps} steps; features at steps '
          f'{", ".join(map(str, marks))}\n')

    feats, gstep = [], 0
    rng = np.random.default_rng(args.seed)
    for ep in range(args.epochs):
        order = rng.permutation(n)
        for bi in range(steps):
            idx = order[bi * args.batch_size:(bi + 1) * args.batch_size]
            x = torch.from_numpy(X[idx]).float().unsqueeze(-1).to(device)
            y = torch.from_numpy(Y[idx]).float().unsqueeze(-1).to(device)
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x)[:, -H:, :], y)
            loss.backward()
            opt.step()
            gstep += 1
            if gstep in marks:
                raw, adm, hf = block_features(model, opt, params, proj, X, Y,
                                              blocks, device, H, want_adam=True,
                                              split_half=not args.no_control)
                feats.append(dict(step=gstep, loss=float(loss.item()),
                                  raw=raw, adam=adm, half=hf))
                print(f'  step {gstep:>5}  loss {loss.item():.4f}  '
                      f'|h| median {np.median(np.linalg.norm(raw, axis=1)):.3e}',
                      flush=True)
    K = len(feats)

    # ---- how much do gradients drift at all? ----------------------------
    # --- is the block-to-block variation time, or is it noise? -----------
    print('\n=== signal vs noise: does similarity decay with SEPARATION? ===')
    Ds = [d for d in (1, 2, 4, 8, 16, 32) if d < nb]
    hdr = ''.join(('D=%d' % d).rjust(9) for d in Ds)
    print('   step   ' + hdr + '  same-time  shuffled')
    rng2 = np.random.default_rng(args.seed)
    sig = []
    for f in feats:
        U = unit(f['raw'])
        row = [(U[:-d] * U[d:]).sum(1).mean() for d in Ds]
        i, j = rng2.permutation(nb), rng2.permutation(nb)
        shuf = (U[i] * U[j]).sum(1).mean()
        ctl = np.nan
        if f['half'] is not None:
            ctl = cos_rows(f['half'][:, 0], f['half'][:, 1]).mean()
        sig.append((row[0], ctl))
        print('   %5d  ' % f['step'] + ''.join('%9.4f' % v for v in row)
              + '%11.4f%10.4f' % (ctl, shuf))
    if not args.no_control:
        bad = [s_ for s_, c in sig if not np.isnan(c) and c <= s_ + 0.02]
        print('\n   same-time = two halves of ONE block: pure sampling noise, no time.')
        print('   If it is not clearly ABOVE the D=1 column, block-to-block')
        print('   differences are noise and no operator can help.')
        if bad:
            print(f'   ! at {len(bad)} of {len(sig)} checkpoints the control is NOT '
                  f'above D=1 — raise --block until it is.')
        else:
            print('   -> control sits above D=1 everywhere: there is real temporal '
                  'structure to model.')

    print('\n=== baseline drift: cos(h_t, h_{t+D}) at each checkpoint ===')
    print('   step    cos(raw)   cos(direction)   cos(adam)   |h| ratio')
    for f in feats:
        a = np.array([f['raw'][i] for i, _ in pairs])
        b = np.array([f['raw'][j] for _, j in pairs])
        aa = np.array([f['adam'][i] for i, _ in pairs])
        bb = np.array([f['adam'][j] for _, j in pairs])
        nr = np.linalg.norm(b, axis=1) / (np.linalg.norm(a, axis=1) + 1e-12)
        print('  %5d %11.4f %16.4f %11.4f %11.3f'
              % (f['step'], cos_rows(a, b).mean(), cos_rows(unit(a), unit(b)).mean(),
                 cos_rows(aa, bb).mean(), np.median(nr)))

    def stack(f, key, idxs, norm):
        M = np.array([f[key][i] for i in idxs])
        return unit(M) if norm else M

    LAMBDAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]

    def pick_lambda(key, norm, kind, feats_):
        """Choose ridge on an inner split of the fit pairs."""
        best, bl = -9.0, LAMBDAS[0]
        for lam in LAMBDAS:
            Hi = np.concatenate([stack(f, key, [i for i, _ in tr_in], norm)
                                 for f in feats_])
            Ho = np.concatenate([stack(f, key, [j for _, j in tr_in], norm)
                                 for f in feats_])
            A = (fit_residual(Hi, Ho, lam, args.rank) if kind == 'residual'
                 else fit_A(Hi, Ho, lam))
            d = np.mean([score(A, stack(f, key, [i for i, _ in tr_va], norm),
                               stack(f, key, [j for _, j in tr_va], norm))[2]
                         for f in feats_])
            if d > best:
                best, bl = d, lam
        return bl

    variants = [('raw', 'raw', False, 'full'),
                ('direction', 'raw', True, 'full'),
                ('residual', 'raw', True, 'residual'),
                ('adam', 'adam', False, 'full'),
                ('adam-direction', 'adam', True, 'full')]

    results = {}
    print(f'\n=== shared A, fit on pooled pairs from all {K} checkpoints ===')
    print(f'   {"variant":<16} {"cos before":>11} {"cos after":>10} {"delta":>9}'
          f' {"lambda":>9}')
    for name, key, norm, kind in variants:
        lam = pick_lambda(key, norm, kind, feats)
        Hi = np.concatenate([stack(f, key, [i for i, _ in tr], norm) for f in feats])
        Ho = np.concatenate([stack(f, key, [j for _, j in tr], norm) for f in feats])
        A = (fit_residual(Hi, Ho, lam, args.rank) if kind == 'residual'
             else fit_A(Hi, Ho, lam))
        b_, g_, d_ = [], [], []
        for f in feats:
            r_ = score(A, stack(f, key, [i for i, _ in te], norm),
                       stack(f, key, [j for _, j in te], norm))
            b_.append(r_[0]); g_.append(r_[1]); d_.append(r_[2])
        results[name] = dict(before=float(np.mean(b_)), after=float(np.mean(g_)),
                             delta=float(np.mean(d_)), lam=lam,
                             per_ckpt=[float(v) for v in d_])
        flag = '  <-- helps' if np.mean(d_) > 0.01 else ''
        print(f'   {name:<16} {np.mean(b_):>11.4f} {np.mean(g_):>10.4f} '
              f'{np.mean(d_):>+9.4f} {lam:>9g}{flag}')

    # ---- stage-specific, and does it transfer? --------------------------
    print(f'\n=== stage-specific A_s, and transfer across checkpoints ===')
    print('   rows = A fit at this step, cols = evaluated at this step (delta)')
    for name, key, norm in (('direction', 'raw', True), ('adam-direction', 'adam', True)):
        lam = pick_lambda(key, norm, 'full', feats)
        As = []
        for f in feats:
            Hi = stack(f, key, [i for i, _ in tr], norm)
            Ho = stack(f, key, [j for _, j in tr], norm)
            As.append(fit_A(Hi, Ho, lam))
        M = np.zeros((K, K))
        for a_, A in enumerate(As):
            for b_, f in enumerate(feats):
                M[a_, b_] = score(A, stack(f, key, [i for i, _ in te], norm),
                                  stack(f, key, [j for _, j in te], norm))[2]
        print(f'\n   [{name}]        ' + ''.join(f'{f["step"]:>9}' for f in feats))
        for a_, f in enumerate(feats):
            print(f'   fit@{f["step"]:<11}' + ''.join(f'{v:>+9.4f}' for v in M[a_]))
        diag, off = np.diag(M).mean(), (M.sum() - np.trace(M)) / max(1, K * K - K)
        sim = np.zeros((K, K))
        for i in range(K):
            for j in range(K):
                sim[i, j] = (np.sum(As[i] * As[j]) /
                             (np.linalg.norm(As[i]) * np.linalg.norm(As[j]) + 1e-12))
        offsim = (sim.sum() - np.trace(sim)) / max(1, K * K - K)
        print(f'   own-checkpoint {diag:+.4f}   transferred {off:+.4f}   '
              f'A_s cosine similarity (off-diag) {offsim:.3f}')
        results[f'stage_{name}'] = dict(diag=float(diag), transfer=float(off),
                                        A_similarity=float(offsim),
                                        matrix=M.tolist())

    with open(os.path.join(args.out, 'results.json'), 'w') as fh:
        json.dump({'config': {k: getattr(args, k) for k in
                              ('block', 'delta', 'r', 'rank', 'ridge', 'epochs',
                               'n_ckpt', 'holdout', 'seed')},
                   'steps': [f['step'] for f in feats], 'results': results}, fh,
                  indent=2)
    save = dict(steps=np.array([f['step'] for f in feats]),
                raw=np.stack([f['raw'] for f in feats]),
                adam=np.stack([f['adam'] for f in feats]))
    if not args.no_control:
        save['half'] = np.stack([f['half'] for f in feats])
    np.savez_compressed(os.path.join(args.out, 'features.npz'), **save)
    print(f'\n-> {args.out}/results.json\n-> {args.out}/features.npz')

    best = max(results.items(), key=lambda kv: kv[1].get('delta', -9))
    print(f'\nverdict: best shared variant is "{best[0]}" at '
          f'{best[1].get("delta", 0):+.4f}')
    if best[1].get('delta', 0) < 0.01:
        print('  no variant meaningfully beats using h_t unchanged. Either the '
              'gradients barely drift over this delta (check the baseline cosines '
              'above — if they are near 1 there is nothing to gain), or the drift '
              'is not a linear function of h_t at this feature dimension.')


if __name__ == '__main__':
    main()
