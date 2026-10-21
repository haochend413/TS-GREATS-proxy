"""Stage 4 — do the two rules rank the same windows?

This is the most direct form of the question, and the cheapest. `train` answers
it downstream — two arms, two test losses — where a difference has to survive
optimiser noise, seed noise and epoch selection before it is visible. This asks
it upstream, on the quantity itself.

For one batch of training windows, at one state of the model:

    greats score   s_i = mean_j < grad L(window_i), grad L(guide_j) >, the
                   gradient alignment GREATS ranks by
    mmd score      a_i = mean_j k(window_i, target_j), the kernel attraction
                   herding ranks by — computed with the same bandwidth
                   everything else in the experiment uses
    herding rank   what greedy selection over the batch actually keeps, which
                   differs from top-k by a_i because of the repulsion term

and then: how correlated are the two rankings, and how much do the two top-k
sets overlap, against the overlap a random keep would produce?

Repeated over many batches, and over several model states, because the answer is
allowed to move: gradient alignment is a property of where the model currently
is, and distributional closeness is not. A proxy that holds at initialisation
and decays by epoch 10 is a different finding from one that holds throughout,
and the sweep over `--states` is what separates them.

`--from` names the run whose checkpoints supply the model states. The default is
the `random` arm, whose trajectory is not itself the product of either selection
rule — probing along `greats`'s own trajectory would ask whether GREATS agrees
with MMD on the windows GREATS's own past choices led it to.
"""

import collections
import os

import numpy as np
import torch
from scipy import stats

from ..distance import finite_rows, herding_rank, represent
from ..models import build_model
from ..selection.ghost import score_batch
from ..selection.selectors import GuidingPool
from ..training.loop import make_loader
from . import io


def _batch_windows(batch, seq_len, pred_len, on):
    x, y = batch[0], batch[1]
    W = torch.cat([x, y[:, -pred_len:]], dim=1).detach().to('cpu', torch.float64).numpy()
    if on == 'x':
        return W[:, :seq_len]
    if on == 'y':
        return W[:, seq_len:]
    return W


def _agreement(g, m, k, why=None):
    """Rank correlation and top-k overlap between two scores over one batch.

    Returns None when the batch cannot produce a correlation, and records the
    reason. A constant score is the common one and is a property of the data,
    not a bug: a coarsely quantised sensor (SWaT's AIT401 takes 63 distinct
    values over 400 windows) gives every window in a batch the same kernel
    attraction, and there is no ranking to correlate against.
    """
    ok = np.isfinite(g) & np.isfinite(m)
    if ok.sum() < 4:
        if why is not None:
            why['too_few_finite'] += 1
        return None
    g, m = g[ok], m[ok]
    if np.allclose(g, g[0]):
        if why is not None:
            why['constant_gradient_score'] += 1
        return None
    if np.allclose(m, m[0]):
        if why is not None:
            why['constant_mmd_score'] += 1
        return None
    k = max(1, min(k, len(g)))
    top_g = set(np.argsort(-g)[:k].tolist())
    top_m = set(np.argsort(-m)[:k].tolist())
    return {
        'spearman': float(stats.spearmanr(g, m).statistic),
        'pearson': float(stats.pearsonr(g, m).statistic),
        'kendall': float(stats.kendalltau(g, m).statistic),
        'topk_overlap': len(top_g & top_m) / k,
        'chance': k / len(g),
        'n': int(len(g)),
    }


def _summary(rows, key):
    vals = [r[key] for r in rows if r and key in r and np.isfinite(r[key])]
    if not vals:
        return None
    v = np.asarray(vals)
    return {'mean': float(v.mean()), 'std': float(v.std()),
            'median': float(np.median(v)),
            'q10': float(np.quantile(v, 0.1)), 'q90': float(np.quantile(v, 0.9)),
            'n_batches': int(len(v))}


def _states(cfg, bundle, out_dir, from_arm, want, device):
    """[(label, model)] — the model states to probe at.

    `init` is a freshly initialised model; any other entry is an epoch number,
    loaded from `from_arm`'s checkpoints. Epochs that were never trained are
    reported as missing rather than silently skipped, because "the proxy decays
    with training" and "we only ever looked at epoch 1" are different claims.
    """
    out, missing = [], []
    for label in want:
        model = build_model(cfg.model, bundle.enc_in, bundle.seq_len,
                            bundle.pred_len, device=device).to(device)
        if str(label) == 'init':
            out.append(('init', model))
            continue
        p = os.path.join(out_dir, 'runs', from_arm, f'e{int(label)}.pth')
        if not os.path.exists(p):
            missing.append(int(label))
            continue
        model.load_state_dict(torch.load(p, map_location=device))
        out.append((f'epoch{int(label)}', model))
    if missing:
        print(f'  no checkpoint for epochs {missing} in runs/{from_arm} — '
              'skipped. Train that arm first, or pass different --states.',
              flush=True)
    if not out:
        raise SystemExit(f'no model state to probe: runs/{from_arm} has no '
                         'checkpoints and --states did not include "init".')
    return out


def run(cfg, bundle, out_dir, from_arm=None, states=('init', 1, 5), n_batches=40,
        device=None, seed=0):
    io.ensure(out_dir)
    device = device or torch.device(
        f'cuda:{cfg.training["gpu"]}' if torch.cuda.is_available() else
        ('mps' if torch.backends.mps.is_available() else 'cpu'))
    d = cfg.distance
    ratio = cfg.selection['ratio']
    from_arm = from_arm or f'random_seed{cfg.seeds[0]}'

    gamma = (float(d['gamma']) if d.get('gamma') is not None else None)
    gap = io.read(cfg.shared_dir, 'gap.json')
    if gap:
        gamma = float(gap['gamma'])
    R_val, _ = finite_rows(represent(
        bundle.windows('val', on=d['on'], pool=d['pool']), d['repr']))
    targets = {'val': R_val}
    if gamma is None:
        from ..distance import shared_gamma
        R, _ = finite_rows(represent(bundle.windows('train', on=d['on'],
                                                    pool=d['pool']), d['repr']))
        gamma = shared_gamma([R, targets['val']], d['seed'])
    print(f'  gamma = {gamma:.6g}   probing {n_batches} batches per state',
          flush=True)

    guide_opts = cfg.arm_options('greats')
    guide = GuidingPool(bundle.val, guide_opts.get('guiding_size', 32),
                        guide_opts.get('guide_mode', 'random'), seed)

    out = {'fingerprint': cfg.fingerprint(), 'gamma': float(gamma),
           'repr': d['repr'], 'on': d['on'], 'ratio': ratio,
           'from': from_arm, 'n_batches': n_batches, 'states': {}}

    for label, model in _states(cfg, bundle, out_dir, from_arm, states, device):
        loader = make_loader(bundle.train, cfg.training['batch_size'],
                             shuffle=True, drop_last=True, indexed=False,
                             seed=seed)
        rows = {'val': [], 'herding_val': []}
        why = collections.Counter()
        for i, batch in enumerate(loader):
            if i >= n_batches:
                break
            g, _, _ = score_batch(model, batch, guide.sample(), bundle.pred_len,
                                  device)
            if g is None:
                raise SystemExit(
                    f'model {cfg.model["name"]!r} exposes no nn.Linear or '
                    'nn.LayerNorm leaf that the ghost-gradient scorer can read, '
                    'so there is no GREATS score to compare against.')
            g = g.detach().cpu().numpy().astype(np.float64)
            W = _batch_windows(batch, bundle.seq_len, bundle.pred_len, d['on'])
            R, keep = finite_rows(represent(W, d['repr']))
            if len(R) < 8:
                continue
            gg = g[keep]
            k = max(1, int(round(ratio * len(R))))
            from ..distance import attraction
            a = attraction(R, targets['val'], gamma)
            row = _agreement(gg, a, k, why)
            if row:
                rows['val'].append(row)
            # Herding within the batch is what `mmd_batch` actually keeps, so
            # the comparison against it is the one that matches a deployed rule
            # rather than a score.
            h = herding_rank(R, targets['val'], k, gamma)['rank_score']
            row = _agreement(gg, h, k)
            if row:
                rows['herding_val'].append(row)

        out['states'][label] = {
            key: {m: _summary(v, m) for m in
                  ('spearman', 'pearson', 'kendall', 'topk_overlap', 'chance')}
            for key, v in rows.items()}
        out['states'][label]['unusable_batches'] = dict(why)
        s = out['states'][label]['val']
        sp, ov, ch = s.get('spearman'), s.get('topk_overlap'), s.get('chance')
        if sp is None:
            # Every batch was unusable. Reported, not raised: the training that
            # produced these checkpoints is already on disk, and losing a sweep
            # to a diagnostic print would be far more expensive than the
            # diagnostic is worth.
            reasons = ', '.join(f'{k}={v}' for k, v in sorted(why.items())) or 'none'
            print(f'  {label:<10} no usable batch ({reasons}) — this corpus has '
                  'no score spread to correlate', flush=True)
        else:
            print(f'  {label:<10} greats vs mmd(val): spearman '
                  f'{sp["mean"]:+.3f}+-{sp["std"]:.3f}   '
                  f'top-{int(ratio * 100)}% overlap {ov["mean"]:.3f} '
                  f'(chance {ch["mean"]:.3f})', flush=True)

    p = io.write(out_dir, 'probe.json', out)
    print(f'\nprobe -> {p}', flush=True)
    return out
