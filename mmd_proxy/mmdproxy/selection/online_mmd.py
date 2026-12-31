"""MMD against a guiding batch, weighted by the model's current forecast error.

GREATS scores window i by sum_j <g_i, g_j>, which splits into size and direction:

    sum_j |g_i| |g_j| cos(g_i, g_j)

These arms keep that shape without a backward pass. Direction becomes the RBF
similarity of the normalised windows, and size becomes

    c = | per-channel  spread * |raw error| * |normalised input| |

the weight-gradient norm of a linear model on a normalised window, up to a
constant shared by the batch. The error is a forward pass of the live model.

    mmd_online         no weights: MMD to the guiding batch
    mmd_online_guide   guide windows weighted by c
    mmd_online_both    training windows weighted as well

The first two keep MMD's penalty for near-duplicates. The last cannot reuse the
RBF similarity as it is: it is never negative, so a large window would always
win even where GREATS would reject it. Each window's mean similarity to the
training corpus is subtracted first, and the highest scores are kept.

Guide windows whose input is flat are left out and not replaced.
"""
import numpy as np
import torch

from ..distance import greedy_subset, represent
from .selectors import GreatsSelector

WEIGHTS = ('none', 'guide', 'both')
EPS = 1e-5          # the backbones' own instance-normalisation constant


def rbf(A, B, gamma):
    A, B = np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64)
    d2 = (A**2).sum(1)[:, None] + (B**2).sum(1)[None] - 2*A @ B.T
    return np.exp(-gamma*np.maximum(d2, 0))


def moving(x):
    """[N] mask of windows whose input changes in at least one channel."""
    x = np.asarray(x)
    return (np.ptp(x, axis=1) > 1e-6).any(axis=-1)


def gradient_size(x, error):
    """[N] estimate from raw inputs [N, T, C] and raw errors [N, H, C]."""
    x, error = np.asarray(x, dtype=np.float64), np.asarray(error, dtype=np.float64)
    spread = np.sqrt(x.var(1) + EPS)
    normalised = np.linalg.norm(x - x.mean(1, keepdims=True), axis=1)/spread
    return np.linalg.norm(spread*np.linalg.norm(error, axis=1)*normalised, axis=1)


@torch.no_grad()
def forecast_error(model, x, y, device):
    """Raw prediction minus target, in eval mode, leaving the mode as it was."""
    was_train = model.training
    model.eval()
    out = model(x.float().to(device))[:, -y.shape[1]:, :] - y.float().to(device)
    model.train(was_train)
    return out.cpu().double().numpy()


class OnlineMMDSelector(GreatsSelector):
    """Same warmup, guiding batches and seeds as `greats`; only the rule differs."""

    def __init__(self, weight='none', ratio=0.5, guiding_size=32, start_step=100,
                 pause=0, guide_mode='random', seed=0):
        if weight not in WEIGHTS:
            raise ValueError(f'unknown weight {weight!r}; have {WEIGHTS}')
        super().__init__(ratio, guiding_size=guiding_size, start_step=start_step,
                         pause=pause, guide_mode=guide_mode, seed=seed)
        self.weight = weight
        self.name = 'mmd_online' + ('' if weight == 'none' else f'_{weight}')
        self.flat_guides = self.empty_guide_steps = 0

    def _score_and_select(self, model, batch, ctx):
        idx, scores = self.choose(model, batch, self._guide.sample(), ctx)
        if idx is None:
            self.empty_guide_steps += 1
            return self._warm.select_batch(model, batch, None, ctx)
        return idx, scores

    def choose(self, model, batch, guide, ctx):
        """(kept indices, scores), or (None, None) if every guide window is flat."""
        x, y = batch[0], batch[1][:, -ctx.pred_len:]
        gx, gy = guide[0], guide[1][:, -ctx.pred_len:]
        keep = moving(gx.cpu().numpy())
        self.flat_guides += int((~keep).sum())
        if not keep.any():
            return None, None
        mask = torch.as_tensor(keep)
        gx, gy = gx[mask], gy[mask]
        if ctx.cfg.distance['on'] != 'xy':
            raise ValueError('mmd_online compares whole windows; set distance.on to xy')
        rep = lambda a, b: represent(torch.cat([a, b], 1).cpu().double().numpy(), ctx.repr_name)
        R, T, gamma = rep(x, y), rep(gx, gy), ctx.kernel()
        w, c = np.full(len(T), 1/len(T)), None
        if self.weight != 'none':
            error = forecast_error(model, torch.cat([x, gx]), torch.cat([y, gy]), ctx.device)
            size = gradient_size(torch.cat([x, gx]).cpu().numpy(), error)
            if not np.isfinite(size).all():
                raise ValueError('nonfinite forecast error')
            c, g = size[:len(x)], size[len(x):]
            if g.sum() > 0:
                w = g/g.sum()
        score = rbf(R, T, gamma) @ w
        k = max(1, min(int(round(self.ratio*len(x))), len(x)))
        if self.weight == 'both':
            score = c*(score - rbf(R, ctx.pool_repr()[0], gamma).mean(1))
            picked = np.argsort(-score, kind='stable')[:k]
        elif k == 1:
            picked = [int(np.argmax(score))]
        else:
            picked = greedy_subset(R, T, k, gamma, a=score)['order']
        return torch.as_tensor(np.array(picked), dtype=torch.long), score

    def info(self):
        out = super().info()
        out.pop('diversity_weight')
        return dict(out, weight=self.weight, flat_guides=self.flat_guides,
                    empty_guide_steps=self.empty_guide_steps)
