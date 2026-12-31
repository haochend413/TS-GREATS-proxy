"""Online MMD against a guiding batch, weighted by the live model's error."""
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from mmdproxy.config import Config, load_doc
from mmdproxy.distance import represent, select as mmd_select
from mmdproxy.models import build_model
from mmdproxy.selection.base import Context
from mmdproxy.selection.online_mmd import forecast_error, gradient_size
from mmdproxy.selection.selectors import build_selector

ARMS = ('mmd_online', 'mmd_online_guide', 'mmd_online_both')


def windows(n, seed, scale=1.):
    g = torch.Generator().manual_seed(seed)
    return tuple(scale*torch.randn(n, 48, 1, generator=g) for _ in 'xy')


class Data:
    def __init__(self, xy): self.xy = xy
    def __len__(self): return len(self.xy[0])
    def __getitem__(self, i): return self.xy[0][i], self.xy[1][i]


def context(val):
    pool = torch.cat(windows(40, 9), 1).numpy()
    bundle = mock.Mock(val=Data(val), pred_len=48)
    bundle.windows.side_effect = lambda role, **_: pool
    return Context(bundle=bundle, cfg=Config(load_doc('configs/smoke.json')),
                   device='cpu', gamma=.01, pred_len=48)


class OnlineMMDTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = build_model({'name': 'dlinear'}, 1, 48, 48)
        self.batch, self.guide = windows(12, 1), windows(8, 2)

    def choose(self, arm, guide=None, batch=None):
        return build_selector(arm, .5).choose(self.model, batch or self.batch,
                                              guide or self.guide, context(self.guide))

    def test_size_estimate_is_a_linear_models_weight_gradient(self):
        # One linear map on the normalised window, output rescaled, MSE loss.
        x, y = windows(5, 3, .3)
        W = torch.randn(48, 48, requires_grad=True)
        sizes, errors = [], []
        for a, b in zip(x[..., 0], y[..., 0]):
            s = (a.var(unbiased=False) + 1e-5).sqrt()
            e = W @ ((a - a.mean())/s)*s + a.mean() - b
            sizes.append(float(torch.autograd.grad((e**2).mean(), W)[0].norm()))
            errors.append(e.detach())
        got = gradient_size(x.numpy(), torch.stack(errors)[..., None].numpy())
        np.testing.assert_allclose(got/got[0], np.array(sizes)/sizes[0], rtol=1e-4)

    def test_unweighted_is_plain_mmd_to_the_guiding_batch(self):
        idx, _ = self.choose('mmd_online')
        R, T = (represent(torch.cat(b, 1).double().numpy(), 'revin') for b in (self.batch, self.guide))
        np.testing.assert_array_equal(np.sort(idx), mmd_select(R, T, .5, .01)['positions'])

    def test_flat_guide_windows_change_nothing(self):
        flat = (torch.full((9, 48, 1), .7), windows(9, 5)[1])
        mixed = tuple(torch.cat(p) for p in zip(flat, self.guide))
        for arm in ARMS:
            with self.subTest(arm=arm):
                np.testing.assert_array_equal(self.choose(arm, mixed)[0], self.choose(arm)[0])
                self.assertEqual(self.choose(arm, flat), (None, None))

    def test_a_dominant_guide_window_takes_over_only_when_weighted(self):
        big = (self.guide[0].clone(), self.guide[1].clone())
        for t in big:
            t[1:] *= 1e-3
        alone = tuple(t[:1] for t in big)
        np.testing.assert_allclose(self.choose('mmd_online_guide', big)[1],
                                   self.choose('mmd_online_guide', alone)[1], rtol=1e-3)
        self.assertGreater(np.abs(self.choose('mmd_online', big)[1]
                                  - self.choose('mmd_online', alone)[1]).max(), 1e-3)

    def test_scoring_leaves_the_model_alone(self):
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        for training in (True, False):
            self.model.train(training)
            for arm in ARMS:
                self.assertEqual(len(np.unique(self.choose(arm)[0])), 6)
                self.assertEqual(self.model.training, training)
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in self.model.state_dict().items()))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        e = forecast_error(self.model, *self.batch, 'cpu')
        self.assertAlmostEqual(float((e**2).mean()),
                               float(F.mse_loss(self.model(self.batch[0]), self.batch[1])), places=5)

    def test_shares_greats_warmup_and_guides_and_survives_an_all_flat_guide(self):
        ctx = context(self.guide)
        runs = {a: build_selector(a, .5, options={'start_step': 2, 'guiding_size': 4}) for a in ('greats',)+ARMS}
        for s in runs.values():
            s.start_run(ctx)
        for step in range(4):
            got = {a: s.select_batch(self.model, self.batch, step, ctx)[0] for a, s in runs.items()}
            for a in ARMS:
                self.assertEqual(runs[a]._guide.last_indices, runs['greats']._guide.last_indices)
                if step < 2:
                    np.testing.assert_array_equal(got[a], got['greats'])
        flat = context((torch.ones(8, 48, 1), torch.ones(8, 48, 1)))
        s = build_selector('mmd_online', .5, options={'start_step': 0, 'guiding_size': 4})
        s.start_run(flat)
        self.assertEqual(len(s.select_batch(self.model, self.batch, 0, flat)[0]), 6)
        self.assertEqual(s.info()['empty_guide_steps'], 1)


if __name__ == '__main__':
    unittest.main()
