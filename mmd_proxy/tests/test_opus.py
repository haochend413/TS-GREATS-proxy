"""The OPUS arm against exact per-sample gradients, and through a real run."""
import types
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdproxy.models import build_model
from mmdproxy.selection import ghost
from mmdproxy.selection.base import Context
from mmdproxy.selection.opus import OpusSelector, layer_scales, scores_and_gram
from mmdproxy.selection.ghostsuite import (greedy_selection,
                                           stochastic_greedy_selection)
from mmdproxy.selection.selectors import build_selector

CATS = {'name': 'cats', 'd_model': 16, 'd_ff': 16, 'n_heads': 2, 'd_layers': 1,
        'patch_len': 24, 'stride': 24, 'dropout': 0.0}


class Twice(nn.Module):
    """One Linear used twice, so its gradient has cross-call terms."""
    def __init__(self):
        super().__init__()
        self.f = nn.Linear(48, 48)

    def forward(self, x):
        z = x.transpose(1, 2)
        return self.f(torch.tanh(self.f(z))).transpose(1, 2)


def windows(n, channels, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, 48, channels, generator=g),
            torch.randn(n, 48, channels, generator=g))


def stepped(model, channels):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for s in range(3):
        x, y = windows(8, channels, 50 + s)
        opt.zero_grad()
        F.mse_loss(model(x), y).backward()
        opt.step()
    return opt


class Guide:
    def __init__(self, ds): self.ds = ds
    def __len__(self): return len(self.ds[0])
    def __getitem__(self, i): return self.ds[0][i], self.ds[1][i]


class OpusTests(unittest.TestCase):
    def test_matches_exact_gradients(self):
        N, M = 6, 4
        cases = [('dlinear', build_model({'name': 'dlinear'}, 2, 48, 48), 2),
                 ('cats', build_model(CATS, 3, 48, 48), 3), ('twice', Twice(), 1)]
        for name, model, C in cases:
            with self.subTest(model=name):
                opt = stepped(model, C)
                model.eval()
                tr, gu = windows(N, C, 1), windows(M, C, 2)
                _, caches, shape = ghost.score_batch(model, tr, gu, 48, 'cpu')
                mods = [c.module for c in caches.values()
                        if isinstance(c.module, nn.Linear)]
                scales, _ = layer_scales(opt, mods)
                # The parameter-input call (CATS's queries) is skipped by design.
                skip = {id(c.module) for c in caches.values()
                        if any(a is None for a in c.A_list)}
                for mid in skip:
                    caches.pop(mid)
                row, gram = scores_and_gram(caches, *shape, scales)
                mods = [m for m in mods if id(m) not in skip]
                x, y = torch.cat([tr[0], gu[0]]), torch.cat([tr[1], gu[1]])
                want_r, want_g = 0., 0.
                per = []
                for i in range(N + M):
                    model.zero_grad()
                    (F.mse_loss(model(x[i:i+1]), y[i:i+1]) / (N + M)).backward()
                    per.append([m.weight.grad.flatten().clone() for m in mods])
                for j, m in enumerate(mods):
                    G = torch.stack([p[j] for p in per])
                    T = G[:N] * scales[id(m)]
                    want_r = want_r + T @ G[N:].mean(0)
                    want_g = want_g + T @ T.T
                self.assertLess(float((row - want_r).norm() / want_r.norm()), 1e-3)
                self.assertLess(float((gram - want_g).norm() / want_g.norm()), 1e-3)

    def test_layer_scale_formula(self):
        m = nn.Linear(3, 5)
        opt = torch.optim.Adam(m.parameters(), lr=.01, betas=(.8, .9))
        for _ in range(2):
            opt.zero_grad(); m(torch.ones(1, 3)).sum().backward(); opt.step()
        scales, steps = layer_scales(opt, [m])
        c = .01 * .2 * (1 - .9**2)**.5 / (1 - .8**2)
        self.assertAlmostEqual(steps[id(m)], c)
        self.assertAlmostEqual(scales[id(m)], c / 15**.5)
        with self.assertRaisesRegex(ValueError, 'optimizer'):
            layer_scales(None, [m])

    def test_rules(self):
        s = np.array([3., 2.9, 1.])
        gram = np.array([[2., 2., 0.], [2., 2., 0.], [0., 0., 1.]])
        self.assertEqual(greedy_selection(s, gram, 2), [0, 2])
        self.assertEqual(stochastic_greedy_selection(
            s, gram, 2, 1e-6, np.random.default_rng(0)), [0, 2])
        self.assertEqual(OpusSelector(method='topk')._choose(s, gram, 2), [0, 1])
        # Rescaling the objective leaves the default choice unchanged.
        a = OpusSelector(seed=3)._choose(s, gram, 2)
        b = OpusSelector(seed=3)._choose(s * 1e-9, gram * 1e-9, 2)
        self.assertEqual(a, b)
        self.assertEqual(len(OpusSelector()._choose(np.ones(4), np.zeros((4, 4)), 2)), 2)
        for bad in ({'method': 'x'}, {'temperature': 0}, {'preconditioner': 'x'},
                    {'temperature_unit': 'x'}):
            with self.assertRaises(ValueError):
                OpusSelector(**bad)

    def run_arm(self, name, model, steps=4, **kw):
        opt = stepped(model, 1)
        ctx = Context(bundle=types.SimpleNamespace(val=Guide(windows(9, 1, 7))), cfg=None,
                      pred_len=48, device='cpu', lr=1e-3, optimizer=opt)
        sel = build_selector(name, .5, 0, dict(guiding_size=4, start_step=2, **kw))
        sel.start_run(ctx)
        out = [sel.select_batch(model, windows(8, 1, s), s, ctx) for s in range(steps)]
        return sel, out

    def test_arm_budget_warmup_and_reproducibility(self):
        torch.manual_seed(0)
        model = build_model({'name': 'dlinear'}, 1, 48, 48)
        state = {k: v.clone() for k, v in model.state_dict().items()}
        runs = []
        for name in ('opus', 'opus', 'greats'):
            model.load_state_dict(state)
            runs.append(self.run_arm(name, model))
        for idx, _ in runs[0][1]:
            self.assertEqual(len(set(idx.tolist())), 4)
        for (a, _), (b, _) in zip(runs[0][1], runs[1][1]):
            self.assertEqual(a.tolist(), b.tolist())
        for s in (0, 1):                                  # same warmup as greats
            self.assertEqual(runs[0][1][s][0].tolist(), runs[2][1][s][0].tolist())
        self.assertEqual(runs[0][0]._guide.last_indices, runs[2][0]._guide.last_indices)
        info = runs[0][0].info()
        self.assertEqual((info['name'], info['warm_steps'], info['active_steps']),
                         ('opus', 2, 2))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_unscorable_model_falls_back_to_random(self):
        class Conv(nn.Module):
            def __init__(self):
                super().__init__(); self.c = nn.Conv1d(1, 1, 1)
            def forward(self, x): return self.c(x.transpose(1, 2)).transpose(1, 2)
        with mock.patch('builtins.print'):
            sel, out = self.run_arm('opus', Conv())
        self.assertEqual(sel.fallback_steps, 2)
        self.assertTrue(all(len(i) == 4 for i, _ in out))


if __name__ == '__main__':
    unittest.main()
