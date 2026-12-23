import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from mmdproxy.models.dlinear import Model
from mmdproxy.selection.ghost import score_batch
from mmdproxy.selection.overlap import OverlapProbe
from mmdproxy.selection.selectors import GreatsSelector, MMDPoolSelector


class OverlapTests(unittest.TestCase):
    def test_global_ranking_with_short_last_chunk_preserves_training_state(self):
        torch.manual_seed(7)
        model = Model(8, 4, 1)
        pool = list(zip(torch.randn(14, 8, 1), torch.randn(14, 4, 1)))
        ctx = SimpleNamespace(device='cpu', seed=7, pred_len=4,
                              bundle=SimpleNamespace(train=pool, val=pool[:5]))
        selector = GreatsSelector(guiding_size=3)
        with patch.object(MMDPoolSelector, 'select_pool', return_value=(np.arange(7), None)):
            probe = OverlapProbe(model, selector, ctx, '.', batch_size=6)
        batch = torch.utils.data.default_collate(pool)
        row, _, _ = score_batch(model, batch, probe.guide, 4, 'cpu')
        for param in model.parameters():
            param.grad = torch.ones_like(param)
        rng = torch.get_rng_state()
        probe.observe(model, 10)
        np.testing.assert_array_equal(probe.selections[0], torch.argsort(row, descending=True)[:7])
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        for param in model.parameters():
            self.assertTrue(torch.equal(param.grad, torch.ones_like(param)))
