"""Selection routines copied from GhostSuite.

Source:  https://github.com/Jiachen-T-Wang/GhostSuite
         ghostEngines/selection.py, commit 72ac352
Authors: Jiachen T. Wang and the GhostSuite contributors
Methods: GREATS (Wang et al., NeurIPS 2024) for the greedy rule;
         OPUS (https://github.com/gszfwsb/OPUS) for the stochastic one.

Both function bodies are verbatim, so they can be diffed against upstream.
Nothing here imports GhostSuite: this package runs without it. The copied code
is used under the licence below, which must stay with it.

MIT License

Copyright (c) 2025 Jiachen T. Wang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import numpy as np


def greedy_selection(scores: np.ndarray, interaction: np.ndarray, K: int):
    """Greedily pick ``K`` indices, subtracting each pick's interaction row from the remaining
    scores (the second-order GREATS redundancy penalty). Port of upstream ``greedy_selection``.

    Unlike the ``SelectionPolicy`` classes below — which the ``online_selection_step`` driver calls
    as ``select(scores)`` — this needs a candidate-candidate ``interaction`` (Gram) matrix, which is
    produced by the second-order GREATS scorer. It therefore lives here as a standalone function;
    wrapping it as a driver-pluggable redundancy-aware policy is deferred to the GramScorer
    absorption (a tracked follow-up)."""
    if K > len(scores):
        # Past exhaustion every score is -inf and argmax silently returns duplicate index 0.
        raise ValueError(f"greedy_selection: K={K} exceeds the {len(scores)} candidates.")
    scores = scores.copy().astype(np.float64)
    selected = []
    for _ in range(K):
        i = int(np.argmax(scores))
        selected.append(i)
        scores = scores - interaction[i, :]
        scores[i] = -np.inf
    return selected


def stochastic_greedy_selection(scores: np.ndarray, interaction: np.ndarray, K: int,
                                temperature: float = 1.0, rng=None):
    """Boltzmann variant of :func:`greedy_selection` (OPUS's default selection): each pick is
    *sampled* from ``softmax(remaining_scores / temperature)`` instead of argmax'd, then its
    interaction row is subtracted from the remaining scores. Port of upstream OPUS
    ``stochastic_greedy_selection`` (github.com/gszfwsb/OPUS), with two deliberate deviations:
    the max is always subtracted before ``exp`` (softmax-invariant; upstream only guards at
    ``max > 700``) and randomness comes from an injectable ``numpy.random.Generator`` instead of
    the global ``np.random`` state, so selections are reproducible per run."""
    if K > len(scores):
        raise ValueError(f"stochastic_greedy_selection: K={K} exceeds the {len(scores)} candidates.")
    if temperature <= 0:
        raise ValueError(f"stochastic_greedy_selection: temperature must be > 0, got {temperature}.")
    if rng is None:
        rng = np.random.default_rng()
    scores = scores.copy().astype(np.float64)
    available = np.ones(len(scores), dtype=bool)
    selected = []
    for _ in range(K):
        current = scores[available] / temperature
        probs = np.exp(current - np.max(current))
        total = probs.sum()
        if total == 0 or not np.isfinite(total):
            probs = np.full_like(probs, 1.0 / len(probs))
        else:
            probs = probs / total
        avail_idx = np.where(available)[0]
        pick = int(avail_idx[rng.choice(len(avail_idx), p=probs)])
        selected.append(pick)
        scores = scores - interaction[pick, :]
        available[pick] = False
    return selected
