"""Ghost-gradient scoring: how much does each training window help the target?

This is the gradient side of the experiment — the thing MMD subset selection is
being tested as a proxy for. For a batch of training windows and a small guiding
batch drawn from the target, it computes

    S[i, j] = < grad_theta L(train_i) , grad_theta L(guide_j) >

for every pair, without ever materialising a per-sample gradient. That is the
"ghost" part, and it is what makes the score affordable inside a training loop:

  * one forward and one backward over `cat([train, guide])`, so the guide's
    gradient is obtained in the same pass as the training batch's;
  * for an `nn.Linear`, the per-sample weight gradient is the outer product
    `A_i^T B_i` of its input activation and its output loss-gradient, so the
    inner product of two samples' gradients is `<A_i^T B_i, A_j^T B_j>` — which
    is computed from the compressed `[H_in, H_out]` factors rather than from the
    gradients themselves;
  * for an `nn.LayerNorm` the same holds with the normalised input in place of
    the raw one.

A window's score is the mean of its row of S: the average alignment between the
update it would produce and the update the target wants. Keeping the top-k by
that score is first-order GREATS, the variant used by default here. The full
second-order rule adds the diversity term below.

The method is GREATS (Wang et al., NeurIPS 2024). GhostSuite, by the same
authors (https://github.com/Jiachen-T-Wang/GhostSuite), is the reference this
was checked against. Its engine is not used directly because it assumes every
scored layer's input has a batch axis, which CATS's learned queries do not.

Diversity
---------
Top-k by row mean is happy to keep k near-copies of one useful window. With
`diversity_weight > 0` the picks are made greedily and every pick discounts the
remaining scores by their gradient similarity to what was already taken:

    score  <-  lr * S_tr_guide.mean(1)
    after picking i:  score -= diversity_weight * lr^2 * S_tr_tr[i]

with `lr` the current step's learning rate, as in GhostSuite. This is the same
shape of correction the repulsion term makes in kernel
herding — worth knowing, since the two sides of this experiment then differ in
what they measure similarity *in*, not in the structure of the selection rule.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCORED_LAYERS = (nn.Linear, nn.LayerNorm)


class _LayerCache:
    __slots__ = ('module', 'A_list', 'B_pairs')

    def __init__(self, module):
        self.module = module
        self.A_list = []     # per forward call: Tensor | None (None = param input)
        self.B_pairs = []    # (call_idx, B), appended by output hooks in backward order


def _is_param_input(t):
    """True when the input is a model parameter, not a data tensor.

    CATS feeds learned query tokens through the same `nn.Linear` it feeds patches
    through. Those calls have no per-sample structure at all, so they are marked
    and skipped rather than reshaped into nonsense.
    """
    return t.is_leaf and t.requires_grad


def register_hooks(model):
    """Attach the capture hooks. Returns (handles, caches); remove the handles.

    The output-gradient hook is registered on the output *tensor* rather than on
    the module, which is what makes a module called several times per forward
    unambiguous: each call's B lands against its own call index instead of being
    matched to an A by position.
    """
    handles, caches = [], {}
    for mod in model.modules():
        if not isinstance(mod, SCORED_LAYERS):
            continue
        if not any(p.requires_grad for p in mod.parameters(recurse=False)):
            continue
        mid = id(mod)
        caches[mid] = _LayerCache(mod)

        def _pre(m, args, _mid=mid):
            inp = args[0]
            caches[_mid].A_list.append(None if _is_param_input(inp) else inp.detach())

        def _fwd(m, args, output, _mid=mid):
            ci = len(caches[_mid].A_list) - 1
            if caches[_mid].A_list[ci] is None:
                return
            out = output if isinstance(output, torch.Tensor) else None
            if out is None or not out.requires_grad:
                return
            out.register_hook(
                lambda grad, ci=ci, _mid=_mid: caches[_mid].B_pairs.append((ci, grad.detach())))

        handles.append(mod.register_forward_pre_hook(_pre))
        handles.append(mod.register_forward_hook(_fwd))
    return handles, caches


def _to_bth(tensor, B_total, n_vars):
    """Reshape a captured activation to [B_total, T, H], or say it cannot be.

    Two layouts occur: `[B_total, ...]` for layers applied to whole windows, and
    `[B_total * n_vars, ...]` for the channel-flattened inner layers, where the
    channel axis is folded into T.
    """
    d0, H = tensor.shape[0], tensor.shape[-1]
    if d0 == B_total:
        return tensor.reshape(B_total, tensor.numel() // (B_total * H), H), True
    if n_vars > 1 and d0 == B_total * n_vars:
        T_per = tensor.numel() // (d0 * H)
        return tensor.reshape(B_total, n_vars * T_per, H), True
    return None, False


def _xhat(A, eps):
    m = A.mean(-1, keepdim=True)
    v = A.var(-1, unbiased=False, keepdim=True)
    return (A - m) / (v + eps).sqrt()


def _pair_factors(mod, A, B):
    """The per-sample gradient factor for one layer: [B, D], so G G'^T is the
    gradient inner product. `None` when the layer is not one this can score."""
    if isinstance(mod, nn.Linear):
        C = torch.einsum('bth,btk->bhk', A, B).reshape(len(A), -1)
    elif isinstance(mod, nn.LayerNorm):
        C = (B * _xhat(A, mod.eps)).sum(1)
    else:
        return None
    if mod.bias is not None:
        C = torch.cat([C, B.sum(1)], dim=1)
    return C


@torch.no_grad()
def cross_scores(caches, B_tr, B_gu, n_vars):
    """[B_tr, B_gu] gradient inner products, summed over every scored layer."""
    B_total = B_tr + B_gu
    S = None
    for cache in caches.values():
        b_by_ci = dict(cache.B_pairs)
        for ci, A in enumerate(cache.A_list):
            B = None if A is None else b_by_ci.get(ci)
            if B is None:
                continue
            A_n, ok_a = _to_bth(A, B_total, n_vars)
            B_n, ok_b = _to_bth(B, B_total, n_vars)
            if not (ok_a and ok_b):
                continue
            G = _pair_factors(cache.module, A_n, B_n)
            if G is None:
                continue
            S_l = G[:B_tr] @ G[B_tr:].T
            S = S_l if S is None else S + S_l
    return S


@torch.no_grad()
def self_scores(caches, B_tr, B_gu, n_vars):
    """[B_tr, B_tr] gradient inner products among the training windows."""
    B_total = B_tr + B_gu
    S = None
    for cache in caches.values():
        b_by_ci = dict(cache.B_pairs)
        for ci, A in enumerate(cache.A_list):
            B = None if A is None else b_by_ci.get(ci)
            if B is None:
                continue
            A_n, ok_a = _to_bth(A, B_total, n_vars)
            B_n, ok_b = _to_bth(B, B_total, n_vars)
            if not (ok_a and ok_b):
                continue
            G = _pair_factors(cache.module, A_n[:B_tr], B_n[:B_tr])
            if G is None:
                continue
            S_l = G @ G.T
            S = S_l if S is None else S + S_l
    return S


@torch.no_grad()
def greedy_diverse_topk(row_scores, S_tr_tr, k, lr, diversity_weight):
    """Top-k with each pick discounting its neighbours' scores. See the module
    docstring: `diversity_weight=1.0` is GhostSuite's `greedy_selection` applied to
    (lr * scores, lr^2 * Gram)."""
    scores = (lr * row_scores).clone()
    mask = torch.ones(len(scores), dtype=torch.bool, device=scores.device)
    penalty = diversity_weight * (lr ** 2)
    picked = []
    for _ in range(k):
        i = int(scores.masked_fill(~mask, float('-inf')).argmax().item())
        picked.append(i)
        mask[i] = False
        scores = scores - penalty * S_tr_tr[i]
    return torch.tensor(picked, dtype=torch.long, device=scores.device)


def score_batch(model, train_batch, guide_batch, pred_len, device):
    """Per-window scores for one training batch against one guiding batch.

    Returns (row_scores [B_tr], caches, n_vars) with `row_scores=None` when the
    model exposes no layer this can score. Leaves the model's gradients zeroed
    and its train/eval mode as it found them — the caller's optimiser step must
    not inherit the scoring pass's backward.
    """
    was_train = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    bx_tr, by_tr = train_batch[0], train_batch[1]
    bx_gu, by_gu = guide_batch[0], guide_batch[1]
    B_tr, B_gu = bx_tr.shape[0], bx_gu.shape[0]
    n_vars = bx_tr.shape[2]

    bx_all = torch.cat([bx_tr.float().to(device), bx_gu.float().to(device)], dim=0)
    by_all = torch.cat([by_tr.float().to(device), by_gu.float().to(device)], dim=0)

    handles, caches = register_hooks(model)
    out = model(bx_all)[:, -pred_len:, :]
    F.mse_loss(out, by_all[:, -pred_len:, :]).backward()
    for h in handles:
        h.remove()
    model.zero_grad(set_to_none=True)
    if was_train:
        model.train()

    S = cross_scores(caches, B_tr, B_gu, n_vars)
    return (None if S is None else S.mean(dim=1)), caches, (B_tr, B_gu, n_vars)


def select(model, train_batch, guide_batch, pred_len, device, ratio,
           diversity_weight=0.0, lr=1e-4):
    """(indices kept, per-window scores) for one batch. Indices are into the batch.

    `(None, None)` when this model exposes no layer the ghost trick can score —
    the caller has to decide what to do instead, and the only fair answer is a
    random keep of the same size. Returning the whole batch here (which this did
    once) makes the arm quietly train on `1/ratio` times as many windows per
    step as the control it is measured against, so its result stops being about
    selection at all.

    `scores` is returned even when it did not decide the selection, because the
    per-window score is the quantity this whole experiment correlates against the
    MMD side — it is the payload, not a diagnostic.
    """
    row, caches, (B_tr, B_gu, n_vars) = score_batch(
        model, train_batch, guide_batch, pred_len, device)
    k = max(1, min(int(round(ratio * B_tr)), B_tr))
    if row is None:
        return None, None
    if diversity_weight > 0.0:
        S_tr_tr = self_scores(caches, B_tr, B_gu, n_vars)
        idx = (greedy_diverse_topk(row, S_tr_tr, k, lr, diversity_weight)
               if S_tr_tr is not None
               else torch.topk(row, k=k, largest=True).indices)
    else:
        idx = torch.topk(row, k=k, largest=True).indices
    return idx.cpu(), row.detach().cpu().numpy().astype(np.float64)
