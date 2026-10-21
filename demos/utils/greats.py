import torch
import torch.nn as nn
import torch.nn.functional as F


class _LayerCache:
    __slots__ = ('module', 'A_list', 'B_pairs')

    def __init__(self, module: nn.Module):
        self.module  = module
        self.A_list  = []
        self.B_pairs = []


_SCORED_LAYERS = (nn.Linear, nn.LayerNorm)


def _is_param_input(t: torch.Tensor) -> bool:
    return t.is_leaf and t.requires_grad


def _register_scoring_hooks(model: nn.Module):
    handles: list = []
    caches: dict  = {}

    for mod in model.modules():
        if not isinstance(mod, _SCORED_LAYERS):
            continue
        if not any(p.requires_grad for p in mod.parameters(recurse=False)):
            continue

        mid = id(mod)
        caches[mid] = _LayerCache(mod)

        def _pre(m, args, _mid=mid):
            inp = args[0]
            caches[_mid].A_list.append(
                None if _is_param_input(inp) else inp.detach()
            )

        def _fwd(m, args, output, _mid=mid):
            ci = len(caches[_mid].A_list) - 1
            if caches[_mid].A_list[ci] is None:
                return
            out = output if isinstance(output, torch.Tensor) else None
            if out is None or not out.requires_grad:
                return

            def _save_b(grad, ci=ci, _mid=_mid):
                caches[_mid].B_pairs.append((ci, grad.detach()))

            out.register_hook(_save_b)

        handles.append(mod.register_forward_pre_hook(_pre))
        handles.append(mod.register_forward_hook(_fwd))

    return handles, caches


def _to_bth(tensor: torch.Tensor, B_total: int, n_vars: int):
    d0, H = tensor.shape[0], tensor.shape[-1]

    if d0 == B_total:
        T = tensor.numel() // (B_total * H)
        return tensor.reshape(B_total, T, H), True

    if n_vars > 1 and d0 == B_total * n_vars:
        T_per = tensor.numel() // (d0 * H)
        return tensor.reshape(B_total, n_vars * T_per, H), True

    return None, False


@torch.no_grad()
def _compute_scores(caches, B_tr, B_gu, n_vars):
    B_total = B_tr + B_gu
    S = None

    for cache in caches.values():
        mod = cache.module
        b_by_ci = {}
        for ci, B in cache.B_pairs:
            b_by_ci[ci] = B

        for ci, A in enumerate(cache.A_list):
            if A is None:
                continue
            B = b_by_ci.get(ci)
            if B is None:
                continue

            A_n, ok_a = _to_bth(A, B_total, n_vars)
            B_n, ok_b = _to_bth(B, B_total, n_vars)
            if not (ok_a and ok_b):
                continue

            A_tr, A_gu = A_n[:B_tr], A_n[B_tr:]
            B_tr_, B_gu_ = B_n[:B_tr], B_n[B_tr:]

            if isinstance(mod, nn.Linear):
                C_tr = torch.einsum('bth,btk->bhk', A_tr, B_tr_).reshape(B_tr, -1)
                C_gu = torch.einsum('bth,btk->bhk', A_gu, B_gu_).reshape(B_gu, -1)
                S_l  = C_tr @ C_gu.T
                if mod.bias is not None:
                    S_l = S_l + B_tr_.sum(1) @ B_gu_.sum(1).T

            elif isinstance(mod, nn.LayerNorm):
                def _xhat(A):
                    m = A.mean(-1, keepdim=True)
                    v = A.var(-1, unbiased=False, keepdim=True)
                    return (A - m) / (v + mod.eps).sqrt()
                xh_tr = _xhat(A_tr)
                xh_gu = _xhat(A_gu)
                G_tr = (B_tr_ * xh_tr).sum(1)
                G_gu = (B_gu_ * xh_gu).sum(1)
                S_l  = G_tr @ G_gu.T
                if mod.bias is not None:
                    S_l = S_l + B_tr_.sum(1) @ B_gu_.sum(1).T
            else:
                continue

            S = S_l if S is None else (S + S_l)

    return S


def select_by_ghost(
    model,
    train_batch,
    guide_batch,
    pred_len,
    device,
    selection_ratio,
    model_forward=None,
):
    """1-pass GREATS scoring.

    model_forward: callable(model, bx_all, by_all, bxm_all, bym_all) -> [B_total, pred_len, C]
    If None, defaults to model(bx_all)[:, -pred_len:, :] (works for simple models).
    """
    was_train = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    bx_tr, by_tr, bxm_tr, bym_tr = train_batch
    bx_gu, by_gu, bxm_gu, bym_gu = guide_batch

    B_tr   = bx_tr.shape[0]
    B_gu   = bx_gu.shape[0]
    n_vars = bx_tr.shape[2]

    bx_tr  = bx_tr.float().to(device)
    by_tr  = by_tr.float().to(device)
    bxm_tr = bxm_tr.float().to(device)
    bym_tr = bym_tr.float().to(device)
    bx_gu  = bx_gu.float().to(device)
    by_gu  = by_gu.float().to(device)
    bxm_gu = bxm_gu.float().to(device)
    bym_gu = bym_gu.float().to(device)

    bx_all  = torch.cat([bx_tr,  bx_gu],  dim=0)
    by_all  = torch.cat([by_tr,  by_gu],  dim=0)
    bxm_all = torch.cat([bxm_tr, bxm_gu], dim=0)
    bym_all = torch.cat([bym_tr, bym_gu], dim=0)

    if model_forward is None:
        def model_forward(m, bx, by, bxm, bym):
            return m(bx)[:, -pred_len:, :]

    handles, caches = _register_scoring_hooks(model)
    out_all = model_forward(model, bx_all, by_all, bxm_all, bym_all)
    tgt_all = by_all[:, -pred_len:, :]
    F.mse_loss(out_all, tgt_all).backward()
    for h in handles:
        h.remove()
    model.zero_grad(set_to_none=True)

    S = _compute_scores(caches, B_tr, B_gu, n_vars)
    if S is None:
        sel_idx = torch.arange(B_tr, device=device)
    else:
        k = max(1, min(int(round(selection_ratio * B_tr)), B_tr))
        sel_idx = torch.topk(S.mean(dim=1), k=k, largest=True).indices

    if was_train:
        model.train()

    def _sel(t):
        return t[sel_idx.cpu()] if isinstance(t, torch.Tensor) else t

    selected_batch = (_sel(bx_tr.cpu()), _sel(by_tr.cpu()), _sel(bxm_tr.cpu()), _sel(bym_tr.cpu()))
    return sel_idx, selected_batch


# ---------------------------------------------------------------------------
# Loss-based guiding subselection (shared by train_greats_lossselect*.py)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _per_sample_loss(model, batch, pred_len, device, model_forward=None):
    """Per-sample MSE loss for a batch, without disturbing model.training state.

    model_forward: callable(model, bx, by, bxm, bym) -> [B, pred_len, C].
    If None, defaults to model(bx)[:, -pred_len:, :].
    """
    was_train = model.training
    model.eval()

    bx, by, bxm, bym = batch
    bx  = bx.float().to(device)
    by  = by.float().to(device)
    bxm = bxm.float().to(device)
    bym = bym.float().to(device)

    if model_forward is None:
        def model_forward(m, bx, by, bxm, bym):
            return m(bx)[:, -pred_len:, :]

    out = model_forward(model, bx, by, bxm, bym)
    tgt = by[:, -pred_len:, :]
    loss = ((out - tgt) ** 2).mean(dim=tuple(range(1, out.dim())))   # [B]

    if was_train:
        model.train()
    return loss.cpu()


def _select_top_loss(batch, losses, k: int):
    """Keep the k samples with the highest loss."""
    k = min(k, losses.shape[0])
    idx = torch.topk(losses, k=k, largest=True).indices

    def _sel(t):
        return t[idx] if isinstance(t, torch.Tensor) else t

    bx, by, bxm, bym = batch
    return (_sel(bx), _sel(by), _sel(bxm), _sel(bym))


def _select_top_loss_with_idx(batch, losses, k: int):
    """Like _select_top_loss, but also returns the (local, within-pool) positions
    that were selected — needed to map back to underlying dataset indices."""
    k = min(k, losses.shape[0])
    idx = torch.topk(losses, k=k, largest=True).indices

    def _sel(t):
        return t[idx] if isinstance(t, torch.Tensor) else t

    bx, by, bxm, bym = batch
    return (_sel(bx), _sel(by), _sel(bxm), _sel(bym)), idx


@torch.no_grad()
def _full_dataset_losses(model, dataset, pred_len, device, batch_size=256, model_forward=None):
    """Per-sample MSE loss for every sample in `dataset` (e.g. the whole guiding/
    validation split), in dataset-index order.

    Uses its own shuffle=False DataLoader so the returned tensor's position i
    corresponds directly to dataset index i.
    """
    was_train = model.training
    model.eval()

    if model_forward is None:
        def model_forward(m, bx, by, bxm, bym):
            return m(bx)[:, -pred_len:, :]

    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    losses = []
    for bx, by, bxm, bym in loader:
        bx  = bx.float().to(device)
        by  = by.float().to(device)
        bxm = bxm.float().to(device)
        bym = bym.float().to(device)
        out = model_forward(model, bx, by, bxm, bym)
        tgt = by[:, -pred_len:, :]
        l = ((out - tgt) ** 2).mean(dim=tuple(range(1, out.dim())))
        losses.append(l.cpu())

    if was_train:
        model.train()
    return torch.cat(losses)


# ---------------------------------------------------------------------------
# S-matrix + guide-stat logging (shared by train_greats_lossselect_savematrix.py)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _guide_raw_grad_norms(caches, B_tr, B_gu, n_vars):
    """L2 norm of each guide sample's raw (un-normalised) gradient vector.

    Same construction as _compute_scores but without the final normalisation,
    so norms reflect true gradient magnitudes.
    Returns a CPU FloatTensor of shape [B_gu], or zeros if no layers captured.
    """
    B_total = B_tr + B_gu
    gu_parts: list = []

    for cache in caches.values():
        mod     = cache.module
        b_by_ci = {ci: B for ci, B in cache.B_pairs}

        for ci, A in enumerate(cache.A_list):
            if A is None:
                continue
            B = b_by_ci.get(ci)
            if B is None:
                continue
            A_n, ok_a = _to_bth(A, B_total, n_vars)
            B_n, ok_b = _to_bth(B, B_total, n_vars)
            if not (ok_a and ok_b):
                continue

            A_gu_ = A_n[B_tr:].float()
            B_gu_ = B_n[B_tr:].float()

            if isinstance(mod, nn.Linear):
                gu_parts.append(
                    torch.einsum('bth,btk->bhk', A_gu_, B_gu_).reshape(B_gu, -1))
                if mod.bias is not None:
                    gu_parts.append(B_gu_.sum(1))
            elif isinstance(mod, nn.LayerNorm):
                def _xhat(X, _eps=mod.eps):
                    m = X.mean(-1, keepdim=True)
                    v = X.var(-1, unbiased=False, keepdim=True)
                    return (X - m) / (v + _eps).sqrt()
                gu_parts.append((B_gu_ * _xhat(A_gu_)).sum(1))
                if mod.bias is not None:
                    gu_parts.append(B_gu_.sum(1))

    if not gu_parts:
        return torch.zeros(B_gu)
    G_gu = torch.cat(gu_parts, dim=1)   # [B_gu, D] — raw, un-normalised
    return G_gu.norm(dim=1).cpu()        # [B_gu]


def select_and_return_s(
    model, train_batch, guide_batch, pred_len, device, selection_ratio, model_forward=None,
):
    """Like select_by_ghost but also returns the raw S matrix + guide stats.

    Returns: sel_idx, selected_batch, S, row_scores, guide_losses, guide_grad_norms
    """
    was_train = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    bx_tr, by_tr, bxm_tr, bym_tr = train_batch
    bx_gu, by_gu, bxm_gu, bym_gu = guide_batch

    B_tr   = bx_tr.shape[0]
    B_gu   = bx_gu.shape[0]
    n_vars = bx_tr.shape[2]

    bx_tr  = bx_tr.float().to(device)
    by_tr  = by_tr.float().to(device)
    bxm_tr = bxm_tr.float().to(device)
    bym_tr = bym_tr.float().to(device)
    bx_gu  = bx_gu.float().to(device)
    by_gu  = by_gu.float().to(device)
    bxm_gu = bxm_gu.float().to(device)
    bym_gu = bym_gu.float().to(device)

    bx_all  = torch.cat([bx_tr,  bx_gu],  dim=0)
    by_all  = torch.cat([by_tr,  by_gu],  dim=0)
    bxm_all = torch.cat([bxm_tr, bxm_gu], dim=0)
    bym_all = torch.cat([bym_tr, bym_gu], dim=0)

    if model_forward is None:
        def model_forward(m, bx, by, bxm, bym):
            return m(bx)[:, -pred_len:, :]

    handles, caches = _register_scoring_hooks(model)
    out_all = model_forward(model, bx_all, by_all, bxm_all, bym_all)
    tgt_all = by_all[:, -pred_len:, :]
    F.mse_loss(out_all, tgt_all).backward()
    for h in handles:
        h.remove()
    model.zero_grad(set_to_none=True)

    # Per-guide-sample MSE loss
    with torch.no_grad():
        out_gu = out_all[B_tr:].detach()
        tgt_gu = tgt_all[B_tr:].detach()
        guide_losses = ((out_gu - tgt_gu) ** 2).mean(dim=tuple(range(1, out_gu.dim())))   # [B_gu]

    guide_grad_norms = _guide_raw_grad_norms(caches, B_tr, B_gu, n_vars)

    S = _compute_scores(caches, B_tr, B_gu, n_vars)
    if S is None:
        sel_idx    = torch.arange(B_tr, device=device)
        row_scores = torch.zeros(B_tr, device=device)
    else:
        k          = max(1, min(int(round(selection_ratio * B_tr)), B_tr))
        row_scores = S.mean(dim=1)
        sel_idx    = torch.topk(row_scores, k=k, largest=True).indices

    if was_train:
        model.train()

    def _sel(t):
        return t[sel_idx.cpu()] if isinstance(t, torch.Tensor) else t

    selected_batch = (_sel(bx_tr.cpu()), _sel(by_tr.cpu()), _sel(bxm_tr.cpu()), _sel(bym_tr.cpu()))
    return sel_idx, selected_batch, S, row_scores, guide_losses, guide_grad_norms


class _GuideIndexTracker:
    """Recovers the underlying dataset index of each sample in a guiding pool
    batch, by mirroring _GuidingPool's exact sampling cadence.

    _GuidingPool draws from a shuffle=False, drop_last=False DataLoader over
    the guiding dataset, either cycling through it sequentially or (if
    guiding_fixed) always returning the same fixed slice. Both cases are
    fully deterministic, so the underlying index of every sample in a pool
    batch can be recovered purely from a running position counter — no need
    to touch the dataset or DataLoader.

    Must be advanced with next_pool_indices() exactly once per
    guiding_pool.sample() call, in the same order, to stay in sync.
    """

    def __init__(self, args, dataset_len: int):
        self._n   = dataset_len
        self._pos = 0
        self._fixed_idx = None

        if getattr(args, 'guiding_fixed', False):
            bs = args.guiding_size
            if getattr(args, 'guiding_from_end', False):
                start = max(0, self._n - bs)
                self._fixed_idx = list(range(start, self._n))
            else:
                self._fixed_idx = list(range(0, min(bs, self._n)))

    def next_pool_indices(self, batch_len: int) -> list:
        if self._fixed_idx is not None:
            return list(self._fixed_idx[:batch_len])
        if self._pos >= self._n:
            self._pos = 0
        start = self._pos
        end   = min(start + batch_len, self._n)
        idx   = list(range(start, end))
        self._pos = end
        return idx
