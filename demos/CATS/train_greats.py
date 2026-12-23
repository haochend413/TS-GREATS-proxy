import sys
import os
import copy
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import OneCycleLR

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from model import Model
from data_provider import multi_data_provider, univariate_data_provider, downsample_dataset, shuffle_dataset, add_range_args, add_loader_args
from torch.utils.data import ConcatDataset, Subset


def _channel_subset(ds, channels: list):
    """Return a Subset keeping only the specified channel indices."""
    # Channel selection now happens inside UnivariateTSFMDataset (see
    # data_provider/dataset.py), so it travels with the dataset and reaches
    # val.py too. This call is kept only so older scripts keep importing; when
    # the provider already filtered, filtering again would be wrong.
    if getattr(ds, "channels_applied", False):
        return ds
    if isinstance(ds, ConcatDataset):
        filtered = [_channel_subset(sub, channels) for sub in ds.datasets]
        result = ConcatDataset(filtered)
        result.enc_in = 1
        return result
    C, N = ds.C, ds.N
    valid = sorted(c for c in channels if 0 <= c < C)
    if not valid:
        raise ValueError(f'--channels {channels}: none are valid for a dataset with C={C} channels')
    indices = [w * C + c for w in range(N) for c in valid]
    result = Subset(ds, indices)
    result.enc_in = 1
    return result
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location('cats_train', os.path.join(MODEL_DIR, 'train.py'))
_cats_train = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cats_train)
build_model     = _cats_train.build_model
training_step   = _cats_train.training_step
_val_loss       = _cats_train._val_loss
_Tee            = _cats_train._Tee
_random_select  = _cats_train._random_select


def _data_provider(args, flag, data_attr='data'):
    if getattr(args, 'univariate', False):
        ds, loader = univariate_data_provider(args, flag, data_attr)
    else:
        ds, loader = multi_data_provider(args, flag, data_attr)

    if flag == 'train' and getattr(args, 'random', False):
        seed = getattr(args, 'downsample_seed', 42)
        ds = shuffle_dataset(ds, seed)
        loader = torch.utils.data.DataLoader(
            ds,
            batch_size  = args.batch_size,
            shuffle     = not getattr(args, "no_shuffle", False),
            num_workers = getattr(args, 'num_workers', 0),
            drop_last   = True,
        )

    ratio = getattr(args, 'downsample', None)
    if flag == 'train' and ratio is not None and ratio < 1.0:
        seed = getattr(args, 'downsample_seed', 42)
        ds = downsample_dataset(ds, ratio, seed)
        loader = torch.utils.data.DataLoader(
            ds,
            batch_size  = args.batch_size,
            shuffle     = not getattr(args, "no_shuffle", False),
            num_workers = getattr(args, 'num_workers', 0),
            drop_last   = True,
        )

    channels = getattr(args, 'channels', None)
    if channels is not None and getattr(args, 'univariate', False):
        ds = _channel_subset(ds, channels)
        loader = torch.utils.data.DataLoader(
            ds,
            batch_size  = args.batch_size,
            shuffle     = (flag == 'train') and not getattr(args, "no_shuffle", False),
            num_workers = getattr(args, 'num_workers', 0),
            drop_last   = (flag == 'train'),
        )

    return ds, loader


# ---------------------------------------------------------------------------
# Layer cache
# ---------------------------------------------------------------------------

class _LayerCache:
    __slots__ = ('module', 'A_list', 'B_pairs')

    def __init__(self, module: nn.Module):
        self.module  = module
        self.A_list  = []   # per forward call: Tensor | None (None = param input, skip)
        self.B_pairs = []   # (call_idx, B): appended by output.register_hook in backward order


# ---------------------------------------------------------------------------
# Hook registration
# ---------------------------------------------------------------------------

_SCORED_LAYERS = (nn.Linear, nn.LayerNorm)


def _is_param_input(t: torch.Tensor) -> bool:
    """True when the input is a model parameter (leaf + requires_grad), not a data tensor."""
    return t.is_leaf and t.requires_grad


def _register_scoring_hooks(model: nn.Module):
    """Attach forward-pre and output hooks to all Linear / LayerNorm leaves.

    Forward-pre hook: captures the input activation A for each call.
      - Parameter inputs (e.g. CATS's W_P(dummies)) are marked None and skipped.
    Output hook (via output.register_hook): captures the loss-gradient B at the
      exact computation-graph node, eliminating module-level ordering ambiguity
      for modules called multiple times.

    Returns:
        handles  – list of hook handles; call h.remove() on each after the pass.
        caches   – dict[id(module) -> _LayerCache]
    """
    handles: list = []
    caches: dict  = {}

    for mod in model.modules():
        if not isinstance(mod, _SCORED_LAYERS):
            continue
        if not any(p.requires_grad for p in mod.parameters(recurse=False)):
            continue

        mid = id(mod)
        caches[mid] = _LayerCache(mod)

        # --- pre-hook: capture A ---
        def _pre(m, args, _mid=mid):
            inp = args[0]
            caches[_mid].A_list.append(
                None if _is_param_input(inp) else inp.detach()
            )

        # --- forward-hook: register per-node output.register_hook for B ---
        def _fwd(m, args, output, _mid=mid):
            ci = len(caches[_mid].A_list) - 1
            if caches[_mid].A_list[ci] is None:
                return                              # param input — no B hook
            out = output if isinstance(output, torch.Tensor) else None
            if out is None or not out.requires_grad:
                return

            def _save_b(grad, ci=ci, _mid=_mid):
                caches[_mid].B_pairs.append((ci, grad.detach()))

            out.register_hook(_save_b)

        handles.append(mod.register_forward_pre_hook(_pre))
        handles.append(mod.register_forward_hook(_fwd))

    return handles, caches


# ---------------------------------------------------------------------------
# Score computation
# ---------------------------------------------------------------------------

def _to_bth(tensor: torch.Tensor, B_total: int, n_vars: int):
    """Reshape tensor to [B_total, T, H] for unified score computation.

    Handles:
      [B_total, ...]           – first dim is batch (W_P on data, etc.)
      [B_total * n_vars, ...]  – first dim is batch * channels (inner layers)

    Returns (reshaped, True) or (None, False).
    """
    d0, H = tensor.shape[0], tensor.shape[-1]

    if d0 == B_total:
        T = tensor.numel() // (B_total * H)
        return tensor.reshape(B_total, T, H), True

    if n_vars > 1 and d0 == B_total * n_vars:
        # merge channel dimension into the T axis
        T_per = tensor.numel() // (d0 * H)
        return tensor.reshape(B_total, n_vars * T_per, H), True

    return None, False


@torch.no_grad()
def _compute_scores(
    caches: dict,
    B_tr:   int,
    B_gu:   int,
    n_vars: int,
) -> torch.Tensor | None:
    """Accumulate GREATS inner-product scores across all scored layers.

    Returns [B_tr, B_gu] score matrix, or None if no compatible layers were found.
    """
    B_total = B_tr + B_gu
    S: torch.Tensor | None = None

    for cache in caches.values():
        mod = cache.module

        # Build call_idx -> B lookup (B_pairs are appended in backward order)
        b_by_ci: dict = {}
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

            # ---- Linear: compressed outer-product score ----
            if isinstance(mod, nn.Linear):
                # C[b] = einsum('th,tk->hk', A[b], B[b]) — sum over seq positions
                C_tr = torch.einsum('bth,btk->bhk', A_tr, B_tr_).reshape(B_tr, -1)
                C_gu = torch.einsum('bth,btk->bhk', A_gu, B_gu_).reshape(B_gu, -1)
                S_l  = C_tr @ C_gu.T

                if mod.bias is not None:
                    # bias grad per sample = B.sum(seq) ; bias is [H_out]
                    S_l = S_l + B_tr_.sum(1) @ B_gu_.sum(1).T

            # ---- LayerNorm: x_hat-weighted score ----
            elif isinstance(mod, nn.LayerNorm):
                # LayerNorm normalizes over the last dim independently per sample+position
                def _xhat(A):
                    m   = A.mean(-1, keepdim=True)
                    v   = A.var(-1, unbiased=False, keepdim=True)
                    return (A - m) / (v + mod.eps).sqrt()

                xh_tr = _xhat(A_tr)   # [B_tr, T, H]
                xh_gu = _xhat(A_gu)

                # weight grad per sample = (B * xhat).sum(seq)  [B, H]
                G_tr = (B_tr_ * xh_tr).sum(1)
                G_gu = (B_gu_ * xh_gu).sum(1)
                S_l  = G_tr @ G_gu.T

                if mod.bias is not None:
                    # bias grad per sample = B.sum(seq)
                    S_l = S_l + B_tr_.sum(1) @ B_gu_.sum(1).T

            else:
                continue

            S = S_l if S is None else (S + S_l)

    return S


# ---------------------------------------------------------------------------
# Diversity selection helpers (GhostSuite algorithm)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_s_tr_tr(
    caches: dict,
    B_tr:   int,
    B_gu:   int,
    n_vars: int,
) -> torch.Tensor | None:
    """Compute S_tr_tr [B_tr, B_tr] — pairwise gradient inner products among training samples.

    Same layer-scoring logic as _compute_scores but restricted to the train partition,
    yielding the self-similarity matrix needed for diversity-aware greedy selection.
    """
    B_total = B_tr + B_gu
    S: torch.Tensor | None = None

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

            A_tr  = A_n[:B_tr]
            B_tr_ = B_n[:B_tr]

            if isinstance(mod, nn.Linear):
                C_tr = torch.einsum('bth,btk->bhk', A_tr, B_tr_).reshape(B_tr, -1)
                S_l  = C_tr @ C_tr.T
                if mod.bias is not None:
                    S_l = S_l + B_tr_.sum(1) @ B_tr_.sum(1).T
            elif isinstance(mod, nn.LayerNorm):
                def _xhat(X):
                    m = X.mean(-1, keepdim=True)
                    v = X.var(-1, unbiased=False, keepdim=True)
                    return (X - m) / (v + mod.eps).sqrt()
                G_tr = (B_tr_ * _xhat(A_tr)).sum(1)
                S_l  = G_tr @ G_tr.T
                if mod.bias is not None:
                    S_l = S_l + B_tr_.sum(1) @ B_tr_.sum(1).T
            else:
                continue

            S = S_l if S is None else (S + S_l)

    return S


@torch.no_grad()
def _greedy_diverse_topk(
    row_scores:       torch.Tensor,
    S_tr_tr:          torch.Tensor,
    k:                int,
    lr:               float,
    diversity_weight: float,
) -> torch.Tensor:
    """Greedy GREATS selection with train-train gradient similarity penalty.

    Implements GhostSuite's algorithm:
        scores = lr * S_tr_val.mean(dim=1)
        for each pick i:
            scores -= diversity_weight * lr^2 * S_tr_tr[i]

    After selecting sample i, the scores of remaining samples are reduced in
    proportion to their gradient similarity with i — discouraging redundant
    gradient directions.  diversity_weight=1.0 matches the original GhostSuite.

    Args:
        row_scores:       [B_tr]      S_tr_val.mean(dim=1)
        S_tr_tr:          [B_tr, B_tr] train-train gradient inner products
        k:                number of samples to select
        lr:               training learning rate
        diversity_weight: penalty multiplier (1.0 = GhostSuite default)

    Returns:
        LongTensor of k selected indices
    """
    device  = row_scores.device
    scores  = (lr * row_scores).clone()
    mask    = torch.ones(len(scores), dtype=torch.bool, device=device)
    penalty = diversity_weight * (lr ** 2)
    selected = []

    for _ in range(k):
        scores_masked = scores.masked_fill(~mask, float('-inf'))
        i = int(scores_masked.argmax().item())
        selected.append(i)
        mask[i] = False
        scores  = scores - penalty * S_tr_tr[i]

    return torch.tensor(selected, dtype=torch.long, device=device)


# ---------------------------------------------------------------------------
# Public selection entry point
# ---------------------------------------------------------------------------

def select_by_ghost(
    model:            nn.Module,
    train_batch:      tuple,
    guide_batch:      tuple,
    pred_len:         int,
    device:           torch.device,
    selection_ratio:  float,
    diversity_weight: float = 0.0,
    lr:               float = 1e-4,
):
    """1-pass GREATS scoring: concat train+guide, single forward+backward, split and score.

    Args:
        model:            CATS model (temporarily set to eval for scoring)
        train_batch:      (bx, by, bxm, bym) full training batch
        guide_batch:      (bx, by, bxm, bym) small guiding batch (8–16 samples)
        pred_len:         forecast horizon
        device:           torch device
        selection_ratio:  fraction of training batch to keep
        diversity_weight: penalty multiplier for train-train gradient similarity (0 = plain topk)
        lr:               training learning rate used to scale diversity penalty

    Returns:
        sel_idx:         LongTensor of selected sample indices
        selected_batch:  subset of train_batch indexed by sel_idx (tensors on CPU)
    """
    was_train = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    bx_tr, by_tr, bxm_tr, bym_tr = train_batch
    bx_gu, by_gu, _,      _      = guide_batch

    B_tr   = bx_tr.shape[0]
    B_gu   = bx_gu.shape[0]
    n_vars = bx_tr.shape[2]   # [B, seq_len, C] — C is channel count

    bx_tr = bx_tr.float().to(device)
    by_tr = by_tr.float().to(device)
    bx_gu = bx_gu.float().to(device)
    by_gu = by_gu.float().to(device)

    # Concatenate train + guide into a single combined batch
    bx_all = torch.cat([bx_tr, bx_gu], dim=0)
    by_all = torch.cat([by_tr, by_gu], dim=0)

    # Single forward + backward — hooks populate caches automatically
    handles, caches = _register_scoring_hooks(model)
    out_all = model(bx_all)[:, -pred_len:, :]
    tgt_all = by_all[:, -pred_len:, :]
    F.mse_loss(out_all, tgt_all).backward()
    for h in handles:
        h.remove()
    model.zero_grad(set_to_none=True)

    # Compute S_tr_val scores, select top-k
    S = _compute_scores(caches, B_tr, B_gu, n_vars)
    k = max(1, min(int(round(selection_ratio * B_tr)), B_tr))
    if S is None:
        sel_idx = torch.arange(B_tr, device=device)
    elif diversity_weight > 0.0:
        row_scores = S.mean(dim=1)
        S_tr_tr    = _compute_s_tr_tr(caches, B_tr, B_gu, n_vars)
        if S_tr_tr is not None:
            sel_idx = _greedy_diverse_topk(row_scores, S_tr_tr, k, lr, diversity_weight)
        else:
            sel_idx = torch.topk(row_scores, k=k, largest=True).indices
    else:
        sel_idx = torch.topk(S.mean(dim=1), k=k, largest=True).indices

    if was_train:
        model.train()

    # Return selected subset on CPU (training_step will move to device)
    def _sel(t):
        return t[sel_idx.cpu()] if isinstance(t, torch.Tensor) else t

    selected_batch = (_sel(bx_tr.cpu()), _sel(by_tr.cpu()), _sel(bxm_tr), _sel(bym_tr))
    return sel_idx, selected_batch


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_args():
    p = argparse.ArgumentParser(description='CATS — GREATS training')
    # Data
    p.add_argument('--data',        type=str, nargs='+', default=['ETTh1'],
                   help='Training dataset(s), e.g. --data ETTh1 ETTh2')
    p.add_argument('--greats_data', type=str, nargs='+', default=['ETTh1'],
                   help='Dataset(s) to sample guiding batches from')
    p.add_argument('--features',    type=str,   default='M')
    p.add_argument('--target',      type=str,   default='OT')
    p.add_argument('--seq_len',     type=int,   default=96)
    p.add_argument('--label_len',   type=int,   default=48)
    p.add_argument('--pred_len',    type=int,   default=96)
    p.add_argument('--batch_size',  type=int,   default=32)
    p.add_argument('--num_workers', type=int,   default=0)
    p.add_argument('--cache_dir',    type=str,   default=os.path.expanduser('~/.cache/tsfm_data'))
    p.add_argument('--dataset_path', type=str,   default=None,
                   help='Directory containing CSV files. If set, load from here instead of downloading from thuml.')
    p.add_argument('--univariate',      action='store_true',
                   help='Expand each channel into an independent sample (enc_in=1). '
                        'Enables mixing datasets with different channel counts.')
    p.add_argument('--channels',        type=int, nargs='+', default=None,
                   help='Channel indices to keep (0-based). Default: all channels. '
                        'Example: --channels 0 3 6')
    p.add_argument('--downsample',      type=float, default=None,
                   help='Fraction of training samples to keep, e.g. 0.1 keeps 10%%. '
                        'Applied after univariate expansion. Val/test are unaffected.')
    p.add_argument('--downsample_seed', type=int,   default=42,
                   help='Random seed for downsampling (default: 42)')
    p.add_argument('--random',          action='store_true',
                   help='Globally shuffle the combined training dataset so samples from '
                        'all sources are interleaved, then use shuffle=True in the DataLoader.')
    p.add_argument('--select_ratio',    type=float, default=None,
                   help='Fraction of each batch to keep via random selection during warmup, '
                        'e.g. 0.5. Uses ceil so at least 1 sample is always kept. (0, 1]')
    # GREATS-specific
    p.add_argument('--guiding_size',      type=int,   default=8,
                   help='Guiding batch size per training step (e.g. 8 or 16)')
    p.add_argument('--selection_ratio',   type=float, default=0.5,
                   help='Fraction of training batch to keep after GREATS scoring')
    p.add_argument('--greats_start_step', type=int,   default=0,
                   help='Warm-up steps before GREATS activates (0 = from the start)')
    p.add_argument('--greats_pause',      type=int,   default=0,
                   help='Steps to skip between GREATS applications, after greats_start_step. '
                        '0 = every step, 1 = every other step, 2 = every third step, etc.')
    p.add_argument('--diversity_weight',  type=float, default=0.0,
                   help='Penalty multiplier for train-train gradient similarity (0 = plain GREATS topk). '
                        'When > 0, uses GhostSuite greedy selection: scores = lr*S_tr_val.mean(1), '
                        'then scores -= diversity_weight*lr^2*S_tr_tr[i] after each pick. '
                        '1.0 matches the original GhostSuite implementation exactly.')
    p.add_argument('--guiding_fixed',     action='store_true',
                   help='Fix guiding samples at startup and reuse the same batch every step '
                        '(default: cycle through the guiding dataset)')
    p.add_argument('--guiding_from_end',  action='store_true',
                   help='When --guiding_fixed, take the last guiding_size val samples '
                        '(closest to the test boundary) instead of the first batch')
    p.add_argument('--guiding_random',    action='store_true',
                   help='Draw a fresh, fully independent random guiding_size batch every step '
                        '(always exactly guiding_size samples, re-shuffled each call), instead of '
                        'cycling through the dataset in sequential order. Ignored if '
                        '--guiding_fixed is set.')
    # Training
    p.add_argument('--train_epochs',   type=int,   default=10)
    p.add_argument('--seed',           type=int,   default=None,
                   help='Optional NumPy/PyTorch seed for repeatable runs.')
    p.add_argument('--learning_rate',  type=float, default=1e-4)
    p.add_argument('--patience',       type=int,   default=3)
    p.add_argument('--checkpoints',    type=str,   default=os.path.join(MODEL_DIR, 'checkpoints'))
    # Model (identical to train.py)
    p.add_argument('--d_model',            type=int,   default=256)
    p.add_argument('--d_ff',               type=int,   default=256)
    p.add_argument('--n_heads',            type=int,   default=16)
    p.add_argument('--d_layers',           type=int,   default=3)
    p.add_argument('--patch_len',          type=int,   default=24)
    p.add_argument('--stride',             type=int,   default=24)
    p.add_argument('--dropout',            type=float, default=0.2)
    p.add_argument('--QAM_start',          type=float, default=0.1)
    p.add_argument('--QAM_end',            type=float, default=0.2)
    p.add_argument('--query_independence', action='store_true')
    p.add_argument('--store_attn',         action='store_true')
    p.add_argument('--padding_patch',      type=str,   default='end')
    # GPU
    p.add_argument('--gpu', type=int, default=0)
    add_range_args(p)
    add_loader_args(p)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Guiding pool
# ---------------------------------------------------------------------------

class _GuidingPool:
    """Supplies guiding batches of size `guiding_size` from the guiding datasets.

    Three modes:
      fixed=True   — draw one batch at startup (first guiding_size samples, or
                     last guiding_size if guiding_from_end) and return the same
                     tuple every call. Useful for a stable reference signal.
      random=True  — draw a fresh, fully independent random sample of
                     guiding_size every call (each call re-shuffles; the same
                     dataset sample can recur across different calls). Always
                     returns exactly min(guiding_size, len(dataset)) samples,
                     regardless of how guiding_size relates to dataset size.
      (default)    — cycle sequentially through the guiding dataset, drawing the
                     next non-overlapping chunk each call (wraps around when
                     the dataset is exhausted). Note: if guiding_size doesn't
                     evenly divide the dataset size, the chunk right before a
                     wraparound will be smaller than guiding_size — this is
                     most noticeable when guiding_size is a large fraction of
                     the dataset (e.g. guiding_size=18000 on a ~19500-sample
                     dataset alternates full-size and small trailing chunks).

    After every sample() call, `self.last_indices` holds the underlying
    dataset indices of the batch just returned (in the order they were
    assembled) — callers that need to know exactly which guiding samples were
    used (e.g. for logging/tracing) should read this directly rather than
    trying to re-derive it, since that's the only way to know for certain
    under random=True.
    """

    def __init__(self, args):
        guide_args            = copy.copy(args)
        guide_args.data       = args.greats_data
        guide_args.batch_size = args.guiding_size
        _, self.loader = _data_provider(guide_args, 'val', data_attr='data')

        self._dataset = self.loader.dataset
        self._n       = len(self._dataset)
        self._bs      = args.guiding_size

        self._fixed  = args.guiding_fixed
        self._random = getattr(args, 'guiding_random', False) and not self._fixed

        self._fixed_batch = None
        self._pos          = 0
        self.last_indices  = None

        if self._fixed:
            if getattr(args, 'guiding_from_end', False):
                # Take the last guiding_size samples from val (closest to test boundary)
                indices = list(range(max(0, self._n - self._bs), self._n))
            else:
                indices = list(range(0, min(self._bs, self._n)))
            self._fixed_batch = torch.utils.data.default_collate(
                [self._dataset[i] for i in indices])
            self.last_indices = indices

    def sample(self):
        if self._fixed:
            return self._fixed_batch

        if self._random:
            # Fully independent draw every call — always exactly
            # min(guiding_size, n) samples, regardless of dataset size.
            k   = min(self._bs, self._n)
            idx = torch.randperm(self._n)[:k].tolist()
        else:
            # Sequential, non-overlapping cycling through the dataset.
            if self._pos >= self._n:
                self._pos = 0
            end = min(self._pos + self._bs, self._n)
            idx = list(range(self._pos, end))
            self._pos = end

        self.last_indices = idx
        return torch.utils.data.default_collate([self._dataset[i] for i in idx])


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args):
    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    print('Loading training data ...', flush=True)
    train_ds, train_loader = _data_provider(args, 'train')
    print(f'  train samples : {len(train_ds):,}  ({len(train_loader)} batches)'
          + (f'  [downsampled to {args.downsample:.0%}]' if args.downsample else ''),
          flush=True)
    print('Building model ...', flush=True)
    model = build_model(args, train_ds.enc_in).to(device)
    print(f'  enc_in={train_ds.enc_in}  device={device}', flush=True)

    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    scheduler = OneCycleLR(optimizer, max_lr=args.learning_rate,
                           steps_per_epoch=len(train_loader),
                           epochs=args.train_epochs)

    guiding_pool = _GuidingPool(args)

    os.makedirs(args.checkpoints, exist_ok=True)
    import json
    cfg_path = os.path.join(args.checkpoints, 'config.json')
    with open(cfg_path, 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f'Config saved → {cfg_path}', flush=True)
    tee = _Tee(os.path.join(args.checkpoints, 'log.txt'))

    global_step  = 0
    log_every    = max(1, len(train_loader) // 100)
    loss_records = []   # [{global_step, epoch, step, loss, greats_active}]
    steps_since_log  = 0
    active_since_log = 0

    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            epoch_losses = []

            for step, train_batch in enumerate(train_loader, 1):
                greats_active = (
                    global_step >= args.greats_start_step
                    and (global_step - args.greats_start_step) % (args.greats_pause + 1) == 0
                )
                if greats_active:
                    guide_batch = guiding_pool.sample()
                    _, train_batch = select_by_ghost(
                        model, train_batch, guide_batch,
                        pred_len=args.pred_len,
                        device=device,
                        selection_ratio=args.selection_ratio,
                        diversity_weight=args.diversity_weight,
                        lr=args.learning_rate,
                    )
                else:
                    ratio = getattr(args, 'select_ratio', None)
                    if ratio is not None and ratio < 1.0:
                        train_batch = _random_select(train_batch, ratio)

                optimizer.zero_grad()
                loss = training_step(model, train_batch, device, args)
                loss.backward()
                optimizer.step()
                scheduler.step()
                loss_val = loss.item()
                epoch_losses.append(loss_val)
                global_step += 1
                loss_records.append({'global_step': global_step, 'epoch': epoch,
                                     'step': step, 'loss': loss_val,
                                     'greats_active': greats_active})

                steps_since_log  += 1
                active_since_log += int(greats_active)
                if step % log_every == 0 or step == len(train_loader):
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  loss={np.mean(epoch_losses):.4f}'
                          f'  [GREATS {active_since_log}/{steps_since_log} on]',
                          flush=True)
                    steps_since_log  = 0
                    active_since_log = 0

            ckpt_path = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)
            status = 'on' if global_step > args.greats_start_step else 'warmup'
            print(f'Epoch {epoch}/{args.train_epochs}  train={np.mean(epoch_losses):.4f}'
                  f'  [GREATS {status}]  -> {ckpt_path}', flush=True)

        print('Done.', flush=True)
    finally:
        tee.close()

    loss_path = os.path.join(args.checkpoints, 'loss_log.json')
    with open(loss_path, 'w') as f:
        json.dump({'config': vars(args), 'steps': loss_records}, f)
    print(f'Loss log saved → {loss_path}', flush=True)

    return model


if __name__ == '__main__':
    train(build_args())
