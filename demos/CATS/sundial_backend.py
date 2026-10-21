#!/usr/bin/env python3
"""Sundial as the coarse pipeline's trend model — loading, loss, and sampling.

Everything Sundial-specific lives here so `train_sundial.py` and
`pipeline_coarse.py` share one definition of the task. The CATS model in
`model.py` maps a window to one deterministic future; Sundial maps it to a
*distribution* and you draw from it, so the two differ in exactly one place —
the forecast is `[num_samples, pred_len]` rather than `[pred_len]` — and every
caller downstream has to carry that extra axis.

The model
---------
`thuml/sundial-base-128m` (128M params, Apache-2.0) loaded through
`transformers` with `trust_remote_code=True`. It is a decoder-only transformer
over non-overlapping patches of `input_token_len = 16` raw points, and its head
is not a regressor but a **flow-matching** net (`TimeFlow`): conditioned on the
last hidden state it transports gaussian noise to a plausible continuation of
`output_token_lens[-1] = 720` points. Sampling it `S` times gives `S` different
futures, which is the whole reason to use it here — stage 5 asks a
distributional question, and a model that answers with a distribution is a
better fit than one that answers with a single line.

    pip install transformers

The model card pins `transformers==4.40.1`, and that pin matters only if you
forecast further than 720 coarse steps in one go: past that, `pred_len` needs the
autoregressive rollout in the model's bundled `ts_generation_mixin.py`, which
drives a private `_greedy_search` and reads `DynamicCache.seen_tokens` — both
gone from current releases (checked on 5.16.1: `generate` raises
`AttributeError: 'DynamicCache' object has no attribute 'seen_tokens'`).
Everything at or below 720 comes out of a single forward pass, which was checked
working on the same version, so `sundial_forecast` takes that path whenever it
can and the pipeline's 96-step horizon never needs the pinned one.

Geometry
--------
    seq_len   must be a multiple of 16 **to train**. The patch embedding
              left-pads a ragged input with zeros, which is harmless at
              inference (the last token still covers exactly the last 16 real
              steps) but shifts every token off its label by the pad width, so
              training on a ragged length would learn the wrong alignment.
    pred_len  anything up to 720 in one forward pass. Beyond that, rollout.

Both are in COARSE steps, so the pipeline's 384 -> 96 fits with room to spare.

Instance normalisation
----------------------
Sundial expects each window standardised by its own mean and std ("revin"), and
denormalises its samples the same way. The model does this internally when
passed `revin=True`, but its `forward` broadcasts the statistics wrongly for a
batch of more than one window — `stdev` is `[B, 1]` against predictions of
`[B, S, H]`, which silently requires `B == S`. So revin is done explicitly here,
on both paths, and the model is always called with `revin=False`. The formula
(`std + 1e-5`, no epsilon floor) is the one the bundled `generate` uses.

Training against a 720-point head
---------------------------------
The flow head is 720-dimensional because that is what it was pretrained at, and
those weights are the reason to start from Sundial at all. But a window here
carries only `pred_len` steps of future, so each token's 720-point target is
mostly missing. Two things handle that:

    mask_y      zeroes the loss beyond `pred_len`. The pipeline is judged on
                `pred_len` steps and nothing else, so nothing is lost.
    --sundial_pad
                what to put in the unscored tail. It is masked out of the loss
                but NOT out of the network's input: the flow net sees the whole
                720-vector noised, so a tail of exact zeros is a pattern it never
                met in pretraining and it conditions the scored head on it.
                `repeat` (default) holds the last real value, which at least
                looks like a series. `noise` draws N(0,1); `zero` is the naive
                choice, kept so the effect can be measured.

Alignment, worked through, for input length L and patch P = 16: `forward`
truncates `labels` to `L - P + O` (O = 720) and unfolds it with size O and step
P, giving L/P targets — one per token. Token j has seen `x[:P(j+1)]`, so its
target must start at `P(j+1)`, which means `labels` is the window shifted left by
one patch. With `full = concat(x, y)` of length `L + H`:

    labels = concat(full[P:], pad)          length (L + H - P) + (O - H)
                                                   = L - P + O          ok
    target of token j = labels[Pj : Pj + O] = full[P(j+1) : P(j+1) + O]

and the last token (j = L/P - 1) needs `full[L : L + O]`, of which the first H
points are real. Every earlier token has *more* than H real points ahead of it,
so masking the loss at H is valid for all of them at once — which is why one
shared `mask_y` is enough.
"""

import os

import numpy as np
import torch

HUB_ID = 'thuml/sundial-base-128m'


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_sundial(name=HUB_ID, ckpt=None, device='cpu', verbose=True):
    """The pretrained model, optionally with a fine-tuned state dict on top.

    `ckpt=None` is zero-shot: the weights as published. That is a real arm of
    the experiment, not just a fallback — it says how much of the trend Sundial
    already knows about this series before seeing any of it.
    """
    try:
        from transformers import AutoModelForCausalLM
    except ImportError:
        raise SystemExit(
            'Sundial is loaded through transformers, which is not installed.\n'
            '    pip install transformers\n'
            '(current releases are fine for pred_len <= 720; the model card\'s '
            '4.40.1 pin is only needed for longer horizons, which roll out '
            'through a generate path that later releases broke.)')

    model = AutoModelForCausalLM.from_pretrained(name, trust_remote_code=True)
    if ckpt is not None:
        sd = torch.load(ckpt, map_location='cpu')
        sd = sd.get('state_dict', sd)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if verbose and (missing or unexpected):
            print(f'  ! state dict mismatch: {len(missing)} missing, '
                  f'{len(unexpected)} unexpected', flush=True)
    model = model.to(device)
    if verbose:
        n = sum(p.numel() for p in model.parameters())
        print(f'  Sundial {name}  {n / 1e6:.0f}M params  '
              f'patch={model.config.input_token_len}  '
              f'head={max(model.config.output_token_lens)}  '
              f'{"zero-shot" if ckpt is None else os.path.basename(ckpt)}',
              flush=True)
    return model


def check_geometry(model, seq_len, pred_len, training):
    """Refuse — or warn about — lengths Sundial cannot honour.

    The training check is hard because a ragged seq_len silently misaligns every
    label (see the module docstring). The inference one is a warning only: the
    left pad still leaves the final token covering the last 16 real steps, which
    is the only token a forecast reads.
    """
    P = model.config.input_token_len
    O = max(model.config.output_token_lens)
    if seq_len % P:
        msg = (f'--seq_len {seq_len} is not a multiple of Sundial\'s patch length '
               f'{P}. Nearest usable: {P * (seq_len // P)} or {P * (seq_len // P + 1)}.')
        if training:
            raise SystemExit(
                msg + '\nTraining needs the exact multiple: the patch embedding '
                'left-pads a ragged input, which shifts every token off the label '
                'it is supposed to predict.')
        print(f'  ! {msg} Inference left-pads, so the forecast is still correct, '
              f'but this run does not match how it was trained.', flush=True)
    if training and pred_len > O:
        raise SystemExit(
            f'--pred_len {pred_len} is longer than Sundial\'s {O}-point head, so a '
            f'single target does not fit and training would need a rollout. Lower '
            f'--pred_len (which raises G) or train the CATS model instead.')


# ---------------------------------------------------------------------------
# Instance normalisation, done here rather than inside the model
# ---------------------------------------------------------------------------

def revin(x):
    """[N, T] -> normalised, mean [N, 1], std [N, 1]."""
    mu = x.mean(dim=-1, keepdim=True)
    sd = x.std(dim=-1, keepdim=True, unbiased=False) + 1e-5
    return (x - mu) / sd, mu, sd


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def flatten_channels(x, y):
    """([B, L, C], [B, H, C]) -> ([B*C, L], [B*C, H]).

    Sundial is univariate, so channels become independent rows of the batch —
    the standard channel-independent treatment. The pipeline runs `--univariate`
    with one channel anyway, so this is usually the identity apart from the
    squeeze; it exists so a multichannel run does not silently feed channel 0.
    """
    return (x.permute(0, 2, 1).reshape(-1, x.shape[1]),
            y.permute(0, 2, 1).reshape(-1, y.shape[1]))


def sundial_loss(model, x, y, pad='repeat'):
    """The flow-matching loss on one batch of coarse windows.

    `x` is [N, L] and `y` is [N, H], both already flattened to one channel per
    row and NOT yet normalised. See the module docstring for the label algebra;
    this only builds the three tensors `forward` wants and hands them over.
    """
    P = model.config.input_token_len
    O = max(model.config.output_token_lens)
    N, L, H = x.shape[0], x.shape[1], y.shape[1]

    xn, mu, sd = revin(x)
    yn = (y - mu) / sd

    full = torch.cat([xn, yn], dim=-1)                       # [N, L + H]
    labels = full[:, P:]                                     # [N, L + H - P]
    if H < O:
        if pad == 'repeat':
            tail = labels[:, -1:].expand(N, O - H)
        elif pad == 'noise':
            tail = torch.randn(N, O - H, device=x.device, dtype=x.dtype)
        else:                                                 # 'zero'
            tail = torch.zeros(N, O - H, device=x.device, dtype=x.dtype)
        labels = torch.cat([labels, tail], dim=-1)            # [N, L - P + O]

    mask_y = torch.zeros(N, O, device=x.device, dtype=x.dtype)
    mask_y[:, :H] = 1.0
    loss_masks = torch.ones(N, L // P, device=x.device, dtype=x.dtype)

    out = model(input_ids=xn, labels=labels, loss_masks=loss_masks,
                mask_y=mask_y, revin=False, use_cache=False, return_dict=True)
    return out.loss


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

@torch.no_grad()
def sundial_forecast(model, x, pred_len, num_samples=1):
    """`num_samples` futures for each row of `x`. [N, L] -> [N, S, H].

    Up to the head's own length (720) one forward pass produces the whole
    horizon, so `generate` — and the `transformers` version it is pinned to — is
    only needed beyond that. The samples are independent draws conditioned on the
    same hidden state, which is why they share a starting point and fan out.
    """
    O = max(model.config.output_token_lens)
    xn, mu, sd = revin(x)
    if pred_len <= O:
        out = model(input_ids=xn, revin=False, num_samples=num_samples,
                    max_output_length=pred_len, use_cache=False,
                    return_dict=True).logits              # [N, S, <=720]
        out = out[:, :, :pred_len]
    else:
        out = model.generate(xn, max_new_tokens=pred_len,
                             num_samples=num_samples, revin=False)
    return out * sd.unsqueeze(1) + mu.unsqueeze(1)


def reduce_samples(s, how='median', idx=0):
    """[S, H] -> [H]: the single trajectory the deterministic stages consume.

    Stages 4-6 build one constructed series, measure one distribution gap and
    export one guide, so the ensemble has to collapse somewhere. It collapses
    here, and only here — the figures still draw every member.

        median   (default) robust, and each point is a real quantile of the
                 predictive distribution rather than an average of trajectories.
        mean     lower expected squared error, but the average of several
                 plausible futures is usually not itself a plausible future: it
                 is flatter than any member, which matters when the next stage
                 measures whether the result *looks* like the test data.
        sample   member `--gen_sample_idx`, kept rough on purpose. Use it to see
                 how much of stage 5's verdict rides on the smoothing that both
                 summaries apply.
    """
    s = np.asarray(s)
    if s.ndim == 1:
        return s
    if s.shape[0] == 1:
        return s[0]
    if how == 'mean':
        return s.mean(axis=0)
    if how == 'sample':
        return s[int(idx) % s.shape[0]]
    return np.median(s, axis=0)


def sample_band(s, lo=0.1, hi=0.9):
    """Pointwise quantiles of an ensemble, for shading. [S, H] -> ([H], [H])."""
    s = np.asarray(s)
    if s.ndim == 1 or s.shape[0] < 3:
        return None
    return np.quantile(s, lo, axis=0), np.quantile(s, hi, axis=0)


def crps(s, truth):
    """Mean pointwise CRPS of an ensemble against the truth, by the energy form.

    CRPS = E|X - y| - E|X - X'|/2, estimated from the members. It is the score
    the ensemble should be judged by: MSE of the median only asks whether the
    middle is right, and rewards a model that reports no spread at all.
    """
    s = np.asarray(s)
    if s.ndim == 1:
        s = s[None, :]
    S = s.shape[0]
    a = np.abs(s - truth[None, :]).mean(axis=0)
    if S < 2:
        return float(a.mean())
    b = np.abs(s[:, None, :] - s[None, :, :]).sum(axis=(0, 1)) / (2 * S * S)
    return float((a - b).mean())
