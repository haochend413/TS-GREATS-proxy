#!/usr/bin/env python3
"""Fine-tune Sundial on the same coarse windows `train_coarse.py` trains on.

Drop-in replacement for step 2 of PIPELINE.sh. Every flag that shapes the *data*
— --downsample_factor, --smooth_scale, --smooth_causal, --window_stride,
--train_on, the ranges — is imported from `train_coarse.py` and behaves
identically, because the whole point is that only the model changes. What is
different is the model, the loss, and what a forecast is:

    train_coarse.py   CATS, trained from scratch, MSE against the coarse target.
                      One window in, one future out.
    train_sundial.py  thuml/sundial-base-128m, 128M pretrained params, adapted
                      with its own flow-matching loss. One window in, a
                      *distribution* over futures out, which stage 3 samples.

Both write `config.json`, `log.txt`, `loss_log.json` and `best_eN.pth` into
--checkpoints in the same layout, so `pipeline_coarse.py` reads either without
being told which: it takes `arch` from the config.

Why fine-tune at all
--------------------
Sundial is a foundation model and will forecast this series zero-shot — run the
pipeline with `--arch sundial --ckpt none` to see that arm. Fine-tuning is worth
doing anyway because the coarse view is not a natural time series: it has been
pooled by F and low-passed at `smooth_scale * F`, so its spectrum is one the
pretraining corpus has no particular reason to contain. Adaptation is mostly
about teaching it that shape.

What that costs, and the two flags that control it
--------------------------------------------------
    --learning_rate   defaults to 1e-5 here, not the 1e-4 `train_coarse.py`
                      uses. 1e-4 on 128M pretrained weights with a few thousand
                      windows is enough to walk away from the pretraining, which
                      throws away the thing being borrowed.
    --freeze_backbone trains only the flow head, 12.5M of the 128.3M. The
                      transformer keeps the representation it was pretrained
                      with and only the sampler is re-fitted to the coarse
                      view's amplitude and roughness. Much cheaper, much harder
                      to overfit, and often the right amount of adaptation when
                      the training set is one channel of one dataset.

Checkpoints are ~513 MB each (fp32, 128M params), so unlike `train_coarse.py`
this does NOT write one per epoch: `--save_every` (default 25) does, and the
final epoch is always written so the `--ckpt best_e$EPOCHS` in PIPELINE.sh
resolves.

Scoring during training
-----------------------
The training loss is a flow-matching objective — a denoising regression against
a random interpolation time — so it is not comparable to an MSE and moves very
little even when the forecast improves a lot. Use --eval_every_epoch for numbers
that mean something: it draws --eval_samples futures per window and reports the
median's MSE/MAE plus the ensemble's CRPS. That costs a 50-step flow rollout per
batch, so it is off by default and `--eval_samples` is small.

Usage
-----
    python train_sundial.py \
        --data electricity --dataset_path ../local_data \
        --univariate --channels 5 --features M \
        --seq_len 384 --label_len 0 --pred_len 96 --train_on train+val \
        --downsample_factor 2 3 5 8 10 0 --downsample_method mean \
        --smooth_scale 18.5 --smooth_kernel hann --smooth_causal \
        --batch_size 16 --train_epochs 50 --learning_rate 1e-5 \
        --freeze_backbone --eval_every_epoch --save_every 10 \
        --checkpoints ./runs/electricity_c5_sundial --gpu 0
"""

import sys
import os
import json
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)

from train_coarse import (
    build_args as coarse_args, make_loader, factors_of, _Tee,
)
from sundial_backend import (
    load_sundial, check_geometry, flatten_channels, sundial_loss,
    sundial_forecast, crps,
)


def _flags(p):
    """The fine-tuning options, added to `train_coarse.py`'s parser."""
    g = p.add_argument_group('fine-tuning (train_sundial.py only)')
    g.add_argument('--freeze_backbone', action='store_true',
                   help='Train only the flow head, leaving the transformer as '
                        'pretrained.')
    g.add_argument('--save_every', type=int, default=25,
                   help='Epochs between checkpoints. Each is ~513 MB; the final '
                        'epoch is always written regardless.')
    g.add_argument('--grad_clip', type=float, default=1.0)
    g.add_argument('--grad_checkpoint', action='store_true',
                   help='Trade compute for memory in the transformer stack.')
    g.add_argument('--eval_samples', type=int, default=10,
                   help='Futures drawn per window when --eval_every_epoch scores '
                        'a split. Each costs a 50-step flow rollout.')
    g.add_argument('--eval_batches', type=int, default=20,
                   help='Cap on batches scored per split, so evaluation does not '
                        'come to dominate the epoch. 0 = all.')


def build_args():
    """`train_coarse.py`'s parser plus `_flags`, with two defaults overridden.

    The CATS model flags (--d_model, --patch_len, ...) are still accepted and
    still land in config.json; they are inert here, which is preferable to a
    second parser that would drift out of step with the first.
    """
    args = coarse_args(_flags)
    args.arch = 'sundial'
    # 1e-4 is train_coarse.py's default and is far too hot for 128M pretrained
    # weights. Only override it if the user did not ask for a rate themselves.
    if not any(a.startswith('--learning_rate') for a in sys.argv[1:]):
        args.learning_rate = 1e-5
    return args


@torch.no_grad()
def evaluate(model, loader, device, args):
    """Median MSE/MAE and ensemble CRPS on a split.

    The median rather than the mean: see `reduce_samples`. CRPS is reported
    beside it because MSE of a point summary is blind to the spread, and the
    spread is the thing this model has that CATS does not — a run that collapses
    to a single trajectory would look unchanged by MSE and much worse by CRPS.
    """
    model.eval()
    se, ae, n, cr, w = 0.0, 0.0, 0, 0.0, 0
    for i, (x, y, _, _) in enumerate(loader):
        if args.eval_batches and i >= args.eval_batches:
            break
        x, y = flatten_channels(x.float().to(device), y.float().to(device))
        y = y[:, -args.pred_len:]
        s = sundial_forecast(model, x, args.pred_len, args.eval_samples)
        s_np, y_np = s.cpu().numpy(), y.cpu().numpy()
        med = np.median(s_np, axis=1)
        se += float(((med - y_np) ** 2).sum())
        ae += float(np.abs(med - y_np).sum())
        n += y_np.size
        for b in range(s_np.shape[0]):
            cr += crps(s_np[b], y_np[b])
            w += 1
    model.train()
    return se / max(n, 1), ae / max(n, 1), cr / max(w, 1)


def train(args):
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    factors = factors_of(args)

    print('Loading training data ...', flush=True)
    train_ds, train_loader = make_loader(args, 'train')
    parts = getattr(train_ds, 'parts', [train_ds])
    print(f'  coarsening: {args.downsample_method} pooling, '
          f'{len(factors)} scale(s)', flush=True)
    print(f'  {"F":>5} {"stride":>7} {"input raw":>11} {"horizon raw":>12} '
          f'{"smooth":>7} {"windows":>9}', flush=True)
    for p_ in parts:
        Fi = p_.factor
        print(f'  {Fi:>5} {args.window_stride or Fi:>7} {args.seq_len * Fi:>11,} '
              f'{args.pred_len * Fi:>12,} {p_.smooth_window or 0:>7} '
              f'{len(p_):>9,}', flush=True)
    print(f'  train windows : {len(train_ds):,}  ({len(train_loader)} batches)'
          f'  -> {args.seq_len} model steps in, {args.pred_len} out', flush=True)

    loaders = {}
    if args.eval_every_epoch:
        want = ('test',) if args.train_on == 'train+val' else ('val', 'test')
        if args.train_on == 'train+val':
            print('  val is in-sample under --train_on train+val; only test is '
                  'scored each epoch', flush=True)
        for f in want:
            try:
                _, loaders[f] = make_loader(args, f)
            except SystemExit as e:
                print(f'  ! no {f} score this run: {str(e).splitlines()[0]}', flush=True)

    print('Building model ...', flush=True)
    model = load_sundial(args.sundial_model, ckpt=None, device=device)
    check_geometry(model, args.seq_len, args.pred_len, training=True)
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable()
    if args.freeze_backbone:
        for p_ in model.model.parameters():
            p_.requires_grad_(False)
    trainable = [p_ for p_ in model.parameters() if p_.requires_grad]
    n_tr = sum(p_.numel() for p_ in trainable)
    n_all = sum(p_.numel() for p_ in model.parameters())
    print(f'  trainable {n_tr / 1e6:.1f}M of {n_all / 1e6:.1f}M'
          f'{"  (flow head only)" if args.freeze_backbone else ""}'
          f'   device={device}   enc_in={train_ds.enc_in}', flush=True)
    print(f'  target: {args.pred_len} of the head\'s '
          f'{max(model.config.output_token_lens)} points scored, tail padded with '
          f'"{args.sundial_pad}"', flush=True)

    optimizer = AdamW(trainable, lr=args.learning_rate, weight_decay=0.0)
    scheduler = OneCycleLR(optimizer, max_lr=args.learning_rate,
                           steps_per_epoch=len(train_loader), epochs=args.train_epochs)

    os.makedirs(args.checkpoints, exist_ok=True)
    with open(os.path.join(args.checkpoints, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f'Config saved → {args.checkpoints}/config.json', flush=True)
    tee = _Tee(os.path.join(args.checkpoints, 'log.txt'))

    log_every = max(1, len(train_loader) // 100)
    records, global_step = [], 0
    try:
        for epoch in range(1, args.train_epochs + 1):
            model.train()
            losses = []
            for step, batch in enumerate(train_loader, 1):
                x, y, _, _ = batch
                x, y = flatten_channels(x.float().to(device), y.float().to(device))
                optimizer.zero_grad()
                loss = sundial_loss(model, x, y[:, -args.pred_len:],
                                    pad=args.sundial_pad)
                loss.backward()
                if args.grad_clip:
                    torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
                optimizer.step()
                scheduler.step()
                losses.append(loss.item())
                global_step += 1
                records.append({'global_step': global_step, 'epoch': epoch,
                                'step': step, 'loss': loss.item(),
                                'lr': float(scheduler.get_last_lr()[0])})
                if step % log_every == 0 or step == len(train_loader):
                    print(f'  Epoch {epoch}  step {step}/{len(train_loader)}'
                          f'  flow_loss={np.mean(losses):.4f}', flush=True)

            ckpt = None
            if epoch % max(1, args.save_every) == 0 or epoch == args.train_epochs:
                ckpt = os.path.join(args.checkpoints, f'best_e{epoch}.pth')
                torch.save(model.state_dict(), ckpt)
            extra = ''
            if loaders:
                for f, ld in loaders.items():
                    mse, mae, cr = evaluate(model, ld, device, args)
                    extra += f'  {f}_mse={mse:.4f} {f}_mae={mae:.4f} {f}_crps={cr:.4f}'
                    records.append({'global_step': global_step, 'epoch': epoch,
                                    f'{f}_mse': mse, f'{f}_mae': mae, f'{f}_crps': cr})
            print(f'Epoch {epoch}/{args.train_epochs}  flow_loss={np.mean(losses):.4f}'
                  f'{extra}' + (f'  -> {ckpt}' if ckpt else '  (no checkpoint this '
                                f'epoch; --save_every {args.save_every})'), flush=True)
        print('Done.', flush=True)
    finally:
        tee.close()

    with open(os.path.join(args.checkpoints, 'loss_log.json'), 'w') as f:
        json.dump({'config': vars(args), 'steps': records}, f, default=str)
    print(f'Loss log saved → {args.checkpoints}/loss_log.json', flush=True)
    return model


if __name__ == '__main__':
    train(build_args())
