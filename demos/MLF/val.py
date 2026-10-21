import sys
import os
import numpy as np
import torch

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DEMOS_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, DEMOS_DIR)
sys.path.insert(0, MODEL_DIR)

from data_provider import multi_data_provider, univariate_data_provider
from train import build_args, build_model, _Tee, _make_dec_inp


def _data_provider(args, flag):
    if getattr(args, 'univariate', False):
        return univariate_data_provider(args, flag)
    return multi_data_provider(args, flag)


@torch.no_grad()
def validate(args, split: str = 'test'):
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    print(f'Loading {split} data ...', flush=True)
    dataset, loader = _data_provider(args, split)
    print(f'  {split} samples : {len(dataset):,}  ({len(loader)} batches)', flush=True)

    print('Loading model ...', flush=True)
    model = build_model(args, dataset.enc_in).to(device)
    ckpt_path = os.path.join(args.checkpoints, f'{args.ckpt}.pth')
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    print(f'  Loaded from {ckpt_path}', flush=True)

    preds, trues = [], []
    log_every = max(1, len(loader) // 10)
    for step, batch in enumerate(loader, 1):
        batch_x, batch_y, batch_x_mark, batch_y_mark = batch
        batch_x      = batch_x.float().to(device)
        batch_y      = batch_y.float().to(device)
        batch_x_mark = batch_x_mark.float().to(device)
        batch_y_mark = batch_y_mark.float().to(device)
        dec_inp      = _make_dec_inp(batch_y, args.pred_len, args.label_len, device)

        outputs, _, _ = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        outputs = outputs[:, -args.pred_len:, :]
        targets = batch_y[:, -args.pred_len:, :]

        preds.append(outputs.cpu().numpy())
        trues.append(targets.cpu().numpy())
        if step % log_every == 0 or step == len(loader):
            print(f'  {step}/{len(loader)} batches done', flush=True)

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    mse = float(np.mean((preds - trues) ** 2))
    mae = float(np.mean(np.abs(preds - trues)))
    print(f'[{split.upper()}]  MSE={mse:.4f}  MAE={mae:.4f}', flush=True)
    return mse, mae


if __name__ == '__main__':
    args = build_args()
    tee = _Tee(os.path.join(args.checkpoints, 'val_log.txt'))
    try:
        validate(args, 'train')
        validate(args, 'val')
        validate(args, 'test')
    finally:
        tee.close()
