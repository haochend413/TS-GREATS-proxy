"""
Demo script: run all 6 models (LSINet, SEMixer, MLF, TimeXer, CATS, PDF)
on random noise data to verify they can be built and forward-passed.
"""
import sys
import os
import argparse
import numpy as np
import torch
import torch.nn as nn

# ---- make project-level imports work ----
DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, DEMO_DIR)

from models import LSINet, SEMixer, MLF, TimeXer, CATS, PDF
from models.TFPS import PatchTST_MoE_cluster as TFPS


# --------------- helper ---------------
def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def make_base_args(model_name, seq_len=96, pred_len=96, enc_in=1, label_len=48):
    """Return a minimal argparse.Namespace that every model can consume."""
    args = argparse.Namespace()

    # basics
    args.model = model_name
    args.seq_len = seq_len
    args.pred_len = pred_len
    args.label_len = label_len
    args.enc_in = enc_in
    args.dec_in = enc_in
    args.c_out = enc_in
    args.c_in = enc_in
    args.seq_len_ori = seq_len
    args.pred_len_ori = pred_len

    # common arch defaults
    args.d_model = 128
    args.d_ff = 256
    args.n_heads = 16
    args.e_layers = 3
    args.d_layers = 1
    args.dropout = 0.2
    args.fc_dropout = 0.2
    args.head_dropout = 0
    args.embed = 'timeF'
    args.freq = 'h'
    args.activation = 'gelu'
    args.output_attention = False
    args.factor = 1
    args.distil = True
    args.embed_type = 0
    args.moving_avg = 25
    args.kernel_size = 25
    args.revin = 1
    args.affine = 0
    args.subtract_last = 0
    args.decomposition = 0
    args.individual = 0
    args.use_norm = 1
    args.channel_independence = 1
    args.num_experts_list = [4, 4, 4]
    args.top_k = 3
    args.num_kernels = 6

    # GPU
    args.use_gpu = torch.cuda.is_available()
    args.gpu = 0
    args.use_multi_gpu = False
    args.devices = '0'
    args.device = torch.device(f'cuda:{args.gpu}' if args.use_gpu else 'cpu')

    # scale
    args.scale_level = 'S4'
    args.scale_level_load = 'S4'
    args.scale_fac = 1
    args.original = True

    # training-related (not used in forward, but some models read them)
    args.batch_size = 32
    args.learning_rate = 1e-4
    args.train_epochs = 1
    args.patience = 3
    args.itr = 1
    args.is_training = 0
    args.task_name = 'forecast'
    args.test = True
    args.features = 'M'

    # PatchTST defaults
    args.patch_len = 16
    args.stride = 8
    args.padding_patch = 'end'

    return args


# ------ per-model config functions ------
def config_lsinet(args):
    args.d_v = 128
    args.d_ff = 256
    args.n_heads = 16
    args.e_layers = 3
    args.d_layers = 1
    args.kernel_size = 25
    args.dropout = 0.2
    args.fc_dropout = 0.2
    args.head_dropout = 0
    args.maximum_patch_num = 32
    args.stride = int(args.seq_len / args.maximum_patch_num)
    args.patch_len = int(args.seq_len / args.maximum_patch_num) * 2
    args.reduce_dim = 64
    args.n_msim = 1
    args.n_heads_msim = 4
    args.n_msim_residual = 1
    args.sparse_rate = 0.15
    args.Self_Attention_Mechanism = False
    args.MSIM = True
    args.n_heads_sam = args.n_heads
    args.resdual_block = True
    args.var_individual = False
    args.var_decomp = False
    args.SpIntervel = 3
    return args


def config_semixer(args):
    args.d_model = 128
    args.d_ff = 256
    args.n_heads = 16
    args.e_layers = 3
    args.d_layers = 1
    args.kernel_size = 25
    args.dropout = 0.2
    args.fc_dropout = 0.2
    args.head_dropout = 0
    args.reduce_dim = 64
    args.maximum_patch_num = 16
    args.stride = int(args.seq_len / args.maximum_patch_num)
    args.patch_len = int(args.seq_len / args.maximum_patch_num)
    args.multi_scale = True
    args.eib_num = 1
    args.eib_num_1scale = 1
    args.scale_factors = [1, 2, 4, 8]
    args.sample_num = 5
    args.Random_Attention_Mechanism = True
    args.self_attn = False
    args.prob_attn = False
    args.logsparse = False
    args.peformer_attn = False
    args.reformer_attn = False
    args.autocorrelation = False
    args.fed_fourier_attn = False
    args.var_individual = False
    args.var_decomp = False
    args.Self_Attention_Mechanism = False
    args.connection_probability = 0.85
    return args


def config_mlf(args):
    args.fixed_patch_num = 6
    args.MAP_alpha = 2
    args.MAP = True
    args.embed_dim = 3
    args.redundancy_scaling = True
    args.scal_all = [args.seq_len // 2, args.seq_len]
    args.patchLen_stride_all = []
    args.equal_patch_len = []
    for period_s in args.scal_all:
        args.patchLen_stride_all.append(
            [int(period_s / args.fixed_patch_num) * args.MAP_alpha,
             int(period_s / args.fixed_patch_num)])
        args.equal_patch_len.append(
            int(period_s / args.fixed_patch_num) * args.MAP_alpha)
    args.max_patch_len = args.patchLen_stride_all[-1][0]
    args.patch_squeeze = False
    args.squeeze_factor = [4 for _ in range(len(args.scal_all))]
    args.context_window = None
    args.threshold_patch_num = 7
    args.D_norm = False
    args.revin_norm = True
    args.patch_pad = True
    args.activation_tag = True
    args.LWI = True
    # MLF needs these
    args.d_model = 128
    args.d_ff = 256
    args.n_heads = 16
    args.e_layers = 3
    args.d_layers = 1
    args.dropout = 0.2
    args.fc_dropout = 0.2
    args.head_dropout = 0
    return args


def config_timexer(args):
    args.d_model = 128
    args.d_ff = 128
    args.e_layers = 2
    args.d_layers = 1
    args.expand = 2
    args.d_conv = 4
    args.top_k = 5
    args.num_kernels = 6
    args.n_heads = 8
    args.moving_avg = 25
    args.factor = 1
    args.channel_independence = 1
    args.dropout = 0.1
    args.patch_len = 16
    args.stride = 8
    return args


def config_cats(args):
    args.d_model = 256
    args.d_ff = 256
    args.n_heads = 16
    args.QAM_start = 0.1
    args.QAM_end = 0.2
    args.patch_len = 24
    args.stride = 24
    args.d_layers = 3
    args.query_independence = True
    args.store_attn = False
    return args


def config_pdf(args):
    args.n_heads = 4
    args.d_model = 16
    args.d_ff = 128
    args.period = [24]
    args.patch_len = [1]
    args.stride = [1]
    args.kernel_list = [3, 7, 11]
    args.add = False
    args.wo_conv = False
    args.serial_conv = False
    return args


def config_tfps(args):
    args.d_model = 128
    args.d_ff = 256
    args.n_heads = 16
    args.e_layers = 3
    args.d_layers = 1
    args.dropout = 0.2
    args.fc_dropout = 0.2
    args.head_dropout = 0
    args.patch_len = 16
    args.stride = 8
    args.padding_patch = 'end'
    args.revin = 1
    args.affine = 0
    args.subtract_last = 0
    args.decomposition = 0
    args.kernel_size = 25
    args.individual = 0
    args.T_num_expert = 8
    args.T_top_k = 1
    args.F_num_expert = 8
    args.F_top_k = 1
    args.eta = 5
    return args


MODEL_CONFIGS = {
    'LSINet':  (LSINet,  config_lsinet),
    'SEMixer': (SEMixer, config_semixer),
    'MLF':     (MLF,     config_mlf),
    'TimeXer': (TimeXer, config_timexer),
    'CATS':    (CATS,    config_cats),
    'PDF':     (PDF,     config_pdf),
    'TFPS':    (TFPS,    config_tfps),
}


def run_model(model_name, module, config_fn, batch_size=4, seq_len=96,
              pred_len=96, enc_in=1, label_len=48):
    """Build model, create noise data, run forward pass."""
    print(f'\n{"="*60}')
    print(f'  Model: {model_name}')
    print(f'{"="*60}')

    args = make_base_args(model_name, seq_len=seq_len, pred_len=pred_len,
                          enc_in=enc_in, label_len=label_len)
    args = config_fn(args)

    device = torch.device(f'cuda:{args.gpu}' if args.use_gpu else 'cpu')

    # build model
    model = module.Model(args).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f'  Parameters: {n_params:,}')

    # create random noise data
    batch_x = torch.randn(batch_size, seq_len, enc_in).float().to(device)
    batch_y = torch.randn(batch_size, label_len + pred_len, enc_in).float().to(device)
    batch_x_mark = torch.zeros(batch_size, seq_len, 4).float().to(device)
    batch_y_mark = torch.zeros(batch_size, label_len + pred_len, 4).float().to(device)

    dec_inp = torch.zeros(batch_size, pred_len, enc_in).float().to(device)
    dec_inp = torch.cat([batch_y[:, :label_len, :], dec_inp], dim=1).float()

    # forward
    with torch.no_grad():
        try:
            outputs = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        except Exception:
            outputs = model(batch_x)

        if model_name == 'LSINet':
            outputs, _ = outputs
        elif model_name == 'MLF':
            outputs, _, _ = outputs
        elif model_name == 'TFPS':
            _, _, outputs = outputs

    pred = outputs[:, -pred_len:, :]
    print(f'  Input shape:  {tuple(batch_x.shape)}')
    print(f'  Output shape: {tuple(pred.shape)}')
    print(f'  Output mean:  {pred.mean().item():.6f}')
    print(f'  Output std:   {pred.std().item():.6f}')
    print(f'  [OK] {model_name} forward pass succeeded!')
    return pred


if __name__ == '__main__':
    print('='*60)
    print('  Time Series Forecasting Models - Demo Run')
    print(f'  Device: {"CUDA" if torch.cuda.is_available() else "CPU"}')
    print('='*60)

    BATCH_SIZE = 4
    SEQ_LEN = 512
    PRED_LEN = 720
    ENC_IN = 1
    LABEL_LEN = 48

    results = {}
    for name, (module, config_fn) in MODEL_CONFIGS.items():
        try:
            pred = run_model(name, module, config_fn,
                             batch_size=BATCH_SIZE, seq_len=SEQ_LEN,
                             pred_len=PRED_LEN, enc_in=ENC_IN,
                             label_len=LABEL_LEN)
            results[name] = 'PASS'
        except Exception as e:
            print(f'  [FAIL] {name}: {e}')
            import traceback
            traceback.print_exc()
            results[name] = f'FAIL: {e}'


    print(f'\n{"="*60}')
    print('  Summary')
    print(f'{"="*60}')
    for name, status in results.items():
        tag = 'PASS' if status == 'PASS' else 'FAIL'
        print(f'  [{tag}] {name}')
    n_pass = sum(1 for v in results.values() if v == 'PASS')
    print(f'\n  {n_pass}/{len(results)} models passed.')
