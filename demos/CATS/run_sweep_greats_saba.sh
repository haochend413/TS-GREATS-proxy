#!/usr/bin/env bash
# SABA: train_greats_saba.py, 15 epochs per dataset. Each dataset guides itself.
# Every SAGA flag is identical to run_sweep_greats_saga.sh, so the pair of sweeps
# isolates exactly one variable: the --saba curvature correction.
# --saba_damping is relative to mean(diag_h), so it is scale-free.
# Checkpoints: ./runs/greats_saba/<dataset>/

cd "$(dirname "$0")" || exit 1

python train_greats_saba.py --data ETTh1 --greats_data ETTh1 --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --selection_ratio 0.5 --greats_start_step 100 --select_ratio 0.5 \
  --saga_pool_size 4096 --saga_init_size 4096 --saga_batch_size 32 \
  --saga_chunk_size 64 --saga_proj_rank 8 \
  --saba --saba_damping 1e-3 --track_val_reduction \
  --checkpoints ./runs/greats_saba/ETTh1 --gpu 0

python train_greats_saba.py --data ETTh2 --greats_data ETTh2 --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --selection_ratio 0.5 --greats_start_step 100 --select_ratio 0.5 \
  --saga_pool_size 4096 --saga_init_size 4096 --saga_batch_size 32 \
  --saga_chunk_size 64 --saga_proj_rank 8 \
  --saba --saba_damping 1e-3 --track_val_reduction \
  --checkpoints ./runs/greats_saba/ETTh2 --gpu 0

python train_greats_saba.py --data ETTm1 --greats_data ETTm1 --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --selection_ratio 0.5 --greats_start_step 100 --select_ratio 0.5 \
  --saga_pool_size 4096 --saga_init_size 4096 --saga_batch_size 32 \
  --saga_chunk_size 64 --saga_proj_rank 8 \
  --saba --saba_damping 1e-3 --track_val_reduction \
  --checkpoints ./runs/greats_saba/ETTm1 --gpu 0

python train_greats_saba.py --data ETTm2 --greats_data ETTm2 --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --selection_ratio 0.5 --greats_start_step 100 --select_ratio 0.5 \
  --saga_pool_size 4096 --saga_init_size 4096 --saga_batch_size 32 \
  --saga_chunk_size 64 --saga_proj_rank 8 \
  --saba --saba_damping 1e-3 --track_val_reduction \
  --checkpoints ./runs/greats_saba/ETTm2 --gpu 0

python train_greats_saba.py --data m4-weekly --greats_data m4-weekly --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --selection_ratio 0.5 --greats_start_step 100 --select_ratio 0.5 \
  --saga_pool_size 4096 --saga_init_size 4096 --saga_batch_size 32 \
  --saga_chunk_size 64 --saga_proj_rank 8 \
  --saba --saba_damping 1e-3 --track_val_reduction \
  --checkpoints ./runs/greats_saba/m4-weekly --gpu 0

python train_greats_saba.py --data m4-hourly --greats_data m4-hourly --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --selection_ratio 0.5 --greats_start_step 100 --select_ratio 0.5 \
  --saga_pool_size 4096 --saga_init_size 4096 --saga_batch_size 32 \
  --saga_chunk_size 64 --saga_proj_rank 8 \
  --saba --saba_damping 1e-3 --track_val_reduction \
  --checkpoints ./runs/greats_saba/m4-hourly --gpu 0

python train_greats_saba.py --data m4-quarterly --greats_data m4-quarterly --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --selection_ratio 0.5 --greats_start_step 100 --select_ratio 0.5 \
  --saga_pool_size 4096 --saga_init_size 4096 --saga_batch_size 32 \
  --saga_chunk_size 64 --saga_proj_rank 8 \
  --saba --saba_damping 1e-3 --track_val_reduction \
  --checkpoints ./runs/greats_saba/m4-quarterly --gpu 0

python train_greats_saba.py --data SWaT --greats_data SWaT --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --selection_ratio 0.5 --greats_start_step 100 --select_ratio 0.5 \
  --saga_pool_size 4096 --saga_init_size 4096 --saga_batch_size 32 \
  --saga_chunk_size 64 --saga_proj_rank 8 \
  --saba --saba_damping 1e-3 --track_val_reduction \
  --downsample 0.01 --checkpoints ./runs/greats_saba/SWaT --gpu 0

python train_greats_saba.py --data electricity --greats_data electricity --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --selection_ratio 0.5 --greats_start_step 100 --select_ratio 0.5 \
  --saga_pool_size 4096 --saga_init_size 4096 --saga_batch_size 32 \
  --saga_chunk_size 64 --saga_proj_rank 8 \
  --saba --saba_damping 1e-3 --track_val_reduction \
  --downsample 0.01 --checkpoints ./runs/greats_saba/electricity --gpu 0

python train_greats_saba.py --data weather --greats_data weather --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --selection_ratio 0.5 --greats_start_step 100 --select_ratio 0.5 \
  --saga_pool_size 4096 --saga_init_size 4096 --saga_batch_size 32 \
  --saga_chunk_size 64 --saga_proj_rank 8 \
  --saba --saba_damping 1e-3 --track_val_reduction \
  --downsample 0.1 --checkpoints ./runs/greats_saba/weather --gpu 0

python train_greats_saba.py --data traffic --greats_data traffic --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --selection_ratio 0.5 --greats_start_step 100 --select_ratio 0.5 \
  --saga_pool_size 4096 --saga_init_size 4096 --saga_batch_size 32 \
  --saga_chunk_size 64 --saga_proj_rank 8 \
  --saba --saba_damping 1e-3 --track_val_reduction \
  --downsample 0.01 --checkpoints ./runs/greats_saba/traffic --gpu 0

python train_greats_saba.py --data national_illness --greats_data national_illness --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --selection_ratio 0.5 --greats_start_step 100 --select_ratio 0.5 \
  --saga_pool_size 4096 --saga_init_size 4096 --saga_batch_size 32 \
  --saga_chunk_size 64 --saga_proj_rank 8 \
  --saba --saba_damping 1e-3 --track_val_reduction \
  --checkpoints ./runs/greats_saba/national_illness --gpu 0

python train_greats_saba.py --data exchange_rate --greats_data exchange_rate --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --selection_ratio 0.5 --greats_start_step 100 --select_ratio 0.5 \
  --saga_pool_size 4096 --saga_init_size 4096 --saga_batch_size 32 \
  --saga_chunk_size 64 --saga_proj_rank 8 \
  --saba --saba_damping 1e-3 --track_val_reduction \
  --checkpoints ./runs/greats_saba/exchange_rate --gpu 0
