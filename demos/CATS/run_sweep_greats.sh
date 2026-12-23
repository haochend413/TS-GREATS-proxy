#!/usr/bin/env bash
# GREATS: train_greats.py, 15 epochs per dataset. Each dataset guides itself.
# --guiding_size 32 matches --saga_batch_size 32 in the SAGA/SABA sweeps.
# --select_ratio 0.5 during warmup matches the baseline.
# Checkpoints: ./runs/greats/<dataset>/

cd "$(dirname "$0")" || exit 1

python train_greats.py --data ETTh1 --greats_data ETTh1 --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --guiding_size 32 --guiding_random --selection_ratio 0.5 --greats_start_step 100 \
  --select_ratio 0.5 --checkpoints ./runs/greats/ETTh1 --gpu 0

python train_greats.py --data ETTh2 --greats_data ETTh2 --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --guiding_size 32 --guiding_random --selection_ratio 0.5 --greats_start_step 100 \
  --select_ratio 0.5 --checkpoints ./runs/greats/ETTh2 --gpu 0

python train_greats.py --data ETTm1 --greats_data ETTm1 --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --guiding_size 32 --guiding_random --selection_ratio 0.5 --greats_start_step 100 \
  --select_ratio 0.5 --checkpoints ./runs/greats/ETTm1 --gpu 0

python train_greats.py --data ETTm2 --greats_data ETTm2 --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --guiding_size 32 --guiding_random --selection_ratio 0.5 --greats_start_step 100 \
  --select_ratio 0.5 --checkpoints ./runs/greats/ETTm2 --gpu 0

python train_greats.py --data m4-weekly --greats_data m4-weekly --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --guiding_size 32 --guiding_random --selection_ratio 0.5 --greats_start_step 100 \
  --select_ratio 0.5 --checkpoints ./runs/greats/m4-weekly --gpu 0

python train_greats.py --data m4-hourly --greats_data m4-hourly --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --guiding_size 32 --guiding_random --selection_ratio 0.5 --greats_start_step 100 \
  --select_ratio 0.5 --checkpoints ./runs/greats/m4-hourly --gpu 0

python train_greats.py --data m4-quarterly --greats_data m4-quarterly --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --guiding_size 32 --guiding_random --selection_ratio 0.5 --greats_start_step 100 \
  --select_ratio 0.5 --checkpoints ./runs/greats/m4-quarterly --gpu 0

python train_greats.py --data SWaT --greats_data SWaT --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --guiding_size 32 --guiding_random --selection_ratio 0.5 --greats_start_step 100 \
  --select_ratio 0.5 --downsample 0.01 --checkpoints ./runs/greats/SWaT --gpu 0

python train_greats.py --data electricity --greats_data electricity --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --guiding_size 32 --guiding_random --selection_ratio 0.5 --greats_start_step 100 \
  --select_ratio 0.5 --downsample 0.01 --checkpoints ./runs/greats/electricity --gpu 0

python train_greats.py --data weather --greats_data weather --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --guiding_size 32 --guiding_random --selection_ratio 0.5 --greats_start_step 100 \
  --select_ratio 0.5 --downsample 0.1 --checkpoints ./runs/greats/weather --gpu 0

python train_greats.py --data traffic --greats_data traffic --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --guiding_size 32 --guiding_random --selection_ratio 0.5 --greats_start_step 100 \
  --select_ratio 0.5 --downsample 0.01 --checkpoints ./runs/greats/traffic --gpu 0

python train_greats.py --data national_illness --greats_data national_illness --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --guiding_size 32 --guiding_random --selection_ratio 0.5 --greats_start_step 100 \
  --select_ratio 0.5 --checkpoints ./runs/greats/national_illness --gpu 0

python train_greats.py --data exchange_rate --greats_data exchange_rate --dataset_path ../local_data \
  --univariate --features M --seq_len 96 --label_len 48 --pred_len 96 \
  --batch_size 32 --num_workers 0 --train_epochs 15 --learning_rate 1e-4 --patience 5 \
  --guiding_size 32 --guiding_random --selection_ratio 0.5 --greats_start_step 100 \
  --select_ratio 0.5 --checkpoints ./runs/greats/exchange_rate --gpu 0
