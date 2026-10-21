#!/usr/bin/env bash
# Baseline: train.py, 15 epochs per dataset.
# --select_ratio 0.5 keeps a random half of each batch, matching the GREATS
# variants' --selection_ratio 0.5 so the comparison is same-budget.
# Checkpoints: ./runs/baseline/<dataset>/

cd "$(dirname "$0")" || exit 1

python train.py --data ETTh1 --dataset_path ../local_data --univariate --features M \
  --seq_len 96 --label_len 48 --pred_len 96 --batch_size 32 --num_workers 0 \
  --train_epochs 15 --learning_rate 1e-4 --patience 5 --select_ratio 0.5 \
  --checkpoints ./runs/baseline/ETTh1 --gpu 0

python train.py --data ETTh2 --dataset_path ../local_data --univariate --features M \
  --seq_len 96 --label_len 48 --pred_len 96 --batch_size 32 --num_workers 0 \
  --train_epochs 15 --learning_rate 1e-4 --patience 5 --select_ratio 0.5 \
  --checkpoints ./runs/baseline/ETTh2 --gpu 0

python train.py --data ETTm1 --dataset_path ../local_data --univariate --features M \
  --seq_len 96 --label_len 48 --pred_len 96 --batch_size 32 --num_workers 0 \
  --train_epochs 15 --learning_rate 1e-4 --patience 5 --select_ratio 0.5 \
  --checkpoints ./runs/baseline/ETTm1 --gpu 0

python train.py --data ETTm2 --dataset_path ../local_data --univariate --features M \
  --seq_len 96 --label_len 48 --pred_len 96 --batch_size 32 --num_workers 0 \
  --train_epochs 15 --learning_rate 1e-4 --patience 5 --select_ratio 0.5 \
  --checkpoints ./runs/baseline/ETTm2 --gpu 0

python train.py --data m4-weekly --dataset_path ../local_data --univariate --features M \
  --seq_len 96 --label_len 48 --pred_len 96 --batch_size 32 --num_workers 0 \
  --train_epochs 15 --learning_rate 1e-4 --patience 5 --select_ratio 0.5 \
  --checkpoints ./runs/baseline/m4-weekly --gpu 0

python train.py --data m4-hourly --dataset_path ../local_data --univariate --features M \
  --seq_len 96 --label_len 48 --pred_len 96 --batch_size 32 --num_workers 0 \
  --train_epochs 15 --learning_rate 1e-4 --patience 5 --select_ratio 0.5 \
  --checkpoints ./runs/baseline/m4-hourly --gpu 0

python train.py --data m4-quarterly --dataset_path ../local_data --univariate --features M \
  --seq_len 96 --label_len 48 --pred_len 96 --batch_size 32 --num_workers 0 \
  --train_epochs 15 --learning_rate 1e-4 --patience 5 --select_ratio 0.5 \
  --checkpoints ./runs/baseline/m4-quarterly --gpu 0

python train.py --data SWaT --dataset_path ../local_data --univariate --features M \
  --seq_len 96 --label_len 48 --pred_len 96 --batch_size 32 --num_workers 0 \
  --train_epochs 15 --learning_rate 1e-4 --patience 5 --select_ratio 0.5 \
  --downsample 0.01 --checkpoints ./runs/baseline/SWaT --gpu 0

python train.py --data electricity --dataset_path ../local_data --univariate --features M \
  --seq_len 96 --label_len 48 --pred_len 96 --batch_size 32 --num_workers 0 \
  --train_epochs 15 --learning_rate 1e-4 --patience 5 --select_ratio 0.5 \
  --downsample 0.01 --checkpoints ./runs/baseline/electricity --gpu 0

python train.py --data weather --dataset_path ../local_data --univariate --features M \
  --seq_len 96 --label_len 48 --pred_len 96 --batch_size 32 --num_workers 0 \
  --train_epochs 15 --learning_rate 1e-4 --patience 5 --select_ratio 0.5 \
  --downsample 0.1 --checkpoints ./runs/baseline/weather --gpu 0

python train.py --data traffic --dataset_path ../local_data --univariate --features M \
  --seq_len 96 --label_len 48 --pred_len 96 --batch_size 32 --num_workers 0 \
  --train_epochs 15 --learning_rate 1e-4 --patience 5 --select_ratio 0.5 \
  --downsample 0.01 --checkpoints ./runs/baseline/traffic --gpu 0

python train.py --data national_illness --dataset_path ../local_data --univariate --features M \
  --seq_len 96 --label_len 48 --pred_len 96 --batch_size 32 --num_workers 0 \
  --train_epochs 15 --learning_rate 1e-4 --patience 5 --select_ratio 0.5 \
  --checkpoints ./runs/baseline/national_illness --gpu 0

python train.py --data exchange_rate --dataset_path ../local_data --univariate --features M \
  --seq_len 96 --label_len 48 --pred_len 96 --batch_size 32 --num_workers 0 \
  --train_epochs 15 --learning_rate 1e-4 --patience 5 --select_ratio 0.5 \
  --checkpoints ./runs/baseline/exchange_rate --gpu 0
