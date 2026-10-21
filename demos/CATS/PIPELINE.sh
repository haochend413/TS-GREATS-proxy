# Coarse-trend forecasting -> constructed test set -> GREATS data selection.
# Not a script to execute — a list of commands to paste one block at a time.
# Run from demos/CATS.
#
#   1  inspect the series and the coarsening it is about to get
#   2  train a coarse model on train+val
#   3  forecast the WHOLE test span as one prediction, rebuild it at full
#      resolution, measure the gap, export two guiding sets
#   4  variant: residual amplitude matched to the real test
#   5  GREATS guided by real validation data      (the control)
#   6  GREATS guided by the constructed test data (the thing being tested)
#   7  score both arms on the real test span


DATA=electricity
CH=5

# Coarse model geometry. PRED_LEN is the consequential one: it fixes
# G = test_span / PRED_LEN, the raw steps per predicted point, because the test
# span must come out as exactly PRED_LEN points. Larger PRED_LEN -> smaller G ->
# more training windows but a coarser forecast. SEQ_LEN > PRED_LEN is what makes
# step 3's input reach back past val into train.
SEQ_LEN=384
PRED_LEN=96

# Low-pass width as a multiple of each pooling factor. The factors themselves
# are written out in the commands rather than kept here: zsh does not word-split
# an unquoted variable, so FACTORS="2 3 5 8 10 0" would arrive as one argument
# and argparse would reject it.
SMOOTH_SCALE=18.5

# GREATS geometry — raw resolution, unrelated to the coarse model's lengths.
G_SEQ_LEN=96
G_PRED_LEN=96
G_EPOCHS=15

EPOCHS=200
RUN=./runs/${DATA}_c${CH}
OUT=./pipe/${DATA}_c${CH}


# ===========================================================================
# 0. BUILD THE TRAINING SET  (split -> downsample -> smooth -> windows,
#    padded with synthetic data). Independent of steps 1-7; run it first if you
#    want the three CSVs.
# ===========================================================================

# 0a. Dry run — real windows only, no synthetic data, a couple of seconds. This
#     is how you choose PRED_LEN: it prints G = test_len / PRED_LEN and how many
#     real samples that leaves. On ETTh1 c6 at SEQ_LEN 384:
#         PRED_LEN  48 -> G=36 ->     4 real samples   (unusable)
#         PRED_LEN  96 -> G=18 ->   392
#         PRED_LEN 192 -> G= 9 -> 1,167
#     Halving PRED_LEN halves G, which doubles the raw span of a sample and so
#     collapses the count. Settle this before generating anything.

python build_samples.py \
    --data $DATA --dataset_path ../local_data --channel $CH \
    --seq_len $SEQ_LEN --pred_len $PRED_LEN \
    --n_kernelsynth 0 --n_tsmixup 0 \
    --out_dir ./samples/${DATA}_c${CH}

# 0b. The real thing. --smooth_coarse is in COARSE steps and runs after pooling,
#     so it tidies the coarse trajectory but cannot undo aliasing. --presmooth is
#     in RAW steps and runs before pooling — that is the one that anti-aliases;
#     2*G is the usual minimum, so 36 at G=18.

python build_samples.py \
    --data $DATA --dataset_path ../local_data --channel $CH \
    --seq_len $SEQ_LEN --pred_len $PRED_LEN \
    --presmooth 36 --smooth_coarse 4 --smooth_kernel hann \
    --sample_stride 1 \
    --n_kernelsynth 5000 --max_kernels 5 \
    --n_tsmixup 5000 --mixup_max_k 3 --mixup_alpha 1.5 \
    --out_dir ./samples/${DATA}_c${CH}

# 0c. Look at what came out. The printed table is the quick check: kernelsynth
#     should be much rougher than real with weaker autocorrelation (a broad
#     prior, deliberately not this dataset), while tsmixup should track real's
#     roughness and autocorrelation with a wider spread.

python visualize_samples.py --dir ./samples/${DATA}_c${CH} --n 6
python visualize_samples.py --dir ./samples/${DATA}_c${CH} --overlay --normalize


# --- 1. inspect -------------------------------------------------------------
# No model, runs in seconds. Look at $OUT/01_series.png: the lower panel is what
# the model will actually learn. Too flat -> lower --smooth_window; too jagged ->
# raise it. Re-run until it looks like the trend you want, then go to step 2.
#
# Pooling factors: several at once. Each produces its own windows and they are
# concatenated, so one model trains across all these time scales. The 0 resolves
# to G = test_span / pred_len — the scale step 3 must forecast at — which alone
# would give only 397 windows; the small factors bring the total to 27,789.
#
# --smooth_scale states the low-pass as a multiple of F, so each scale gets its
# own width (37 56 92 148 185 500 here). 18.5 is the ratio a fixed 500 had at
# F=27. Do NOT use a fixed --smooth_window with several scales: 500 raw steps on
# an F=2 window, which spans 768 steps, leaves 3.3% of the variance.
#
# No --window_stride, so it defaults to F per scale — one coarse step apart at
# every scale, the natural analogue of stride 1.

python pipeline_coarse.py --stage data \
    --data $DATA --dataset_path ../local_data --channel $CH \
    --seq_len $SEQ_LEN --pred_len $PRED_LEN --downsample_factor 2 3 5 8 10 0 \
    --smooth_scale $SMOOTH_SCALE --smooth_kernel hann --smooth_causal \
    --train_on train+val \
    --checkpoints $RUN --out_dir $OUT


# --- 2. train the coarse model ----------------------------------------------
#
# TWO CHOICES HERE. 2a is the CATS model; 2b is Sundial. Everything after this
# step is identical either way — pipeline_coarse.py reads which one a run holds
# out of its config.json — so the pair is a controlled comparison of the trend
# model with the data, the geometry and the coarsening held fixed.
#
# --- 2a. CATS ---------------------------------------------------------------
# Prints one row per scale — F, stride, raw span, smoothing width, window count.
# Expect "! no test score this run": at the larger factors no window fits inside
# val or test, so there are no per-epoch numbers and the last epoch is the pick.
# best_e*.pth is written every epoch regardless of improvement, and --patience
# is inert in this script.

python train_coarse.py \
    --data $DATA --dataset_path ../local_data \
    --univariate --channels $CH --features M \
    --seq_len $SEQ_LEN --label_len 0 --pred_len $PRED_LEN --train_on train+val \
    --downsample_factor 2 3 5 8 10 0 --downsample_method mean \
    --smooth_scale $SMOOTH_SCALE --smooth_kernel hann --smooth_causal \
    --batch_size 32 --train_epochs $EPOCHS --learning_rate 1e-4 --eval_every_epoch \
    --checkpoints $RUN --gpu 0


# --- 2b. Sundial (alternative to 2a) ----------------------------------------
# thuml/sundial-base-128m, 128M pretrained params, fine-tuned with its own
# flow-matching loss. Same data flags as 2a; what differs is the model and what
# a forecast is — Sundial's head is a sampler, so step 3 gets a fan of futures
# rather than one line.
#
#     pip install transformers          # first run downloads ~513 MB from the hub
#
# The three flags that are NOT just 2a's defaults renamed:
#   --learning_rate 1e-5  the script's own default. 1e-4 on pretrained weights
#                         with a few thousand windows walks away from the
#                         pretraining, which is the thing being borrowed.
#   --freeze_backbone     trains the flow head only (12.5M of 128.3M). Start here:
#                         one channel of one dataset is a small enough training
#                         set that full fine-tuning mostly memorises it. Drop the
#                         flag once you have the frozen number to beat.
#   --save_every          checkpoints are ~513 MB, so they are not written every
#                         epoch. The last epoch always is, so --ckpt best_e$EPOCHS
#                         resolves either way.
#
# SEQ_LEN must be a multiple of 16 (Sundial's patch length) — 384 is. PRED_LEN
# must be <= 720. Both are coarse steps, so neither binds at this geometry.

SRUN=./runs/${DATA}_c${CH}_sundial
SOUT=./pipe/${DATA}_c${CH}_sundial
S_EPOCHS=50

python train_sundial.py \
    --data $DATA --dataset_path ../local_data \
    --univariate --channels $CH --features M \
    --seq_len $SEQ_LEN --label_len 0 --pred_len $PRED_LEN --train_on train+val \
    --downsample_factor 2 3 5 8 10 0 --downsample_method mean \
    --smooth_scale $SMOOTH_SCALE --smooth_kernel hann --smooth_causal \
    --batch_size 16 --train_epochs $S_EPOCHS --learning_rate 1e-5 \
    --freeze_backbone --eval_every_epoch --save_every 10 \
    --checkpoints $SRUN --gpu 0

# Read the epoch lines, not the flow loss. flow_loss is a denoising objective
# against a random interpolation time and barely moves even when the forecast
# improves; test_mse / test_crps are the numbers. CRPS is there because MSE
# scores only the median and cannot see a model that has stopped producing
# spread — which is the failure mode fine-tuning a generative head on a small
# set actually has.


# --- 3. generate, reconstruct, measure, export ------------------------------
# Everything else comes from $RUN/config.json. Writes 03_test.png, 04_constructed
# .png, 05_gap.png, metrics.json, and two guide CSVs into ../local_data.
#
# Read in order: 03_test (raw MSE vs the printed flat-mean baseline),
# 04_constructed (is "std built" close to "std real"?), then the stage-5 verdict.
# If the verdict says "no", the constructed guide is not closer to test than val
# is, and steps 5-7 are unlikely to show anything.
#
# This also prints the exact step-5/6 commands with the ranges filled in.

python pipeline_coarse.py --stage all \
    --checkpoints $RUN --ckpt best_e${EPOCHS} \
    --data $DATA --dataset_path ../local_data --out_dir $OUT \
    --greats_seq_len $G_SEQ_LEN --greats_pred_len $G_PRED_LEN \
    --guide_content constructed real_val


# --- 3b. the same, off the Sundial run --------------------------------------
# No --arch: it comes out of $SRUN/config.json. --num_samples is a free choice
# made here rather than a property of the run, because the head is a sampler —
# 20 is the model card's own example and is cheap (the samples share their
# conditioning; see the wall-clock table in Sundial/README.md).
#
# 03_test.png now shows the 12/20/... members, a 10-90% band and the median;
# 04_constructed.png shades the trend band behind the one future that was
# actually used. Stage 3 also prints CRPS and the mean spread. Read the spread
# against the median's own RMSE: much smaller means the model is overconfident,
# and stage 5's verdict is then resting on a trend it had no right to be sure of.
#
# --gen_reduce is where the fan collapses to the single series stages 4-6 need.
# median by default; mean scores slightly better on MSE but is flatter than any
# member, which is the wrong trade when the next stage asks whether the result
# *looks* like test data.

python pipeline_coarse.py --stage all \
    --checkpoints $SRUN --ckpt best_e${S_EPOCHS} \
    --data $DATA --dataset_path ../local_data --out_dir $SOUT \
    --num_samples 20 --gen_reduce median --dump --log \
    --greats_seq_len $G_SEQ_LEN --greats_pred_len $G_PRED_LEN \
    --guide_content constructed real_val

# --dump writes $SOUT/arrays.npz — z, the coarse history/truth, the whole
# [S, pred_len] ensemble, and trend/residual/built at raw resolution, all in the
# scaled space the printed MSEs are in (scaler_mean/scaler_std are in the file to
# get back to original units). --log saves the console, which is the only place
# the stage-5 table and its verdict exist.

# Zero-shot Sundial — no fine-tuning at all. Run it before step 2b, not after:
# if the published weights already produce a constructed test that beats val in
# stage 5, the fine-tuning has to beat *that*, not the CATS baseline.

python pipeline_coarse.py --stage all --arch sundial --zero_shot \
    --checkpoints $SRUN \
    --data $DATA --dataset_path ../local_data --out_dir ${SOUT}_zeroshot \
    --num_samples 20 --guide_content constructed

# One guide per plausible future, instead of one per summary. Each K exports a
# different member as the constructed test, all sharing the layout and scaler,
# so steps 5-7 can be run across them and the spread of the *result* measured
# rather than the spread of the forecast. This is the fullest use of a
# generative trend model, and the reason to have one.
#
#     for K in 0 1 2 3 4; do
#         python pipeline_coarse.py --stage select \
#             --checkpoints $SRUN --ckpt best_e${S_EPOCHS} \
#             --data $DATA --dataset_path ../local_data --out_dir ${SOUT}_k$K \
#             --num_samples 20 --gen_reduce sample --gen_sample_idx $K \
#             --guide_dir ../local_data --guide_content constructed
#     done
#
# NOTE: every K writes to the same guide_${DATA}_c${CH}_constructed.csv, so move
# or rename each one before the next iteration. Member K is the same draw in
# every one of those runs because --gen_seed (default 0) reseeds immediately
# before stage 3 samples; pass --gen_seed -1 if you want fresh futures instead.


# --- 4. variant: rescaled residual (optional) -------------------------------
# The built series is usually under-dispersed because val's residual is smaller
# than the test's. This matches the amplitude. Picking 1.25 by looking at the
# test's own residual std leaks one number, so treat it as a sensitivity check,
# not a result.

python pipeline_coarse.py --stage gap \
    --checkpoints $RUN --ckpt best_e${EPOCHS} \
    --data $DATA --dataset_path ../local_data --out_dir ${OUT}_scaled \
    --residual_scale 1.25


# --- 5. GREATS guided by real validation data (control) ---------------------
# The ranges below are for electricity at SEQ_LEN 384 / PRED_LEN 96. They move
# with the series length and the geometry, so if you change either, they change.
# They exist
# ONLY to place the guiding window on the exported block — do not reuse them for
# evaluation. For any other dataset or geometry, copy the command step 3 printed
# instead of editing these by hand.

python train_greats.py \
    --data $DATA --greats_data guide_${DATA}_c${CH}_real_val \
    --dataset_path ../local_data \
    --univariate --channels $CH --features M \
    --seq_len $G_SEQ_LEN --label_len 0 --pred_len $G_PRED_LEN \
    --train_range 0 23673 --val_range 23673 26073 --test_range 26073 26265 \
    --batch_size 32 --num_workers 0 --train_epochs $G_EPOCHS --learning_rate 1e-4 \
    --guiding_size 32 --guiding_random --selection_ratio 0.5 --greats_start_step 100 \
    --checkpoints ./runs/greats_real_val_c${CH}/${DATA} --gpu 0


# --- 6. GREATS guided by the constructed test data --------------------------
# Identical to step 5 except --greats_data and --checkpoints, so the guide is
# the only variable. Both select from the same real training pool [0, 23673).

python train_greats.py \
    --data $DATA --greats_data guide_${DATA}_c${CH}_constructed \
    --dataset_path ../local_data \
    --univariate --channels $CH --features M \
    --seq_len $G_SEQ_LEN --label_len 0 --pred_len $G_PRED_LEN \
    --train_range 0 23673 --val_range 23673 26073 --test_range 26073 26265 \
    --batch_size 32 --num_workers 0 --train_epochs $G_EPOCHS --learning_rate 1e-4 \
    --guiding_size 32 --guiding_random --selection_ratio 0.5 --greats_start_step 100 \
    --checkpoints ./runs/greats_constructed_c${CH}/${DATA} --gpu 0


# --- 7. compare both arms on the real test span -----------------------------
# The natural 80/10/10 ranges, NOT the guide-placement ones above: under those,
# "test" is a 192-step sliver. A warning that the evaluation range overlaps the
# runs' train span is expected — the runs trained through the natural val — and
# does not affect the test split, which is the only one scored here.
#
# If greats_constructed sits below greats_real_val, guiding on generated test
# data selected better training samples than guiding on validation data.

python viz_epoch_curves.py \
    --dataset $DATA --runs_root ./runs \
    --methods greats_constructed_c${CH} greats_real_val_c${CH} \
    --epochs $G_EPOCHS --splits test --eval_splits test \
    --univariate --channels $CH \
    --train_range 0 21043 --val_range 21043 23673 --test_range 23673 26304 \
    --gpu 0


# --- variations -------------------------------------------------------------
# Single scale instead: train only at the factor step 3 forecasts at. Fewer
# windows (397 here vs 27,789) but no reliance on the model generalising across
# scales, and a fixed smoothing width is then safe.
#
#     --downsample_factor 0 --smooth_window 500 --window_stride 24
#
# Lighter smoothing: --smooth_scale 2 is the minimum that stops pooling from
# aliasing; everything above is you choosing how much detail to discard.
#
# Oracle ceiling: a third arm guided by the real test span. Reads how much
# headroom is left, is a leak in anything you report.
#
#     --guide_content constructed real_val real_test
#
# Another dataset: change DATA and CH, re-run steps 1-3, then copy the step-5/6
# commands that step 3 prints — G and every range boundary move with the series
# length. Weather c1, for instance, is G=54 with ranges 0 47425 / 47425 52417 /
# 52417 52609, and natural ranges 0 42156 / 42156 47425 / 47425 52696.


# ===========================================================================
# GAPPED PIPELINE  (alternative to steps 0-3 above)
#
# No downsampling. Every sample is  [history][gap: invisible][target], so the
# model forecasts a fixed distance ahead. The test span is then covered chunk by
# chunk, each chunk from REAL pre-test history — no recursion, no compounding,
# and no coarse resolution to reconcile.
#
# The gap makes that possible: chunk k's history ends at origin + k*stride - gap,
# which is real data whenever k*stride <= gap. --gap 0 picks test_len - pred_len,
# the smallest gap that reaches every chunk.
#
# Sample count is  train+val - seq_len - test_len + 1  and does NOT depend on
# pred_len, so unlike the coarse pipeline the geometry is hard to starve:
# ETTh1 gives ~13.5k, electricity ~20.7k, weather ~41.8k.
# ===========================================================================

DIR=./gapped/${DATA}_c${CH}
GRUN=./runs/gapped_${DATA}_c${CH}


# --- G1. tune the despike threshold ----------------------------------------
# Seconds, because --sample_stride 500 writes 28 rows instead of 13,553 and
# --n_tsmixup 0 skips the mixtures. Only the "N points changed" line matters.
# On ETTh1 c6: k=3 rewrites 6.1% of the series (too much — that is a filter
# reshaping data), k=5 rewrites 2.0%. The script warns above 5%.

python build_gapped.py \
    --data $DATA --dataset_path ../local_data --channel $CH \
    --seq_len $SEQ_LEN --pred_len $PRED_LEN --gap 0 \
    --outlier_method hampel --outlier_window 25 --outlier_threshold 5 \
    --smooth_method savgol --smooth_window 25 --savgol_order 2 --smooth_causal \
    --sample_stride 500 --n_tsmixup 0 \
    --out_dir $DIR


# --- G2. build for real ----------------------------------------------------
# Despike runs BEFORE smoothing: a spike smoothed first is not removed, only
# spread over the filter width. Both settings go into meta.json so
# generate_gapped.py replays them exactly.

python build_gapped.py \
    --data $DATA --dataset_path ../local_data --channel $CH \
    --seq_len $SEQ_LEN --pred_len $PRED_LEN --gap 0 \
    --outlier_method hampel --outlier_window 25 --outlier_threshold 5 \
    --smooth_method savgol --smooth_window 25 --savgol_order 2 --smooth_causal \
    --sample_stride 1 --n_tsmixup 5000 --mixup_max_k 3 --mixup_alpha 1.5 \
    --out_dir $DIR

python visualize_samples.py --dir $DIR --n 6


# --- G3. train -------------------------------------------------------------
# --sample_norm none is required, not optional: at a gap of 1,646 the target
# sits a median 2.5 input-std from its own input, so normalising by input
# statistics asks the model to predict a level it cannot see. Measured at 3
# epochs, holdout MSE 10.46 (input) vs 0.79 (none).

python train_samples.py --dir $DIR \
    --sources real tsmixup --sample_norm none \
    --train_epochs $EPOCHS --batch_size 64 --learning_rate 1e-4 --holdout 64 \
    --checkpoints $GRUN --gpu 0


# --- G4. generate the test span, and measure how close it is ---------------
# --residual_source val adds back z - smooth(z) before comparing: the generated
# series lives in the smoothed domain and would look distant from raw test for
# that reason alone. The verdict block answers the same question stage 5 does.

python generate_gapped.py --dir $DIR \
    --checkpoints $GRUN --ckpt best_e${EPOCHS} \
    --gap_measure --residual_source val \
    --gap_window 96 --gap_stride 1 --gpu 0
