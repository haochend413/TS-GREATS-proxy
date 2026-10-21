#!/usr/bin/env bash
# Stage runner for the leave-one-block-out guiding-set ablation.
#
# The geometry flags have to agree across all three scripts or plot_ablation.py
# refuses to plot, so they live here once and every stage reads them from the
# same place. Override any of them from the environment:
#
#   DATA=electricity CH=5 EPOCHS=20 ./ablation.sh gap
#
# Usage:
#   ./ablation.sh gap                 # 1. distances + timeline plot   (no GPU, ~2 min)
#   ./ablation.sh check               # 2a. verify the data patch reaches every arm
#   ./ablation.sh dry                 # 2b. print each arm's command line, train nothing
#   ./ablation.sh train [METHOD ...]  # 2c. the sweep      (default: all three arms)
#   ./ablation.sh plot                # 3. figures + table
#   ./ablation.sh predict SPEC ...    # 4. run trained models, plot their forecasts
#                                     #    SPEC = method:split[:seed[:epoch]]
#   ./ablation.sh status              # what is done so far
#   ./ablation.sh all                 # gap -> check -> train -> plot
#
# One arm at a time, one GPU each, into the same OUT — results.json merges:
#   MODEL="--d_model 128" EXTRA_GREATS="--guiding_size 64" ./ablation.sh train greats
#
#   GPU=0 ./ablation.sh train baseline &
#   GPU=1 ./ablation.sh train greats &
#   GPU=2 ./ablation.sh train saba_greats &

# No `set -u`: bash 3.2 (the /bin/bash macOS ships) treats "$@" with zero
# positional arguments as an unbound variable, which every optional-argument
# stage below hits. Defaults are written as ${VAR:-...} instead.
set -eo pipefail
cd "$(dirname "$0")"

# --- what to run on ---------------------------------------------------------
PY=${PY:-python}
DATA=${DATA:-ETTh1}
CH=${CH:-6}                      # channel index or column name
DATA_PATH=${DATA_PATH:-../local_data}

# --- geometry (must be identical for gap / train / plot) --------------------
SEQ_LEN=${SEQ_LEN:-96}
LABEL_LEN=${LABEL_LEN:-48}
PRED_LEN=${PRED_LEN:-96}
N_SPLITS=${N_SPLITS:-9}
CONTEXT=${CONTEXT:-}             # set to 1 for dataset.py's reach-back convention

# --- training ---------------------------------------------------------------
EPOCHS=${EPOCHS:-15}
BATCH=${BATCH:-32}
LR=${LR:-1e-4}
SELECT_RATIO=${SELECT_RATIO:-0.5}
SEEDS=${SEEDS:-0}                # e.g. SEEDS="0 1 2"
SPLITS=${SPLITS:-}               # e.g. SPLITS="0 4 8"; empty = all
GPU=${GPU:-0}
MODEL=${MODEL:-}                 # flags for run_ablation.py itself, applied to every
                                 # arm, e.g. MODEL="--d_model 128 --d_layers 2"
# Per-arm passthrough. The arms do not share a flag vocabulary, so a --fisher_*
# flag handed to the baseline is a parse error — hence one variable per arm.
EXTRA_ALL=${EXTRA_ALL:-}
EXTRA_BASELINE=${EXTRA_BASELINE:-}
EXTRA_GREATS=${EXTRA_GREATS:-}
EXTRA_SABA_GREATS=${EXTRA_SABA_GREATS:-}

# --- gap measurement --------------------------------------------------------
REPRS=${REPRS:-"revin"}          # add "raw stats" back for the level-drift contrast
POOL=${POOL:-2000}
N_SAMPLES=${N_SAMPLES:-500}
REPEATS=${REPEATS:-8}
NO_C2ST=${NO_C2ST:-1}            # the classifier test is the slow one; 0 to include
GAP_NORM=${GAP_NORM:-null}       # 02_gap.png y-scaling: null | max | minmax | none

# --- reading the results ----------------------------------------------------
PRED_EPOCH=${PRED_EPOCH:-selected}   # which checkpoint: selected | final | best | N
PRED_WINDOWS=${PRED_WINDOWS:-4}      # individual windows drawn in 07_windows.png
PRED_CONTEXT=${PRED_CONTEXT:-300}    # pre-test timesteps drawn for orientation
UNSCALE=${UNSCALE:-}                 # set to 1 to plot in the data's own units
GAP_REPR=${GAP_REPR:-revin}
GAP_METRIC=${GAP_METRIC:-mmd2}
METRIC=${METRIC:-mse}
SUMMARY=${SUMMARY:-selected}

OUT=${OUT:-./ablation/${DATA}_ch${CH}}
METHODS_DEFAULT="baseline greats saba_greats"

GEOM=(--data $DATA --dataset_path $DATA_PATH --channel $CH
      --seq_len $SEQ_LEN --label_len $LABEL_LEN --pred_len $PRED_LEN
      --n_splits $N_SPLITS)
if [ -n "$CONTEXT" ]; then GEOM+=(--context); fi

banner() { printf '\n\033[1m== %s ==\033[0m  %s\n' "$1" "$OUT"; }

stage_gap() {
    banner "1. gap"
    local c2st=""
    if [ "$NO_C2ST" = "1" ]; then c2st="--no_c2st"; fi
    $PY ablation_gap.py "${GEOM[@]}" \
        --repr $REPRS --on xy \
        --pool $POOL --n_samples $N_SAMPLES --repeats $REPEATS $c2st \
        --gap_norm $GAP_NORM --plot_repr $GAP_REPR --plot_metric $GAP_METRIC \
        --out_dir "$OUT"
    echo "  look at $OUT/01_timeline.png before spending GPU time on 'train':"
    echo "  if every block sits at the null line there is no x-axis to correlate against."
}

# Word-splitting is deliberate here: SEEDS, SPLITS and the method list are all
# multi-value flags, and $PY may itself be "uv run python". Nothing in this file
# is ever a path with spaces except $OUT, which stays quoted.
train_flags() {
    TRAIN_FLAGS="--methods $1 --train_epochs $EPOCHS --batch_size $BATCH"
    TRAIN_FLAGS="$TRAIN_FLAGS --learning_rate $LR --select_ratio $SELECT_RATIO"
    TRAIN_FLAGS="$TRAIN_FLAGS --seeds $SEEDS --gpu $GPU $MODEL"
    if [ -n "$SPLITS" ]; then TRAIN_FLAGS="$TRAIN_FLAGS --splits $SPLITS"; fi
}

# `--extra` takes two words (METHOD, FLAGS) and the FLAGS half must survive as a
# single argument, so these are built as a real array rather than a string.
extra_flags() {
    EXTRA_FLAGS=()
    if [ -n "$EXTRA_ALL" ];         then EXTRA_FLAGS+=(--extra all "$EXTRA_ALL"); fi
    if [ -n "$EXTRA_BASELINE" ];    then EXTRA_FLAGS+=(--extra baseline "$EXTRA_BASELINE"); fi
    if [ -n "$EXTRA_GREATS" ];      then EXTRA_FLAGS+=(--extra greats "$EXTRA_GREATS"); fi
    if [ -n "$EXTRA_SABA_GREATS" ]; then EXTRA_FLAGS+=(--extra saba_greats "$EXTRA_SABA_GREATS"); fi
    EXTRA_FLAGS+=("")   # keeps "${EXTRA_FLAGS[@]}" non-empty for bash 3.2
    unset 'EXTRA_FLAGS[${#EXTRA_FLAGS[@]}-1]'
}

stage_train() {
    local methods="${*:-$METHODS_DEFAULT}"
    banner "2. train [$methods]"
    train_flags "$methods"; extra_flags
    $PY run_ablation.py "${GEOM[@]}" $TRAIN_FLAGS ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} \
        --out_dir "$OUT"
}

stage_check() {
    banner "2a. self-test"
    $PY run_ablation.py "${GEOM[@]}" --methods $METHODS_DEFAULT --selftest --out_dir "$OUT"
}

stage_dry() {
    local methods="${*:-$METHODS_DEFAULT}"
    banner "2b. dry run"
    train_flags "$methods"; extra_flags
    $PY run_ablation.py "${GEOM[@]}" $TRAIN_FLAGS ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} \
        --out_dir "$OUT" --dry_run
}

stage_plot() {
    banner "3. plot"
    $PY plot_ablation.py --dir "$OUT" \
        --metric $METRIC --summary $SUMMARY \
        --gap_repr $GAP_REPR --gap_metric $GAP_METRIC
}

stage_predict() {
    if [ $# -eq 0 ]; then
        echo "usage: ./ablation.sh predict <method:split[:seed[:epoch]]> ..." >&2
        echo "  e.g. ./ablation.sh predict greats:3 greats:6 baseline:3" >&2
        exit 1
    fi
    banner "4. predict [$*]"
    local uns=""
    if [ -n "$UNSCALE" ]; then uns="--unscale"; fi
    $PY predict_ablation.py --dir "$OUT" --runs "$@" \
        --epoch $PRED_EPOCH --n_windows $PRED_WINDOWS --context $PRED_CONTEXT \
        --gpu $GPU $uns
}

stage_status() {
    banner "status"
    $PY - "$OUT" <<'PYEOF'
import json, os, sys
from collections import Counter
d = sys.argv[1]
g, r = os.path.join(d, 'gap.json'), os.path.join(d, 'results.json')
print(f'  gap.json     : {"present" if os.path.exists(g) else "MISSING - run `gap`"}')
if not os.path.exists(r):
    print('  results.json : MISSING - run `train`')
    raise SystemExit
runs = json.load(open(r))['runs']
c = Counter((x['method'], x['seed']) for x in runs)
n = len(json.load(open(r))['blocks'])
print(f'  results.json : {len(runs)} runs')
for (m, s), k in sorted(c.items()):
    done = sorted(x['split'] for x in runs if x['method'] == m and x['seed'] == s)
    miss = [i for i in range(n) if i not in done]
    print(f'    {m:<12} seed {s}: {k}/{n} splits' + (f'   missing {miss}' if miss else '   complete'))
PYEOF
}

cmd=${1:-}; shift || true
case "$cmd" in
    gap)     stage_gap ;;
    check)   stage_check ;;
    dry)     stage_dry "$@" ;;
    train)   stage_train "$@" ;;
    plot)    stage_plot ;;
    predict) stage_predict "$@" ;;
    status)  stage_status ;;
    all)     stage_gap; stage_check; stage_train; stage_plot ;;
    *)       sed -n '2,30p' "$0"; exit 1 ;;
esac
