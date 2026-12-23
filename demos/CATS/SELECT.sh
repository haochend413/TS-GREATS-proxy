#!/usr/bin/env bash
# Stage runner for the selection-corpus study: one train / one val / one test,
# one arm per selection algorithm, and a record of every window each one kept.
#
# The question: a selector is usually judged by the model it produces. This asks
# what it does to the *data* — gather everything it selected into a corpus and
# measure how far that corpus is from val and from test.
#
# Usage:
#   ./SELECT.sh check               # 1a. verify pool, guide and recorder land right
#   ./SELECT.sh dry                 # 1b. print each method's command line
#   ./SELECT.sh train [METHOD ...]  # 1c. the sweep     (default: baseline greats saga)
#   ./SELECT.sh gap                 # 2.  distances     (no GPU, ~2 min)
#   ./SELECT.sh plot                # 3.  figures + table
#   ./SELECT.sh status              # what is done so far
#   ./SELECT.sh all                 # check -> train -> gap -> plot
#
# Unlike SOURCE.sh the gap stage runs *after* training, because what it measures
# is what training selected. It rebuilds the study from results.json rather than
# from these flags, so the blocks it measures against are by construction the
# blocks that were trained on.
#
# THE STUDY lives in select_study.json — one train, one val, one test:
#
#   {"train": [["ETTh1", "OT", "0:8"]],    <- [dataset, channel, "start:end"],
#    "val":    ["ETTh1", "OT", "8:9"],        a block range, end exclusive
#    "test":   ["ETTh1", "OT", "9:10"]}
#
# Blocks are the N_BLOCKS equal chronological pieces each series is cut into, so
# "9:10" is the last block and "0:8" the first eight. Exactly one training source:
# every method here selects from the same pool, and varying the pool as well is
# what SOURCE.sh is for.
#
# TRAIN / VAL / TEST override the file for a one-off:
#
#   TRAIN=ETTh1:OT:0:8 VAL=ETTh1:OT:8:9 TEST=ETTh1:OT:9:10 ./SELECT.sh all
#
# One method at a time, one GPU each, into the same OUT — results.json merges:
#   GPU=0 ./SELECT.sh train baseline &
#   GPU=1 ./SELECT.sh train greats &
#   GPU=2 ./SELECT.sh train saga &
#   wait; ./SELECT.sh gap; ./SELECT.sh plot
#
# `full` is a fourth arm — train.py with no selection at all. Its corpus is the
# pool itself, so it is the anchor the gap plot already draws; train it only when
# you also want its test loss:
#   ./SELECT.sh train full

# No `set -u`: bash 3.2 (the /bin/bash macOS ships) treats "$@" with zero
# positional arguments as an unbound variable, which every optional-argument
# stage below hits. Defaults are written as ${VAR:-...} instead.
set -eo pipefail
cd "$(dirname "$0")"

# --- the study --------------------------------------------------------------
PY=${PY:-python}
CONFIG=${CONFIG:-}               # JSON study; defaults to select_study.json below
TRAIN=${TRAIN:-}                 # DATASET:CHANNEL[:START:END]; replaces CONFIG's
VAL=${VAL:-}                     # DATASET:CHANNEL:START:END; empty = study file's
TEST=${TEST:-}                   # DATASET:CHANNEL:START:END; empty = study file's
DATA_PATH=${DATA_PATH:-../local_data}

if [ -z "$TRAIN" ] && [ -z "$CONFIG" ]; then CONFIG=select_study.json; fi
if [ -n "$CONFIG" ] && [ ! -f "$CONFIG" ]; then
    echo "CONFIG=$CONFIG not found (cwd $(pwd))" >&2; exit 1
fi

# Resolve val/test here rather than leaving them to each stage, because OUT is
# named after them: a study whose figures land in another target's directory is
# unrecoverable without re-running the sweep. `${PY%% *}` because PY may itself
# be "uv run python" — test the executable, not the whole command line.
STUDY_FILE=${CONFIG:-select_study.json}
if [ -f "$STUDY_FILE" ] && command -v ${PY%% *} >/dev/null 2>&1; then
    eval "$($PY - "$STUDY_FILE" "$VAL" "$TEST" <<'PYEOF'
import json, sys
cfg = json.load(open(sys.argv[1]))
def spec(v):
    if isinstance(v, dict):
        return f"{v['data']}:{v['channel']}:{v.get('blocks', v.get('split', ''))}"
    if isinstance(v, (list, tuple)):
        return ':'.join(str(x) for x in v)
    return str(v or '')
for i, key in enumerate(('val', 'test')):
    got = sys.argv[2 + i] or spec(cfg.get(key))
    if got:
        print(f'{key.upper()}={got}')
PYEOF
    2>/dev/null)"
fi
if [ -z "$VAL" ] || [ -z "$TEST" ]; then
    echo "VAL and TEST are required as DATASET:CHANNEL:START:END — set them here," \
         "or give \"val\"/\"test\" keys in $STUDY_FILE" >&2
    exit 1
fi

# --- geometry ---------------------------------------------------------------
SEQ_LEN=${SEQ_LEN:-96}
LABEL_LEN=${LABEL_LEN:-48}
PRED_LEN=${PRED_LEN:-96}
N_BLOCKS=${N_BLOCKS:-10}
BUDGET=${BUDGET:-max}            # one source, so `max` = the whole pool
BUDGET_MODE=${BUDGET_MODE:-even}
BUDGET_SEED=${BUDGET_SEED:-0}
OVERLAP=${OVERLAP:-truncate}     # never train on the val or test block
SCALE=${SCALE:-self}
CONTEXT=${CONTEXT:-}

# --- training ---------------------------------------------------------------
EPOCHS=${EPOCHS:-15}
BATCH=${BATCH:-32}
LR=${LR:-1e-4}
SELECT_RATIO=${SELECT_RATIO:-0.5}
RECORD_CAP=${RECORD_CAP:-4000}   # windows kept per epoch (reservoir-sampled)
SEEDS=${SEEDS:-0}
GPU=${GPU:-0}
MODEL=${MODEL:-}                 # flags applied to every arm, e.g. "--d_model 128"
EXTRA_ALL=${EXTRA_ALL:-}
EXTRA_BASELINE=${EXTRA_BASELINE:-}
EXTRA_GREATS=${EXTRA_GREATS:-}
EXTRA_SAGA=${EXTRA_SAGA:-}

# --- gap measurement --------------------------------------------------------
REPRS=${REPRS:-"revin"}
POOL=${POOL:-2000}
N_SAMPLES=${N_SAMPLES:-500}
REPEATS=${REPEATS:-8}
NO_C2ST=${NO_C2ST:-1}

# --- reading the results ----------------------------------------------------
GAP_REPR=${GAP_REPR:-revin}
GAP_METRIC=${GAP_METRIC:-mmd2}
METRIC=${METRIC:-mse}
CORPUS_REPR=${CORPUS_REPR:-raw}
CORPUS_EPOCH=${CORPUS_EPOCH:-last}
N_WINDOWS=${N_WINDOWS:-120}

if [ -z "$OUT" ] && command -v ${PY%% *} >/dev/null 2>&1; then
    OUT=./ablation/$($PY - "$VAL" "$TEST" <<'PYEOF' 2>/dev/null
import re, sys
def tag(spec):
    p = spec.split(':')
    rng = ':'.join(p[2:]) or 'all'
    a, _, b = rng.partition(':')
    lab = f'P{a}' if not b else (f'P{a}' if b and a and int(b) - int(a) == 1
                                 else f'P{a or 0}-P{int(b) - 1}' if b else f'P{a}+')
    return p[0], p[1], lab
vd, vc, vl = tag(sys.argv[1]); td, tc, tl = tag(sys.argv[2])
name = (f'{td}_ch{tc}_val{vl}_test{tl}' if (vd, vc) == (td, tc)
        else f'{td}_ch{tc}_{tl}_val_{vd}_ch{vc}_{vl}')
print('sel_' + re.sub(r'[^A-Za-z0-9._-]+', '-', name).strip('-'))
PYEOF
)
fi
OUT=${OUT:-./ablation/sel_study}
METHODS_DEFAULT="baseline greats saga"

# Word-splitting is deliberate: TRAIN and SEEDS are multi-value flags and $PY may
# itself be "uv run python". Nothing here is a path with spaces except $OUT and
# $CONFIG, which stay quoted.
STUDY=(--val "$VAL" --test "$TEST" --dataset_path $DATA_PATH
       --seq_len $SEQ_LEN --label_len $LABEL_LEN --pred_len $PRED_LEN
       --n_blocks $N_BLOCKS --budget $BUDGET --budget_mode $BUDGET_MODE
       --budget_seed $BUDGET_SEED --overlap $OVERLAP --scale $SCALE)
if [ -n "$TRAIN" ];   then STUDY+=(--train $TRAIN); fi
if [ -n "$CONFIG" ];  then STUDY+=(--train_config "$CONFIG"); fi
if [ -n "$CONTEXT" ]; then STUDY+=(--context); fi

banner() {
    printf '\n\033[1m== %s ==\033[0m  %s\n' "$1" "$OUT"
    printf '   val %s   test %s   study %s\n' "$VAL" "$TEST" "${CONFIG:-command line}"
}

train_flags() {
    TRAIN_FLAGS="--methods $1 --train_epochs $EPOCHS --batch_size $BATCH"
    TRAIN_FLAGS="$TRAIN_FLAGS --learning_rate $LR --select_ratio $SELECT_RATIO"
    TRAIN_FLAGS="$TRAIN_FLAGS --record_cap $RECORD_CAP --seeds $SEEDS --gpu $GPU $MODEL"
}

# `--extra` takes two words (METHOD, FLAGS) and the FLAGS half must survive as a
# single argument, so these are built as a real array rather than a string.
extra_flags() {
    EXTRA_FLAGS=()
    if [ -n "$EXTRA_ALL" ];      then EXTRA_FLAGS+=(--extra all "$EXTRA_ALL"); fi
    if [ -n "$EXTRA_BASELINE" ]; then EXTRA_FLAGS+=(--extra baseline "$EXTRA_BASELINE"); fi
    if [ -n "$EXTRA_GREATS" ];   then EXTRA_FLAGS+=(--extra greats "$EXTRA_GREATS"); fi
    if [ -n "$EXTRA_SAGA" ];     then EXTRA_FLAGS+=(--extra saga "$EXTRA_SAGA"); fi
    EXTRA_FLAGS+=("")   # keeps "${EXTRA_FLAGS[@]}" non-empty for bash 3.2
    unset 'EXTRA_FLAGS[${#EXTRA_FLAGS[@]}-1]'
}

stage_check() {
    local methods="${*:-$METHODS_DEFAULT}"
    banner "1a. self-test [$methods]"
    $PY run_select.py "${STUDY[@]}" --methods $methods --batch_size $BATCH \
        --selftest --out_dir "$OUT"
}

stage_dry() {
    local methods="${*:-$METHODS_DEFAULT}"
    banner "1b. dry run"
    train_flags "$methods"; extra_flags
    $PY run_select.py "${STUDY[@]}" $TRAIN_FLAGS ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} \
        --out_dir "$OUT" --dry_run
}

stage_train() {
    local methods="${*:-$METHODS_DEFAULT}"
    banner "1c. train [$methods]"
    train_flags "$methods"; extra_flags
    $PY run_select.py "${STUDY[@]}" $TRAIN_FLAGS ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} \
        --out_dir "$OUT"
}

stage_gap() {
    banner "2. gap"
    local c2st=""
    if [ "$NO_C2ST" = "1" ]; then c2st="--no_c2st"; fi
    $PY select_gap.py --dir "$OUT" --dataset_path $DATA_PATH \
        --repr $REPRS --on xy \
        --pool $POOL --n_samples $N_SAMPLES --repeats $REPEATS $c2st
}

stage_plot() {
    banner "3. plot"
    $PY plot_select.py --dir "$OUT" --dataset_path $DATA_PATH \
        --gap_repr $GAP_REPR --gap_metric $GAP_METRIC --metric $METRIC \
        --corpus_repr $CORPUS_REPR --corpus_epoch $CORPUS_EPOCH \
        --n_windows $N_WINDOWS
}

stage_status() {
    banner "status"
    $PY - "$OUT" <<'PYEOF'
import json, os, sys
d = sys.argv[1]
r, g = os.path.join(d, 'results.json'), os.path.join(d, 'select_gap.json')
if not os.path.exists(r):
    print('  results.json    : MISSING - run `train`')
    raise SystemExit
res = json.load(open(r))
print(f'  target          : test {res["test"]["data"]}:{res["test"]["column"]} '
      f'{res["test"]["label"]}   val {res["val"]["data"]}:{res["val"]["column"]} '
      f'{res["val"]["label"]}')
print(f'  pool            : {res["arm"]}  {res["budget"]:,} windows')
print(f'  results.json    : {len(res["runs"])} runs')
for x in sorted(res['runs'], key=lambda x: (x['method'], x['seed'])):
    s = x['selection']
    n = sum(s['selected_per_epoch'].values())
    ok = os.path.exists(os.path.join(d, x['corpus']))
    print(f'    {x["method"]:<12} seed {x["seed"]}: {len(s["epochs_seen"])} epochs, '
          f'{n:,} windows selected, corpus '
          f'{"present" if ok else "MISSING"}   test '
          f'{x["summary"].get("selected_test_mse", float("nan")):.5f}')
print(f'  select_gap.json : {"present" if os.path.exists(g) else "MISSING - run `gap`"}')
PYEOF
}

cmd=${1:-}; shift || true
case "$cmd" in
    check)   stage_check "$@" ;;
    dry)     stage_dry "$@" ;;
    train)   stage_train "$@" ;;
    gap)     stage_gap ;;
    plot)    stage_plot ;;
    status)  stage_status ;;
    all)     stage_check; stage_train; stage_gap; stage_plot ;;
    *)       sed -n '2,46p' "$0"; exit 1 ;;
esac
