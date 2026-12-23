#!/usr/bin/env bash
# Stage runner for the training-source ablation: one fixed test block, a set of
# training corpora x a set of validation blocks, one run per pair.
#
# The geometry flags have to agree across all three stages or plot_source.py
# refuses to plot, so they live here once and every stage reads them from the
# same place. Override any of them from the environment:
#
#   TEST=electricity:5:9:10 EPOCHS=20 ./SOURCE.sh gap
#
# Usage:
#   ./SOURCE.sh gap                 # 1. distances + source plots  (no GPU, ~2 min)
#   ./SOURCE.sh subset              # 1b. oracle subset per source (no GPU)
#   ./SOURCE.sh subset_val          # 1c. subset per (source, val) (no GPU)
#   ./SOURCE.sh track [METHOD ...]  # subset + subset_val + recorded train + plot
#   ./SOURCE.sh check               # 2a. verify each source's data reaches each method
#   ./SOURCE.sh dry                 # 2b. print each run's command line, train nothing
#   ./SOURCE.sh train [METHOD ...]  # 2c. the sweep       (default: baseline)
#   ./SOURCE.sh plot                # 3. figures + table, incl. the lift figures
#   ./SOURCE.sh lift                # 4. the lift figures alone (same as plot's)
#   ./SOURCE.sh fit                 # 5. fit lift = f(gaps) and cross-validate it
#   ./SOURCE.sh status              # what is done so far
#   ./SOURCE.sh all [METHOD ...]    # gap -> subset -> check -> train -> plot -> ...
#
# `subset` answers "how close to test could this corpus get if you kept only the
# best SELECT_RATIO of it?" — a greedy MMD^2 minimisation over the same windows
# the sweep trains on, sampled without replacement. It is the oracle the guided
# arms are chasing: they pick against a val block and never see test, this picks
# with full sight of test. If the oracle cannot close a corpus's gap, no guided
# method trained on it will either — so it is worth running before the GPU time.
#
# SCORE_ONLY=1 trains nothing: it re-scores the checkpoints already on disk and
# rebuilds results.json from them. For when the models are there but the results
# file is gone, stale, or predates a val you have since added:
#
#   CONFIG=grid_study.json SCORE_ONLY=1 ./SOURCE.sh train baseline greats
#
# A cell with no checkpoint is skipped and keeps whatever row it already has, so
# this never destroys what it cannot rebuild.
#
# Methods: baseline (random half) | greats | saga | saba_greats | full (no
# selection) | mmd_opt (the `subset` stage's oracle pool, no further
# downsampling). The guided three read the run's val block; the other three do
# not. mmd_opt requires `./SOURCE.sh subset` to have run into the same OUT:
#
#   CONFIG=grid_study.json ./SOURCE.sh subset
#   CONFIG=grid_study.json GPU=0 ./SOURCE.sh train baseline mmd_opt
#
# baseline vs mmd_opt is the comparison that stage exists for: both push the
# same number of windows through the optimiser each epoch — baseline the full
# pool with a random half of every batch, mmd_opt the pre-chosen half whole — so
# they differ only in *which* windows, which is the experiment.
#
# THE STUDY lives in study.json:
#
#   {"val":   ["ETTh1", "OT", "8:9"],     <- [dataset, channel, "start:end"],
#    "test":  ["ETTh1", "OT", "9:10"],        a block range, end exclusive
#    "train": [["ETTh1","OT","0:8"], ["ETTh2",3], ["electricity",5], ...]}
#
# One selector shape for all three. Blocks are the n_blocks equal chronological
# pieces each series is cut into (N_BLOCKS, 10 by default), so "9:10" is the last
# block and "0:8" the first eight. On a training source the range is optional and
# defaults to the whole series.
#
# `train` and `val` are both SETS, and the sweep is their cross product: one
# training run per (source, val), each early-stopped on its own val block and
# reported on the one test block. `val` takes a list, or a {name: selector}
# object when the auto-generated names are not the ones you want:
#
#   {"val": [["ETTh1","OT","7:8"], ["ETTh1","OT","8:9"]], ...}
#   {"val": {"early": ["ETTh1","OT","0:1"], "late": ["ETTh1","OT","8:9"]}, ...}
#
# Edit the file and run; nothing else needs changing:
#
#   ./SOURCE.sh all                       # runs study.json as it stands
#   CONFIG=other_study.json ./SOURCE.sh all
#
# TRAIN / VAL / TEST override the file, for a one-off without editing it. TRAIN
# given alone replaces the file's source set (the val/test pair still comes from
# the file); given with CONFIG it appends to the set. VAL takes a list too:
#
#   TRAIN="electricity:5 traffic:0 ETTh2:3:0:5" ./SOURCE.sh all
#   VAL=ETTh1:OT:7:8 TEST=ETTh1:OT:8:10 ./SOURCE.sh all
#   CONFIG=study.json TRAIN=weather:5 ./SOURCE.sh dry
#
# The two studies this is for. One corpus, every block of the target as a
# candidate validation set — "which val should be picking my epochs?":
#
#   TRAIN=ETTh2:OT TEST=ETTh1:OT:9:10 \
#     VAL="ETTh1:OT:0 ETTh1:OT:1 ETTh1:OT:2 ETTh1:OT:3 ETTh1:OT:4 ETTh1:OT:5 \
#          ETTh1:OT:6 ETTh1:OT:7 ETTh1:OT:8" ./SOURCE.sh all
#
# ...and many corpora against one val — "which corpus transfers best?", which is
# study.json as it ships. Both are the same sweep; only the shape differs.
#
# The val axis costs a model per val only for the arms that read a val block
# while training. baseline and full are train.py, which does not — it never
# builds a val loader and never early-stops — so VAL_MODE=auto (the default)
# trains them once per source and lets every val score those checkpoints, and
# retrains only greats / saga / saba_greats per val. VAL_MODE=retrain forces the
# old behaviour, which on baseline buys N identical models.
#
# One method at a time, one GPU each, into the same OUT — results.json merges:
#   GPU=0 ./SOURCE.sh train baseline &
#   GPU=1 ./SOURCE.sh train greats &
#
# One source at a time works the same way (name it as dataset:channel):
#   ARMS="traffic:0" GPU=2 ./SOURCE.sh train baseline greats
#
# ...and so does one val at a time, by name (`status` lists them):
#   VALS="ETTh1:OT:8:9" GPU=3 ./SOURCE.sh train baseline

# No `set -u`: bash 3.2 (the /bin/bash macOS ships) treats "$@" with zero
# positional arguments as an unbound variable, which every optional-argument
# stage below hits. Defaults are written as ${VAR:-...} instead.
set -eo pipefail
cd "$(dirname "$0")"

# --- the study --------------------------------------------------------------
PY=${PY:-python}
CONFIG=${CONFIG:-}               # JSON study; defaults to study.json below
TRAIN=${TRAIN:-}                 # sources on one line; replaces CONFIG unless both set
VAL=${VAL:-}                     # one or more DATASET:CHANNEL:START:END; empty = file's
TEST=${TEST:-}                   # DATASET:CHANNEL:START:END; empty = study file's
ARMS=${ARMS:-}                   # subset of sources to train; empty = all
VALS=${VALS:-}                   # subset of vals to train, by name; empty = all
DATA_PATH=${DATA_PATH:-../local_data}

# The study file is the default input, and TRAIN alone is the escape hatch from
# it — so `TRAIN=...` on its own means "just these sources", not "study.json plus
# these", while naming both composes them.
if [ -z "$TRAIN" ] && [ -z "$CONFIG" ]; then CONFIG=study.json; fi
if [ -n "$CONFIG" ] && [ ! -f "$CONFIG" ]; then
    echo "CONFIG=$CONFIG not found (cwd $(pwd))" >&2; exit 1
fi

STUDY_FILE=${CONFIG:-study.json}

# --- geometry (must be identical for gap / train / plot) --------------------
SEQ_LEN=${SEQ_LEN:-96}
LABEL_LEN=${LABEL_LEN:-48}
PRED_LEN=${PRED_LEN:-96}
N_BLOCKS=${N_BLOCKS:-10}         # equal blocks per series; a SPLIT indexes these
BUDGET=${BUDGET:-min}            # windows per source: min | max | N
BUDGET_MODE=${BUDGET_MODE:-even}
BUDGET_SEED=${BUDGET_SEED:-0}
OVERLAP=${OVERLAP:-truncate}     # val/test-dataset sources: truncate | allow | error
SCALE=${SCALE:-self}
CONTEXT=${CONTEXT:-}             # set to 1 for dataset.py's reach-back convention

# --- training ---------------------------------------------------------------
EPOCHS=${EPOCHS:-15}
BATCH=${BATCH:-32}
LR=${LR:-1e-4}
SELECT_RATIO=${SELECT_RATIO:-0.5}
SEEDS=${SEEDS:-0}                # e.g. SEEDS="0 1 2"
RECORD=${RECORD:-}               # 1 = record what each run selected, for 10_selection_moves.png
RECORD_IDS=${RECORD_IDS:-}       # 1 = also dump the resolved pool positions per epoch
VAL_MODE=${VAL_MODE:-auto}       # auto (per method) | retrain (a model per val) | score
SCORE_ONLY=${SCORE_ONLY:-}       # 1 = train nothing; re-score existing checkpoints
GUIDE_VAL=${GUIDE_VAL:-}         # which val trains the model under VAL_MODE=score
GPU=${GPU:-0}
MODEL=${MODEL:-}                 # flags applied to every arm, e.g. "--d_model 128"
# Per-method passthrough. The methods do not share a flag vocabulary, so a
# --fisher_* flag handed to the baseline is a parse error — hence one per method.
EXTRA_ALL=${EXTRA_ALL:-}
EXTRA_BASELINE=${EXTRA_BASELINE:-}
EXTRA_GREATS=${EXTRA_GREATS:-}
EXTRA_SAGA=${EXTRA_SAGA:-}
EXTRA_SABA_GREATS=${EXTRA_SABA_GREATS:-}
EXTRA_FULL=${EXTRA_FULL:-}
EXTRA_MMD_OPT=${EXTRA_MMD_OPT:-}
EXTRA_MMD_OPT_VAL=${EXTRA_MMD_OPT_VAL:-}

# --- gap measurement --------------------------------------------------------
REPRS=${REPRS:-"revin"}          # add "raw stats" back for the level-drift contrast
POOL=${POOL:-2000}
N_SAMPLES=${N_SAMPLES:-500}
REPEATS=${REPEATS:-8}
NO_C2ST=${NO_C2ST:-1}            # the classifier test is the slow one; 0 to include
GAP_NORM=${GAP_NORM:-null}       # 02_gap.png x-scaling: null (÷ val→test) | none
SUBSET_LOG=${SUBSET_LOG:-0}      # `subset`: print the objective every N picks

# --- reading the results ----------------------------------------------------
GAP_REPR=${GAP_REPR:-revin}
GAP_METRIC=${GAP_METRIC:-mmd2}
METRIC=${METRIC:-mse}
SUMMARY=${SUMMARY:-selected}

# Resolve the study here rather than leaving it to each stage, because OUT is
# named after the target and a study whose figures land in another target's
# directory is unrecoverable without re-running the sweep. `source_data` is asked
# for the name rather than the shell assembling it, so the directory and the
# figures can never disagree about which target they describe.
#
# The study file is read even when TRAIN has replaced it as the source of arms:
# TRAIN is an escape hatch for *which sources to train on*, not a statement about
# the target, so `TRAIN=traffic:0 ./SOURCE.sh dry` still aims at study.json's
# val/test. VAL/TEST override either way.
# The target is resolved to explicit --val/--test flags, so every stage is handed
# the same one whatever the file says, and so `TRAIN=traffic:0 ./SOURCE.sh dry`
# still aims at the study file's target even though TRAIN has replaced its arms.
RESOLVED=$(CFG="$CONFIG" SF="$STUDY_FILE" VL="$VAL" TST="$TEST" NB="$N_BLOCKS" \
           $PY - <<'PYEOF'
import json, os, shlex, sys
sys.path.insert(0, os.getcwd())
from source_data import parse_vals, parse_sel, sel_name, target_slug, \
    span_label, resolve_span

nb = int(os.environ['NB'])
# Only the target is read here — arms are the stages' business. The file is
# consulted for it even when CONFIG is unset and TRAIN alone supplied the arms.
src = os.environ.get('CFG') or os.environ.get('SF')
cfg = json.load(open(src)) if src and os.path.exists(src) else {}

vl, tst = os.environ.get('VL'), os.environ.get('TST')
if not vl and 'val' not in cfg:
    raise SystemExit(f'no val: set VAL, or give a "val" key in {src}')
if not tst and 'test' not in cfg:
    raise SystemExit(f'no test: set TEST, or give a "test" key in {src}')
vals = parse_vals(vl.split() if vl else cfg['val'], 'val')
test = parse_sel(tst if tst else cfg['test'], 'test')


def show(sel):
    return f'{sel.data}:{sel.channel} {span_label(*resolve_span(sel, nb))}'


# Emitted as NAME=SELECTOR (or bare, when the name is just the selector), space
# separated. Val names are guaranteed free of whitespace, so plain word
# splitting on the shell side is safe.
specs = ' '.join(sel_name(v) if k == sel_name(v) else f'{k}={sel_name(v)}'
                 for k, v in vals.items())
desc = (show(next(iter(vals.values()))) if len(vals) == 1
        else f'{len(vals)} vals [' + ', '.join(show(v) for v in vals.values()) + ']')
print('VAL=' + shlex.quote(specs))
print('TEST=' + shlex.quote(sel_name(test)))
print('OUT_DEFAULT=' + shlex.quote('./ablation/' + target_slug(vals, test, nb)))
print('VAL_DESC=' + shlex.quote(desc))
print('TEST_DESC=' + shlex.quote(show(test)))
print('N_VALS=%d' % len(vals))
PYEOF
) || { echo "could not resolve the study (see above)" >&2; exit 1; }
eval "$RESOLVED"

OUT=${OUT:-$OUT_DEFAULT}
METHODS_DEFAULT="baseline"

# Word-splitting is deliberate: TRAIN, ARMS and SEEDS are all multi-value flags
# and $PY may itself be "uv run python". Nothing here is a path with spaces
# except $OUT and $CONFIG, which stay quoted.
STUDY=(--dataset_path $DATA_PATH
       --seq_len $SEQ_LEN --label_len $LABEL_LEN --pred_len $PRED_LEN
       --n_blocks $N_BLOCKS --budget $BUDGET --budget_mode $BUDGET_MODE
       --budget_seed $BUDGET_SEED --overlap $OVERLAP --scale $SCALE)
STUDY+=(--val $VAL --test "$TEST")
if [ -n "$TRAIN" ];   then STUDY+=(--train $TRAIN); fi
if [ -n "$CONFIG" ];  then STUDY+=(--train_config "$CONFIG"); fi
if [ -n "$CONTEXT" ]; then STUDY+=(--context); fi

banner() {
    printf '\n\033[1m== %s ==\033[0m  %s\n' "$1" "$OUT"
    printf '   val %s   test %s   sources from %s\n' "$VAL_DESC" "$TEST_DESC" \
        "${CONFIG:-command line}${CONFIG:+${TRAIN:+ + command line}}"
}

stage_gap() {
    banner "1. gap"
    local c2st=""
    if [ "$NO_C2ST" = "1" ]; then c2st="--no_c2st"; fi
    $PY source_gap.py "${STUDY[@]}" \
        --repr $REPRS --on xy \
        --pool $POOL --n_samples $N_SAMPLES --repeats $REPEATS $c2st \
        --gap_norm $GAP_NORM --out_dir "$OUT"
    echo "  look at $OUT/02_gap.png before spending GPU time on 'train':"
    echo "  if every source sits on the val->test null line there is no x-axis to correlate against."
}

train_flags() {
    TRAIN_FLAGS="--methods $1 --train_epochs $EPOCHS --batch_size $BATCH"
    TRAIN_FLAGS="$TRAIN_FLAGS --learning_rate $LR --select_ratio $SELECT_RATIO"
    TRAIN_FLAGS="$TRAIN_FLAGS --seeds $SEEDS --gpu $GPU --val_mode $VAL_MODE $MODEL"
    if [ -n "$SCORE_ONLY" ]; then TRAIN_FLAGS="$TRAIN_FLAGS --score_only"; fi
    if [ -n "$RECORD" ];    then TRAIN_FLAGS="$TRAIN_FLAGS --record_selection"; fi
    if [ -n "$RECORD_IDS" ]; then TRAIN_FLAGS="$TRAIN_FLAGS --record_ids"; fi
    if [ -n "$ARMS" ];      then TRAIN_FLAGS="$TRAIN_FLAGS --arms $ARMS"; fi
    if [ -n "$VALS" ];      then TRAIN_FLAGS="$TRAIN_FLAGS --vals $VALS"; fi
    if [ -n "$GUIDE_VAL" ]; then TRAIN_FLAGS="$TRAIN_FLAGS --guide_val $GUIDE_VAL"; fi
}

# `--extra` takes two words (METHOD, FLAGS) and the FLAGS half must survive as a
# single argument, so these are built as a real array rather than a string.
extra_flags() {
    EXTRA_FLAGS=()
    if [ -n "$EXTRA_ALL" ];         then EXTRA_FLAGS+=(--extra all "$EXTRA_ALL"); fi
    if [ -n "$EXTRA_BASELINE" ];    then EXTRA_FLAGS+=(--extra baseline "$EXTRA_BASELINE"); fi
    if [ -n "$EXTRA_GREATS" ];      then EXTRA_FLAGS+=(--extra greats "$EXTRA_GREATS"); fi
    if [ -n "$EXTRA_SAGA" ];        then EXTRA_FLAGS+=(--extra saga "$EXTRA_SAGA"); fi
    if [ -n "$EXTRA_SABA_GREATS" ]; then EXTRA_FLAGS+=(--extra saba_greats "$EXTRA_SABA_GREATS"); fi
    if [ -n "$EXTRA_FULL" ];        then EXTRA_FLAGS+=(--extra full "$EXTRA_FULL"); fi
    if [ -n "$EXTRA_MMD_OPT" ];     then EXTRA_FLAGS+=(--extra mmd_opt "$EXTRA_MMD_OPT"); fi
    if [ -n "$EXTRA_MMD_OPT_VAL" ]; then EXTRA_FLAGS+=(--extra mmd_opt_val "$EXTRA_MMD_OPT_VAL"); fi
    EXTRA_FLAGS+=("")   # keeps "${EXTRA_FLAGS[@]}" non-empty for bash 3.2
    unset 'EXTRA_FLAGS[${#EXTRA_FLAGS[@]}-1]'
}

stage_train() {
    local methods="${*:-$METHODS_DEFAULT}"
    banner "2. train [$methods]"
    train_flags "$methods"; extra_flags
    $PY run_source.py "${STUDY[@]}" $TRAIN_FLAGS ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} \
        --out_dir "$OUT"
}

# The oracle-subset stage. Reads gap.json for the kernel bandwidth when it is
# there, so 02c and 02_gap.png share a scale; runs standalone if it is not.
stage_subset() {
    banner "1b. subset"
    $PY source_subset.py "${STUDY[@]}" \
        --repr $GAP_REPR --on xy --select_ratio $SELECT_RATIO \
        --pool $POOL --n_samples $N_SAMPLES --repeats $REPEATS \
        --log_every $SUBSET_LOG --out_dir "$OUT"
}

# The reachable twin of `subset`: one subset per (source, val), chosen against
# the val block instead of test. A real selector never sees test, so this is the
# version whose result transfers; `subset` is the ceiling it is read against.
stage_subset_val() {
    banner "1c. subset_val"
    $PY source_subset.py "${STUDY[@]}" --against val \
        --repr $GAP_REPR --on xy --select_ratio $SELECT_RATIO \
        --pool $POOL --n_samples $N_SAMPLES --repeats $REPEATS \
        --log_every $SUBSET_LOG --out_dir "$OUT"
}

# Does gradient-based selection actually shrink the distribution gap?
#
# The whole hypothesis behind the offline stages is that MMD-matched selection
# is a usable stand-in for gradient-based selection. This runs the experiment
# that tests it end to end: measure the two offline optima, train the selectors
# with their choices recorded, then read back, per epoch, how far the corpus
# they actually trained on sits from val and from test — and how much of each
# offline optimum they reproduced. RECORD=1 is forced because without it there
# is nothing to read back.
stage_track() {
    local methods="${*:-greats}"
    stage_subset
    stage_subset_val
    RECORD=1 stage_train $methods
    stage_plot
}

stage_check() {
    local methods="${*:-$METHODS_DEFAULT}"
    banner "2a. self-test [$methods]"
    $PY run_source.py "${STUDY[@]}" --methods $methods --selftest --out_dir "$OUT"
}

stage_dry() {
    local methods="${*:-$METHODS_DEFAULT}"
    banner "2b. dry run"
    train_flags "$methods"; extra_flags
    $PY run_source.py "${STUDY[@]}" $TRAIN_FLAGS ${EXTRA_FLAGS[@]+"${EXTRA_FLAGS[@]}"} \
        --out_dir "$OUT" --dry_run
}

stage_plot() {
    banner "3. plot"
    $PY plot_source.py --dir "$OUT" \
        --metric $METRIC --summary $SUMMARY \
        --gap_repr $GAP_REPR --gap_metric $GAP_METRIC
    # The lift figures (08, 09, 13 — guided minus baseline against the
    # distances) are what `plot` is usually wanted for, so they are produced
    # here as well as by the `lift` stage. They need a baseline *and* a guided
    # arm in $OUT; a study that has only one of the two has no lift to draw yet,
    # which is a normal state part-way through a sweep and not a failure of this
    # stage — hence the `||` rather than letting `set -e` kill it.
    $PY plot_lift.py --dir "$OUT" --metric $METRIC --summary $SUMMARY \
        --baseline $BASELINE --gap_repr $GAP_REPR --gap_metric $GAP_METRIC \
        || echo "  (no lift figures yet: $OUT needs both $BASELINE and a guided arm)"
}

# The lift figures need something to measure lift *against*, so BASELINE names
# the arm every other one is divided by: `baseline` (random half) isolates
# selecting well, `full` (no selection) isolates selecting at all.
BASELINE=${BASELINE:-baseline}

stage_lift() {
    banner "4. lift"
    $PY plot_lift.py --dir "$OUT" --metric $METRIC --summary $SUMMARY \
        --baseline $BASELINE --gap_repr $GAP_REPR --gap_metric $GAP_METRIC
}

# RESPONSE picks what the fit models: delta (metric units), ratio (scale-free),
# or logratio (a proportional effect made additive — usually the best behaved
# when the corpora sit at very different loss levels).
RESPONSE=${RESPONSE:-delta}

stage_fit() {
    banner "5. fit"
    $PY fit_lift.py --dir "$OUT" --metric $METRIC --summary $SUMMARY \
        --baseline $BASELINE --response $RESPONSE \
        --gap_repr $GAP_REPR --gap_metric $GAP_METRIC
}

stage_status() {
    banner "status"
    $PY - "$OUT" <<'PYEOF'
import json, os, sys
d = sys.argv[1]
g, r = os.path.join(d, 'gap.json'), os.path.join(d, 'results.json')
print(f'  gap.json     : {"present" if os.path.exists(g) else "MISSING - run `gap`"}')
if not os.path.exists(r):
    print('  results.json : MISSING - run `train`')
    raise SystemExit
res = json.load(open(r))
vals = res.get('vals') or [res['val'].get('name') or 'val']
vinfo = res.get('val_info') or {vals[0]: res['val']}
print(f'  target       : test {res["test"]["data"]}:{res["test"]["column"]} '
      f'{res["test"]["label"]}')
for v in vals:
    i = vinfo.get(v, {})
    print(f'    val {v:<24} {i.get("data", "?")}:{i.get("column", "?")} '
          f'{i.get("label", "?")}')
runs, arms = res['runs'], res['arms']
# A cell is (source, val): the sweep is their cross product, so completeness has
# to be counted over both or a half-finished study reads as a finished one.
cells = [(a, v) for a in arms for v in vals]
print(f'  results.json : {len(runs)} runs over {len(arms)} sources x '
      f'{len(vals)} vals, {res["budget"]:,} windows each'
      + (f'   [val_mode {res["val_mode_by_method"]}]'
         if res.get('val_mode_by_method') else
         (f'   [val_mode {res["config"]["val_mode"]}]'
          if res.get('config', {}).get('val_mode') else '')))
seeds = sorted({x['seed'] for x in runs})
for m in sorted({x['method'] for x in runs}):
    for s in seeds:
        done = {(x['arm'], x.get('val', vals[0])) for x in runs
                if x['method'] == m and x['seed'] == s}
        miss = [c for c in cells if c not in done]
        print(f'    {m:<12} seed {s}: {len(done)}/{len(cells)} (source, val) cells'
              + (f'   missing {miss[:6]}{"..." if len(miss) > 6 else ""}'
                 if miss else '   complete'))
PYEOF
}

cmd=${1:-}; shift || true
case "$cmd" in
    gap)     stage_gap ;;
    subset)  stage_subset ;;
    subset_val) stage_subset_val ;;
    track)   stage_track "$@" ;;
    check)   stage_check "$@" ;;
    dry)     stage_dry "$@" ;;
    train)   stage_train "$@" ;;
    plot)    stage_plot ;;
    lift)    stage_lift ;;
    fit)     stage_fit ;;
    status)  stage_status ;;
    all)     stage_gap; stage_subset; stage_subset_val; stage_check "$@"; stage_train "$@"; stage_plot
             stage_lift || echo "  (lift needs a baseline plus a guided arm)"
             stage_fit  || echo "  (fit needs a baseline plus a guided arm)" ;;
    *)       sed -n '2,52p' "$0"; exit 1 ;;
esac
