# Is an MMD-minimum subset a good proxy for online GREATS selection?

For one training corpus, one validation block and one test block, this asks
whether the windows you would keep by **minimising MMD² to the target** — offline,
with no model, in a few minutes of numpy — are the windows **online GREATS** keeps
when it scores gradients against that target during training.

If they are, a GPU-hours training run can be replaced by a numpy computation.
This package is the experiment that decides it.

The code was extracted from the scattered `SOURCE` pipeline in
`demos/CATS/` (`source_data.py`, `source_gap.py`, `source_subset.py`,
`run_source.py`, `train_greats.py`, `select_data.py`, `SOURCE.sh`) and
restructured around one fixed training loop with a pluggable selector, so that
two arms differ in the selection rule and in nothing else.

---

## Quick start

```bash
python run.py all --config configs/smoke.json --states init 1  # small wiring check
python run.py all --config configs/cross_domain.json
python run.py status --config configs/cross_domain.json
```

Everything in a config can be overridden without editing it:

```bash
python run.py all --config configs/cross_domain.json \
    --set model.name=dlinear --set training.epochs=5 \
    --set selection.arms='["random","greats","mmd_val"]'
```

---

## The arms

Every arm keeps the same fraction of the corpus. They differ only in *which*
windows, which is the whole experiment.

| arm | when it chooses | what it chooses by | sees |
|---|---|---|---|
| `full` | never | — | — |
| `random` | per batch | nothing — the null selector | — |
| `greats` | per batch | gradient utility against a val guiding batch | val |
| `opus` | per batch | optimizer-weighted gradient utility, sampled with a redundancy discount | val |
| `mmd_batch` | per batch | kernel herding against val | val |
| `mmd_planned` | every batch, decided before training | MMD to the same validation batches `greats` uses | val |
| `mmd_val` | once, offline | MMD²-minimum subset of the corpus vs val | val |
| `wasserstein_val` | once, offline | balanced-target Wasserstein-2 matching | val |
| `wasserstein_batch` | per batch | balanced-target Wasserstein-2 matching | val |
| `mmd_val_no_window_norm` | once, offline | MMD selection without per-window normalization | val |
| `wasserstein_val_no_window_norm` | once, offline | Wasserstein selection without per-window normalization | val |
| `mmd_val_history_norm` | once, offline | MMD with history-only normalization statistics | val |
| `wasserstein_val_history_norm` | once, offline | Wasserstein with history-only normalization statistics | val |

`greats` and `mmd_val` are the two the question is about. `random` is the null;
`full` says what selection costs; and
`mmd_batch` separates *offline vs online* from *distribution vs gradient* — the
two differences between `greats` and `mmd_val` that would otherwise be
confounded.

By default, `greats` keeps the raw gradient-alignment top-k ablation for
backward compatibility. Add `--greats_diversity` (or
`--greats-diversity`) to a `train`, `all`, or `sweep` command to enable the
paper's identity-Hessian greedy correction (`diversity_weight=1.0`). Use a
different `--out_dir` from a raw-GREATS run: the selected windows and trained
models are different experiments.

The default is *first-order* GREATS; the flag gives the second-order rule. The
penalty scales as `lr^2` against `lr` for the scores, so at `lr=1e-4` it can be
too small to change any pick. Check that the selections differ before reading
the pair as an ablation. The penalty uses the current step's learning rate, as
GhostSuite does. Runs made before this used the schedule's maximum, and the
fingerprint cannot tell them apart: do not `--resume` an old diversity run.

### Rerun: second-order GREATS and OPUS

`configs/grid_8x8_greats_opus.json` trains both arms on the paper's 7x7 grid
(the prepared 8x8 data without the PSM clock on either axis; no regeneration
needed), all seven backbones, seed 0, with 100 random warmup steps. It writes to its own
results root. The pilot is a subset of the same experiment, so the full run
reuses it. From the repository root:

```bash
# pilot: 4 cells x 2 models x 2 arms = 16 runs
python mmd_proxy/tools/train_grid.py --config mmd_proxy/configs/grid_8x8_greats_opus.json \
  --models cats dlinear --cells 0 6 21 27 --stages train last_eval --resume

# full grid: 49 cells x 7 models x 2 arms = 686 runs
python mmd_proxy/tools/train_grid.py --config mmd_proxy/configs/grid_8x8_greats_opus.json \
  --stages train last_eval --resume

# against the existing random and first-order GREATS runs
python mmd_proxy/tools/compare_greats_opus.py \
  --old results/grid_8x8_proxy_4536_504_504 \
  --new results/grid_8x8_greats_opus_4536_504_504
```

The comparison uses final-epoch test MSE, so the old root needs `last_eval` too.
If it stops because the prepared-data ID differs, rerun the `random` arm into the
new root (`--arms random`) and add `--reuse-shared-data` to the comparison: it
then prints old and new random MSE, which match only if the data are the same.

## OPUS

`opus` shares `greats`'s guides, warmup and budget, and differs in the rule. It
weights each `nn.Linear` gradient by the Adam step-size factor over
`sqrt(numel)`, then samples windows from a softmax, discounting each remaining
window by its gradient similarity to those already drawn. It needs no config
change, so it can extend an existing results directory:

```bash
python run.py train --config configs/cross_domain.json --arms opus --resume
```

| option (`selection.options.opus`) | default | alternatives |
|---|---|---|
| `method` | `stochastic` | `greedy`, `topk` |
| `temperature` | `0.9` | any positive number |
| `temperature_unit` | `score_std` (per batch) | `absolute` |
| `preconditioner` | `adamw_scalar` | `none` |

`guiding_size`, `start_step`, `pause` and `guide_mode` work as for `greats`; set
them to the same values in both when overriding either. Setting options changes
the experiment fingerprint, so use a new `--out_dir` for an ablation.

This is a port, not the reference implementation: it uses exact inner products
where OPUS uses sketches, omits OPUS's element-wise AdamW diagonal, and measures
temperature in score standard deviations. `selection/opus.py` gives the reasons.

### Borrowed code

`mmdproxy/selection/ghostsuite.py` holds two functions copied verbatim from
[GhostSuite](https://github.com/Jiachen-T-Wang/GhostSuite) (MIT, licence
included in the file), and `opus.py` adapts its layer scaling. GhostSuite itself
is not a dependency. Please cite GREATS (Wang et al., NeurIPS 2024) and
[OPUS](https://github.com/gszfwsb/OPUS) when using these arms.

## Distance selection without window normalization

Use the separate methods `mmd_val_no_window_norm` and
`wasserstein_val_no_window_norm` to select on dataset-standardized windows
without extra per-window normalization. The original `mmd_val` and
`wasserstein_val` continue using the configured representation (`revin` by
default). The new methods force `raw` only within their own selectors, so all
four methods can coexist in the same results folder. There is no global
`--no-window-norm` flag.

For a single experiment, the `train` stage can choose its subsets directly:

```bash
python run.py train --config configs/cross_domain.json \
  --arms mmd_val_no_window_norm wasserstein_val_no_window_norm --resume
```

For the frozen grid, from the repository root:

```bash
python mmd_proxy/tools/train_grid.py \
  --config mmd_proxy/configs/grid_8x8_training.json \
  --methods mmd_val_no_window_norm wasserstein_val_no_window_norm \
  --output results/grid_8x8_proxy_4536_504_504 --stages train --resume
```

These method names also work in config `selection.arms`, `all`, `subset`,
`sweep`, and `run_grid_8x8_proxy.sh --methods ...`. To resume every method at
once, list the existing and new methods together: completed method/seed runs
are skipped. Selecting only the new methods also retains earlier results.
Use the same models, training settings, prepared data, and results root as the
existing experiment. Dataset or optimizer changes still fail fingerprint checks.

Dataset scaling, model normalization, training inputs, and GREATS scoring stay
unchanged. The global `distance.repr` and shared/pinned MMD bandwidth are
preserved; the additional MMD arm changes only its window representation.
Wasserstein does not use a kernel bandwidth. Method-specific options inherit
the base method's options and can be overridden under their own names.

`subsets.json` gains separate entries for the new methods, each recording
`repr=raw`. Their checkpoints use their full method names, and their metrics
are appended to the existing `results.json`. The raw MMD attraction is stored
separately as `attraction_val_no_window_norm.npz`; existing selections and
attraction files are retained. Reports and matrices include the new methods.
Distribution diagnostics continue to use the experiment's configured
representation as a common ruler for all methods; the report records that
representation explicitly.

## History-only normalization methods

`mmd_val_history_norm` and `wasserstein_val_history_norm` normalize each
example's history and future using the historical input's per-channel mean and
population variance (`sqrt(var + 1e-5)`). Future values never determine these
statistics. If `distance.on` is `x` or `y`, normalization still uses the full
history before choosing the requested coordinates.

These are additional selection methods: training inputs, model normalization,
the shared/pinned MMD bandwidth, and the global diagnostic representation stay
unchanged. They inherit options from `mmd_val` / `wasserstein_val`, store their
own subset entries and checkpoints, and can extend existing results with
`--resume`. The MMD attraction cache is `attraction_val_history_norm.npz`.

```bash
python mmd_proxy/tools/train_grid.py \
  --config mmd_proxy/configs/grid_8x8_training.json \
  --models cats dlinear lsinet semixer timexer mlf pdf \
  --methods mmd_val_history_norm wasserstein_val_history_norm \
  --output results/grid_8x8_proxy_4536_504_504 \
  --stages train --resume --reuse-shared-data
```

The command above is run from the repository root. As with the other variants,
distribution diagnostic plots use the experiment's configured representation
as a common comparison; the selector records its own `repr=history` separately.

## The stages

```
run.py gap      →  gap.json       how far the corpus is from validation. Fits a
                                  train+validation-only kernel bandwidth.
run.py subset   →  subsets.json   the validation-directed MMD-minimum subset
run.py train    →  results.json   one model per (arm, seed)   ← the GPU stage
run.py last_eval→  results_last.json  post-hoc final-checkpoint test evaluation
run.py probe    →  probe.json     per-batch agreement of the two scores
run.py report   →  report.json    the verdict + figures/
```

`gap` and `subset` build no model, so they write one level up and are shared by
every backbone run against the same target. `all` runs the five in order.

Two more stages stand outside that order, because they are about the **grid**
rather than one cell:

```
run.py matrix   →  matrix.json    the trained grid panelled both ways round —
                                  one panel per corpus over every val, and one
                                  panel per val over every corpus. Reads the
                                  cells' results.json, trains nothing.
```

## What the report says

The question is asked at four levels, because a proxy can hold at one and fail
at the next:

1. **WINDOWS** — does GREATS keep the windows the MMD subset keeps? Set overlap
   per epoch, against what a random keep of the same size would give.
2. **SCORES** — do the two rules *rank* windows the same way, before either
   keeps anything? Measured within a batch (`probe`) and across the whole corpus
   (from the training record), at several model states, because gradient
   alignment moves as the model trains and distributional closeness does not.
3. **DISTRIBUTION** — does the corpus GREATS actually trained on end up as close
   to the target as the MMD subset is? A selector can disagree window by window
   and still land in the same place.
4. **OUTCOME** — do they produce the same test loss? The level anyone ships, and
   the noisiest.

A reference called `attr_*` appears beside `mmd_*` at levels 1–3: the same
objective with its **repulsion** term removed, i.e. plain top-k by kernel
attraction. GREATS scores each window on its own, with no term depending on what
else was kept, so it is structurally an attraction-style rule. When an arm tracks
`attr_val` but not `mmd_val`, the disagreement is the repulsion term and nothing
else — which is a different finding from "the two methods disagree".

## Grids: `sweep`

One cell answers "is the MMD subset the same choice as GREATS *here*". The claim
worth making is that the relationship holds **across** settings, which needs a
grid. A sweep file adds one section:

```json
"sweep": {
  "train": [["ETTh1", 0, "0:8"], ["electricity", 5, "0:8"], ...],
  "val":   [["weather", 5, "8:9"], ["traffic", 7, "8:9"], ...]
},
"study": {"test": ["ETTh1", 2, "9:10"]}
```

Each cell of the cross product is an ordinary single-triple experiment in its own
directory — same stages, same files. What the sweep adds is the enumeration and
an aggregate that reads the cells against each other:

> across cells, does the gain `mmd_val` delivers track the gain `greats` delivers?

`configs/grid_study.json` is the port of `demos/CATS/grid_study.json`: 10 corpora
× 10 vals = 100 cells, 3 seeds.

```bash
run.py sweep_status --config configs/grid_study.json      # list the cells
run.py sweep --config configs/grid_study.json --stages train --dry_run
```

**Run the cheap half over the whole grid first.** `gap` and `subset` build no
model, so they are not in the GPU budget:

```bash
run.py sweep --config configs/grid_study.json --stages gap subset
```

That writes `results/_sweep/sweep.json` and refreshes the available aggregate
figures without opening the test set. Then spend GPU on selected cells:

```bash
run.py sweep --config configs/grid_study.json --stages train report \
    --cells 31 41 51 --arms random greats mmd_val --greats_diversity
```

Sweep flags: `--stages`, `--cells`, `--trains`, `--vals`, `--max_cells`,
`--dry_run`, `--stop_on_error`, plus the per-cell `--arms` / `--seeds`. A cell
that fails (corpus too short for the geometry, all blocks held out by the overlap
rule) is recorded and the grid carries on.

### Live status, logs, and plots

Every non-dry sweep automatically maintains three kinds of live artifact under
the results root:

```
results/_sweep/status.json      atomic machine-readable progress
results/_sweep/run.log          append-only stdout/stderr log
results/_sweep/sweep.json       aggregate over every completed cell on disk
results/_sweep/figures/*.png    refreshed aggregate figures
```

`status.json` updates at stage boundaries, after every training epoch, and after
every `(arm, seed)` run. Epoch updates contain training and validation metrics
only; the holdout first appears after validation has selected the checkpoint.
Aggregate JSON and figures refresh after every completed cell by default. Use
`--plot_every 10` for a large grid, or `--plot_every 0` to disable intermediate
plotting while retaining status and logs.

Monitor a run from another terminal:

```bash
python run.py sweep_status --config configs/grid_study.json
tail -f results/_sweep/run.log
```

All JSON writes use atomic replacement, so a dashboard or monitoring script can
read them safely while training is still running.

## The grid itself: `matrix`

`sweep.json` reduces a grid to correlations and `sweep_proxy.png` to one
scatter, which throws away the thing a grid is for — the shape of each row and
each column. A corpus that only helps against certain val blocks, or a val block
that ruins every corpus, is invisible in both.

`matrix` draws the grid from saved `results.json` files. It trains nothing.
Proxy comparisons order training and validation sources independently by
increasing distance to the fixed test: MMD² for MMD graphs, Wasserstein W₂ for
Wasserstein graphs. Both panel order and categorical x-axis order follow these
rankings in raw-loss, delta, and per-source correlation figures. Losses, paired
seed differences, and correlations retain their original values.

The distances use all configured used windows and the same representation,
kernel, and exact distance definitions as `tools/plot_grid_data.py`. Frozen-data
distances are cached for reuse across models and recorded with the axis order
in each matrix JSON. `--sort-by config` restores config order; `--sort-by mmd`
or `--sort-by wasserstein` explicitly chooses one distance. The default `auto`
uses `--delta_arms` when supplied, otherwise the proxy arms being plotted.
When both proxies are included, it writes separate versions under
`_sweep/comparisons/{mmd_val,wasserstein_val}/<model>/`, each containing its own
`figures/` directory and matrix JSON. A single-proxy command keeps the usual
`_sweep/figures/` destination.

```bash
python run.py matrix --config configs/grid_study.json     # seconds, no GPU
```

For the frozen 8×8 experiment, from the repository root:

```bash
python mmd_proxy/run.py matrix \
  --config mmd_proxy/configs/grid_8x8_training.json \
  --set model.name=dlinear --seeds 0 \
  --arms random greats mmd_val wasserstein_val
```

Repeat with `--set model.name=cats` for CATS. The first call computes source
distances; subsequent calls reuse the frozen-data distance cache.

Matrix generation also writes two per-case scatter figures:

- `matrix_spearman_by_train__<tag>.png`: one panel per fixed training source,
  comparing GREATS and proxy deltas across all available validation sources.
- `matrix_spearman_by_val__<tag>.png`: one panel per fixed validation source,
  comparing those deltas across all available training sources.

The statistic is Spearman between `(greats − random)` and `(proxy − random)`
test losses, matching the overall agreement calculation. Baseline differences
are paired by seed and then averaged within each cell. Each panel reports rho,
p-value, and the number of paired finite cells; fewer than four paired cells
or constant gains produce an explicit undefined result. In a complete 8×8 grid,
each per-case correlation uses eight cells. Point positions show gains, while
the panels follow the existing distance ordering. The original summary bars
remain available.

`matrix_spearman_cases__<tag>.csv` beside each matrix JSON contains the overall,
fixed-train, and fixed-validation statistics, including undefined reasons. The
same statistics are under `delta_spearman.per_train` and `.per_val` in the JSON.
With both proxies present, MMD and Wasserstein each get their own outputs.
`--delta_arms ARM ARM` can select a different two-method comparison.

For every supported single-channel model and all four experiment methods, using
the already-evaluated last checkpoints:

```bash
for model in cats dlinear lsinet semixer timexer mlf pdf; do
  python mmd_proxy/run.py matrix \
    --config mmd_proxy/configs/grid_8x8_training.json \
    --out_dir results/grid_8x8_proxy_4536_504_504 \
    --set model.name="$model" --seeds 0 \
    --arms random greats mmd_val wasserstein_val \
    --summary last
done
```

Use `--summary selected` for validation-selected checkpoints, or omit `--seeds`
to average all available seeds. The command reads saved results without model
evaluation or retraining. Missing results remain holes; they do not become zero
gains. A baseline compared with itself has constant zero deltas, so the useful
comparisons here are each proxy against GREATS with random as the baseline.

To draw only the overall selected-checkpoint Spearman scatter—without the two
bar panels or any of the other matrix figures—run:

```bash
python tools/plot_selected_spearman.py \
    --config configs/grid_study.json \
    --out_dir results
```

This reads existing `results.json` files and writes only
`_sweep/figures/spearman_selected__<model>.png`. It does not retrain or load the
test dataset. Use the same `--out_dir` that the sweep used.

```
matrix_by_train__<model>.png         one panel per corpus,    x = every val
matrix_by_val__<model>.png           one panel per val block, x = every corpus
matrix_delta_by_train__<model>.png   the same, on (arm - baseline)
matrix_delta_by_val__<model>.png     the same, on (arm - baseline)
matrix_delta_spearman__<model>.png   do the two guided arms help in the same
                                     cells? scatter + a bar per corpus and val
matrix__<model>.json                 the tables behind them, per arm
```

The `delta` pair is where the selection effect actually lives. A raw test loss
is mostly *the cell* — how hard this corpus and this test block are together —
and every arm in that cell pays it, so a 2% selection effect is a wiggle on a
line whose shape is something else entirely. Subtracting the baseline leaves the
effect and puts every panel on one axis around zero: below the line is a cell
where guiding beat `random`.

The agreement figure correlates `(greats - random)` against `(mmd_val - random)`
cell by cell — the grid-level proxy claim, stated on gains rather than on
losses — and then within each corpus and within each val block, so a correlation
carried by a handful of settings is visible as such. It reports **two** numbers:
the ordinary one, and one measured with the baseline's seeds split in half so
that the two differences do not share a baseline. They share one otherwise, and
a shared baseline correlates the differences all by itself: on a synthetic grid
whose three arms are drawn independently at 3 seeds, the shared-baseline
correlation is about +0.5 and the split one is +0.03. Read them together; the
gap is the artefact.

## Gap coverage and failure analysis

Two post-processing tools inspect an existing grid without retraining it.

To inspect whether the selected train/validation pairs cover a broad range of
distribution gaps, draw the train-by-validation heatmap and a separate coverage
diagnostic with sorted train medians, validation medians, and cell gaps:

```bash
python tools/plot_gap_grid.py \
    --config configs/grid_5x5.json \
    --out_dir results_seed7
```

This tool reads only the existing `gap.json` files; it never opens test data.
Missing cells are gray and the title reports the completion fraction, so a
partially run row cannot look like a low gap. It writes two PNGs plus the plotted
values as CSV and a JSON summary under `results_seed7/_sweep/figures/`.

To build a new 30 × 30 grid by ranking every candidate against the configured
test anchor and spacing the selections over the observed MMD² range:

```bash
python tools/select_even_grid.py \
    --config configs/wide_gap.json \
    --data_path /absolute/path/to/TSF-DS-Proxy/demos/local_data \
    --baseline_config configs/grid_31x31.json \
    --n_train 30 --n_val 30 \
    --allow_test_anchor \
    --output configs/grid_30x30_even.json
```

If `--data_path` is omitted, the script resolves the definite path
`<repository parent>/demos/local_data` from its own location rather than using
the current working directory or a possibly stale path stored in the config.

The selector uses every candidate listed in `sweep.train` and
`val_candidates`; it does not try alternative per-dataset channel caps. It
computes exact MMD² from every train and validation split to `study.test`, then
selects points nearest linearly spaced targets from the observed minimum to
maximum. The shared fitted gamma is pinned in the generated config. The JSON
report contains both complete rankings, selected targets, spacing errors, and a
comparison with the old grid; the companion PNG draws both ranking curves.

`--allow_test_anchor` is intentionally required when the anchor is also
`study.test`: this construction is test-informed, and the generated config and
report are labeled accordingly. Its eventual test result is descriptive for
that target, not an untouched-test estimate. To retain the previous test-free
manifold-coverage selector, pass `--strategy geometry` instead.

To plot a grid config as exactly `n_train + n_val` distances to one common test
anchor—not the `n_train × n_val` pairwise matrix—run:

```bash
python tools/plot_gaps_to_test.py \
    --config configs/grid_30x30_even.json \
    --data_path /absolute/path/to/TSF-DS-Proxy/demos/local_data
```

This directly materializes `study.test`, computes bootstrap MMD² from every
configured train split to that test and every configured validation split to
the same test, and writes a four-panel PNG plus CSV and JSON. For a 30 × 30
config there are exactly 60 rows. This is explicitly test-informed analysis and
does not train a model.

To redraw the figure later from that saved JSON without reopening any dataset
or recalculating a gap:

```bash
python tools/plot_gaps_to_test.py \
    --from_json results/grid_30x30_all_channels__exact_gaps_to_test.json \
    --output results/grid_30x30_all_channels__exact_gaps_to_test.png
```

To ignore the previously capped candidate JSON entirely, scan **every usable
channel** in `local_data`, cut each channel into train `0:8` and validation
`8:9`, rank both against `ETTh1:OT:9:10`, and select 30 evenly across each
observed MMD² range:

```bash
python tools/build_even_grid_from_local_data.py \
    --config configs/wide_gap.json \
    --data_path /absolute/path/to/TSF-DS-Proxy/demos/local_data \
    --test ETTh1:OT:9:10 \
    --n_train 30 --n_val 30 \
    --device cuda:0 \
    --output configs/grid_30x30_all_channels.json
```

`wide_gap.json` supplies only geometry/model/training defaults in this command;
its old 185-candidate lists are not used. The generated config removes
`val_candidates` so later tools cannot silently fall back to that restricted
pool. A complete all-channel ranking, selected targets, spacing errors, and a
selection figure are written beside the config. CUDA accelerates the pairwise
RBF kernels; CSV scanning, window construction, RevIN representation, and gamma
fitting remain on CPU.

To find cells where the offline MMD proxy predicts the GREATS training effect
well or badly, and then inspect the complete raw train/validation/test series:

```bash
python tools/analyze_proxy_failures.py \
    --config configs/grid_5x5.json \
    --out_dir results_seed7 \
    --n_good 3 --n_bad 3
```

For each common seed, the diagnostic compares `(mmd_val - random)` test MSE
with `(greats - random)` test MSE—the exact coordinates in the selected
Spearman graph. “Good” means the two deltas have the same sign and the smallest
absolute difference; “bad” prioritizes sign disagreements and then the largest
difference. The output directory contains the all-cell scatter, a ranked
CSV/JSON, and one all-sample timeline
per selected good or bad cell. When train, validation, and test are different
datasets or channels they are separate aligned lanes, because putting them on a
single time axis would imply a false temporal alignment.

Unlike the gap visualizer, failure analysis is explicitly post-hoc: it reads the
stored holdout metrics and opens raw test series to draw the timelines. It does
not alter results, train, choose a subset, or select a checkpoint, and its case
ranking must not be fed back into the primary experiment.

The model is a directory level *inside* each cell, so one grid holds one set of
results per backbone and `matrix` is run once per backbone — a test MSE is not
comparable across architectures, so the two figures are per model and say so in
their filename and their title:

```bash
for m in cats dlinear lsinet mlf pdf semixer timexer; do
    python run.py matrix --config configs/grid_study.json --set model.name=$m
done
```

The same numbers panelled the two ways round: a row of the grid is "this
corpus, against every val", a column is "this val, over every corpus". Each arm
is a line, `random` underneath the arms being judged, the band is the spread
over seeds, and each panel title counts the cells where each arm beat the
baseline.

The test checkpoint policy is precommitted by `report.summary`:

- `"selected"` evaluates the epoch chosen by that cell's validation block.
- `"last"` evaluates the final epoch, removing checkpoint selection from a
  comparison across validation blocks.

In a precommitted run, each policy evaluates exactly one checkpoint on test and stores either
`summary.selected_test_<metric>` or `summary.last_test_<metric>`. There is no
per-epoch test trace or test oracle.

For example, a fixed-last-epoch grid is run and plotted with:

```bash
python run.py sweep --config configs/grid_study.json \
    --set report.summary=last --out_dir results_last \
    --stages gap subset train report
python run.py matrix --config configs/grid_study.json \
    --set report.summary=last --out_dir results_last --summary last
```

If a selected-checkpoint grid has already trained, it does **not** need to be
trained again. `last_eval` loads its saved final checkpoints and writes a
separate `results_last.json`, leaving `results.json` byte-for-byte unchanged:

```bash
python run.py sweep --config configs/grid_study.json --stages last_eval
python run.py matrix --config configs/grid_study.json --summary last
```

When validation originally selected the final epoch, `last_eval` reuses that
test metric without opening the holdout. Otherwise it performs one additional
post-hoc test evaluation and records that fact in `posthoc_last`. Consequently,
these figures are diagnostics, not a retroactively precommitted primary result.

Every panel of both figures is in the same units — one fixed test block for the
whole grid — so the y-axis is shared and a panel sitting higher than its
neighbour means what it looks like. `--free_y` turns that off for reading a flat
panel's shape. Cells with no `results.json` are reported as holes, listed in
`matrix.json` and left as gaps in the lines rather than interpolated over.

Flags: `--summary`, `--baseline`, `--arms`, `--trains`, `--vals`,
`--max_trains`, `--max_vals`, `--free_y`, `--dpi`.

## Choosing corpora at scale: `make_study.py`

A directory like `demos/local_data` holds tens of thousands of
`(dataset, channel)` pairs, and most are not corpora anyone should train on.
`tools/make_study.py` screens them and writes a sweep config:

```bash
python tools/make_study.py --survey --per_dataset 8        # what passes, what doesn't
python tools/make_study.py --per_dataset 12 --out configs/wide_gap.json
```

`configs/wide_gap.json` as shipped is 185 corpora from 22 datasets. Channels are
sampled **spread across the channel index**, not taken from the front — the first
12 of `electricity` are 12 neighbouring meters, which is one corpus repeated
twelve times.

What it rejects, and why each matters:

| rejected | why |
|---|---|
| transposed files | the `m4-*` CSVs are series-per-row, timestep-per-column. Read as wide format they load, plot and produce numbers while treating each *timestep* as a channel — wrong in a way nothing downstream can detect |
| `*_test`, `*_label` | another split of a file already present; including both puts the same data in the study twice |
| too short | a series needs `n_blocks × (seq_len + pred_len)` steps to be cut into blocks |
| under budget | a channel that cannot supply `--budget` windows would be compared against others at a smaller size, silently breaking the control the budget exists to enforce |
| non-finite | one NaN row poisons every kernel it appears in |
| near-constant | a binary label or flatlined sensor; MMD on it is degenerate and most of its windows are genuinely identical |

Rejections are recorded in the generated config's `_rejected` block, so a study
says what it excluded and why.

## Adding data: Monash

`tools/fetch_monash.py` pulls from
[Monash-University/monash_tsf](https://huggingface.co/datasets/Monash-University/monash_tsf)
and converts the `.tsf` archives into the wide CSV layout this package reads.

```bash
python tools/fetch_monash.py --list           # catalogue + what is on disk
python tools/fetch_monash.py --all --max_channels 12
python tools/fetch_monash.py pedestrian_counts oikolab_weather
```

Output lands in `demos/local_data/monash_<key>.csv` and is usable immediately —
nothing registers it:

```json
"train": ["monash_pedestrian_counts", 3, "0:8"]
```

The conversion is lossy by necessity (Monash is long-format, variable-length,
sometimes gapped; this package needs one shared time axis), and the flags are the
losses: `--max_channels` keeps the N longest series, `--min_length` drops short
ones, `--fill` interpolates gaps or drops the series carrying them. A series needs
`n_blocks × (seq_len + pred_len)` steps — 1,920 at the defaults — and `--list`
prints each file's real length so that can be checked before it is used.

## Writing a config

```json
{
  "study": {
    "train": ["electricity", 5],
    "val":   ["ETTh1", "OT", "8:9"],
    "test":  ["ETTh1", "OT", "9:10"]
  },
  "data":      {"path": "../demos/local_data", "n_blocks": 10,
                "seq_len": 96, "pred_len": 96, "budget": 8000},
  "model":     {"name": "cats", "d_model": 256},
  "training":  {"epochs": 15, "batch_size": 32, "lr": 1e-4, "seeds": [0, 1]},
  "selection": {"ratio": 0.5, "arms": ["random", "greats", "mmd_val"]},
  "distance":  {"repr": "revin", "on": "xy"}
}
```

Every series is cut into `n_blocks` equal chronological blocks, and one selector
shape names all three parts: `[dataset, channel, "start:end"]`, a half-open block
range. `"0:8"`, `"8:9"` and `"9:10"` tile a 10-block series, which is what makes
a train/val/test triple checkable by intersection rather than by convention. A
channel may be a column name or an index; the range is optional on the training
corpus and defaults to the whole series.

**Use a corpus from a different dataset.** On an in-domain corpus every window is
already drawn from the target distribution and both selectors have little to
choose between. A foreign corpus is where "keep the half that looks like the
target" and "keep the half whose gradients help the target" can disagree — which
is the only situation in which the proxy question has an answer. `gap` prints
which of the two situations a config is in, before any GPU time is spent.

## Cost and MMD estimator benchmarks

Profile the one-time grid kernel fit, one cell's distribution gap and offline
subset construction, and one production-shaped epoch of `mmd_val`, raw GREATS,
and diverse GREATS:

```bash
python tools/benchmark_training_costs.py \
    --config configs/grid_5x5.json --cells 0 --seed 0 --repeats 6 \
    --output benchmark_training_costs.json
```

The configured GREATS warmup is preserved. Every fresh model runs two consecutive
production epochs: epoch 1 contains the configured warmup, while epoch 2 is a
directly measured fully-active GREATS epoch with the optimizer and OneCycle
scheduler advanced normally. Repetitions use counterbalanced variant order; the
report uses their median and also includes synchronized active-selector timings.
Training timings exclude model construction, validation, checkpoint I/O and test
evaluation. No test windows are materialized. Pass more cell indices after
`--cells` when a single cell is not representative.

Compare cheaper MMD estimators against exact unbiased quadratic MMD on the same
fixed train/validation samples:

```bash
python tools/benchmark_mmd_estimators.py \
    --config configs/grid_5x5.json --cell 0 --repeats 20 \
    --output benchmark_mmd_estimators.json
```

This reports paired linear-time MMD, block MMD, exact MMD on smaller uniform
samples, and random Fourier features. It writes both JSON and CSV with median
runtime, speedup, bias, MAE, RMSE and relative MAE. The comparison uses the
grid's shared bandwidth and never loads test.

## Extending it

| to add | edit | contract |
|---|---|---|
| a **dataset** | drop a CSV into `data.path` | first column a date, the rest channels |
| a **model** | `mmdproxy/models/` + one line in `BUILDERS` | `build(spec, enc_in, seq_len, pred_len)` returning `[B,seq,C] → [B,pred,C]`; instance-normalise each window; use `nn.Linear` / `nn.LayerNorm` leaves so the ghost-gradient scorer can read it |
| a **selector** | `mmdproxy/selection/selectors.py` + one line in `ARMS` | subclass `PoolSelector` or `BatchSelector`; return positions, and a per-window score if you have one |
| a **representation** | `mmdproxy/distance/reprs.py` + `REPRS` | `[N,T,C] → [N,D]` |
| a **distance** | `mmdproxy/distance/metrics.py` | used by `bootstrap`, which supplies the error bars |

## Layout

```
mmdproxy/
  spec.py          how a train/val/test triple is written down
  config.py        the experiment as one JSON document
  data/            series loading, block geometry, windows, the Bundle
  distance/        representations, MMD and friends, greedy kernel herding
  models/          the model registry (cats, dlinear)
  selection/       the selector interface, ghost gradients, the arms, the recorder
  training/        one training loop, for every arm
  experiment/      the five stages, the two grid stages, and the figures
run.py             the CLI
configs/           three worked examples
```

## Conventions that change what is measured

- **Leakage.** A training source drawn from the val or test *dataset* loses those
  blocks, whatever channel it is: contemporaneous channels share the events the
  test block is made of. `data.overlap` controls it (`truncate` by default).
- **Scaling.** Each series — each `(dataset, channel)`, since a dataset's
  channels are not in shared units — is standardised by a `StandardScaler` fit
  only on the blocks that are never scored, so nothing about the blocks being
  scored informs the units the losses are measured in. The loss is reported in
  those units, so it scales as `1 / sigma^2`: which blocks the scaler saw is not
  a detail. In a **sweep** the excluded set is therefore a property of the study,
  not of the cell — the union of every val block in the grid plus the test
  block, injected into each cell as `data.held_out`. Left per-cell (which is
  what a single-triple run still does, correctly, since it has nothing to be
  compared against) a cell whose val lands on the test dataset fits that series
  on one block fewer, and reports a test MSE 0.53% apart from its neighbours for
  *identical* weights.
- **Budget.** `data.budget` caps the corpus so two corpora of very different
  length stay comparable. Windows are taken evenly spread, never as a prefix.
- **One kernel.** The RBF bandwidth is fitted once and reused by `subset`, by
  the online MMD selector and by the report. These numbers are ranked against
  each other, and a per-pair bandwidth would make the ranking partly a ranking
  of bandwidths — measured on 32 cells of the wide grid, a per-cell fit spans
  1.9x. In a **sweep** it is therefore fitted over the whole grid — every
  corpus and every candidate validation block, never test — before any cell runs, cached in
  `_sweep/kernel.json` and written into each cell, so eight shards on eight GPUs
  all score with one ruler. `distance.gamma` pins it explicitly and skips that,
  which is what the `gap_plot_thin` configs do. `gamma` is part of the stage
  fingerprint: change it and `gap`/`subset` refuse to reuse what the old kernel
  chose.
- **One schedule.** A batch selector is handed `batch_size` windows and steps on
  `ratio x batch_size` of them. A pool selector is handed a corpus `ratio` the
  size and trains on whole batches — so at the same `batch_size` it would take
  half the optimiser steps at double the batch, and `mmd_val - random` would be
  measuring the subset *and* the schedule. `training.pool_batch: "match"` (the
  default) scales a pool arm's batch by `ratio`, giving both 141 steps of 16 at
  the shipped geometry; `"same"` restores the old behaviour.
- **A selector that cannot score falls back to `random`, not to `full`.** GREATS
  needs an `nn.Linear` / `nn.LayerNorm` leaf to read a ghost gradient from. On a
  backbone with neither it keeps a random `ratio` of the batch and says so once,
  and `fallback_steps` in the run record counts it — degrading to the control is
  reportable, degrading to twice the data is not.
- **Checkpoints.** Every epoch of every run is saved, which is ~570 GB for a
  961-cell `cats` grid at 3 arms x 3 seeds. Only `probe` reads a mid-training
  checkpoint, so a grid that is not probed can set
  `training.keep_checkpoints: "last"` (or an integer N).
- **Exact positions.** The training loader carries each window's corpus position,
  so "which windows did this arm train on" is read off, not reconstructed by
  hashing window contents — which silently fails on any corpus with genuinely
  duplicate windows.

## Requirements

`torch`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`; `datasets`
only if `data.path` is unset and a CSV has to be downloaded.


## Wasserstein selection

Run the two new arms alongside the existing controls from this directory:

```bash
python run.py all --config configs/smoke_wasserstein.json --states init 1
```

For an existing study, select `wasserstein_val` and/or `wasserstein_batch` in
`selection.arms`, or pass them to `train --arms`. Direct training also saves the
offline subset in `subsets.json`. The `subset` stage adds it when
`wasserstein_val` is in `selection.arms`, including when MMD subsets are cached.
The offline selection is shared across model backbones and training seeds.

Both arms use `distance.repr`, `distance.on`, and the validation
`distance.pool`, just like MMD. They minimize squared Euclidean transport cost
between represented windows, with no RBF bandwidth. For a keep budget k, the
validation target contains k equally weighted atoms: each validation window
appears floor(k/m) times, with the remainder drawn without replacement using
`target_seed` (default 0). When k < m this is a validation subsample; when k = m
it is the full empirical validation distribution. Rectangular one-to-one
assignment chooses k distinct training windows and globally minimizes W2² to
**this balanced target sample**, not generally to the full validation pool.
This preserves window geometry; it does not flatten all values into one scalar
distribution. The implementation uses SciPy's
[linear_sum_assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html).

The saved row labels this objective explicitly and records target indices,
seed, W2², W2, selected corpus positions, and elapsed time. Target indices refer
to the finite validation representation pool. There is no independent per-window
attraction score: the assignment is a joint subset decision. The batch arm uses
the same fixed target seed on every step and selects immediately (no warmup).

Per-arm options are `target_seed` and `max_cost_mb` (default 512 MiB):

```bash
python run.py train --config configs/smoke_wasserstein.json \
    --out_dir results_wasserstein_seed11 \
    --set selection.options.wasserstein_val.target_seed=11 \
    --set selection.options.wasserstein_val.max_cost_mb=1024
```

The dense float64 cost matrix needs 8 × k × N bytes, plus solver/input overhead;
large offline corpora can be expensive. The memory guard fails before allocating
the cost matrix. Reduce `data.budget` or use the batch arm for larger studies.
Use a separate results root when changing selector settings. Test data never
enters either selector.

Outcome tables and distribution/overlap reports include these arms. Existing
MMD distances and GREATS-versus-MMD score diagnostics retain their original
meaning; they are not relabeled as Wasserstein metrics. To compare grid-level
outcome gains, pass `--delta_arms greats wasserstein_val` to `matrix`.

## Fixed split quotas for the 8×8 proxy study

`configs/grid_8x8_proxy.json` retains the same eight training selectors, eight
validation selectors, and `ETTh1:OT:9:10` test selector. Its data section now has:

```json
"budget": 4536,
"val_budget": 504,
"test_budget": 504,
"budget_mode": "even",
"budget_seed": 0
```

These are **window counts**; every window still has 96 input and 96 forecast
time steps. Quotas select evenly spread windows within the configured blocks.
Validation guidance and checkpoint evaluation share the same 504-window subset.
The test is the same deterministic 504-window subset across cells, models, and
training seeds. A validation/test source with too few windows raises an error.
Without these new quota fields, other configs keep their existing full-split
evaluation behavior. Their default data fingerprints are unchanged. Setting a
quota changes the fingerprint, so old gap/subset/training caches cannot be
silently reused.

From the **repository root**, calculate the eight training-to-test and eight
validation-to-test MMD² gaps over all windows inside these quotas:

```bash
python mmd_proxy/tools/plot_gaps_to_test.py \
  --config mmd_proxy/configs/grid_8x8_proxy.json \
  --exact --compact \
  --output results/grid_8x8_proxy_4536_504_504/_sweep/gaps_to_test.png
```

This preserves the existing RevIN representation and pinned kernel bandwidth.
`--exact` uses all 4,536/504/504 quota-selected windows, bypassing the additional
`distance.pool` and bootstrap subsampling. It produces a labeled two-panel PNG,
a CSV of the 16 gaps, and a JSON recording window counts and data settings.
The unbiased MMD² estimator can be slightly negative near zero. The diagnostic
uses test observations as its reference; it does not feed those observations
into selectors or train a model. Do not use these test gaps to tune the study.

For a CPU-only run append `--device cpu`; otherwise `--exact` uses CUDA when
available. `--data_path /absolute/path/to/local_data` overrides the CSV location.
To redraw a saved result without reading datasets, use `--from_json <result.json>
--compact --output <figure.png>`.

`bash run_grid_8x8_proxy.sh` is now training-only: it expects the prepared
data artifact described below and writes quota-controlled runs under
`results/grid_8x8_proxy_4536_504_504/`. It runs all four arms (random, GREATS,
Wasserstein, MMD) for CATS and DLinear. The previous
uncapped-evaluation runs are a different experiment and need to be rerun for
this protocol; the gap calculation alone does not retrain them.

## Modular workflow: generate data, then train the grid

The data artifact is the interface between the two stages. Run these commands
from the **repository root**.

**1. Generate the data once.**

```bash
python mmd_proxy/tools/prepare_grid_data.py \
  --config mmd_proxy/configs/grid_8x8_proxy.json \
  --output prepared_data/grid_8x8_4536_504_504
```

This saves exactly eight training datasets (4,536 windows each), eight validation
datasets (504 each), and one fixed ETTh1 test dataset (504). Windows include the
scaled input/target values and the time features used by the models. Sampling,
block exclusions, and scaler fitting happen here. Test creation is an explicit
part of generation; training still loads test arrays lazily for evaluation.
No model is built or trained during generation.

The artifact contains `train_00.npz` through `train_07.npz`, `val_00.npz` through
`val_07.npz`, `test.npz`, `manifest.json`, and `experiment.json`. The manifest
records geometry, split counts, selector identities, file checksums, and a
dataset ID. Each split is stored once and reused across cells, models, arms,
and seeds. The same command also computes the 16 gaps from these **saved arrays**
and writes `gaps_to_test.png`, CSV, and JSON alongside them. Pass `--no-gaps` to
skip this diagnostic, `--device cpu` to use CPU for gaps, or `--data-path` to
relocate the input CSVs. An existing nonempty output directory is never replaced;
use a new directory when regenerating a data design.

**2. Train from that artifact.**

```bash
python mmd_proxy/tools/train_grid.py \
  --data prepared_data/grid_8x8_4536_504_504 \
  --output results/grid_8x8_proxy_4536_504_504 \
  --models cats dlinear --resume
```

The training stage does not read CSVs, sample datasets, or fit scalers. It loads
the saved windows, forms the 8×8 cross product, and uses the existing selectors,
optimizer loop, checkpoint policy, and evaluation code. Offline subset selection
is a training-method operation and remains here; it does not redefine the data
artifact. Results retain the data ID so runs can be traced to the same data.
Changing models, seeds, epochs, learning rate, or selection rules does not require
generating the datasets again. Changing quotas, geometry, or held-out blocks
requires a new artifact; conflicting settings or changed data files are rejected.

Useful training options:

```bash
# Inspect the schedule without training.
python mmd_proxy/tools/train_grid.py \
  --data prepared_data/grid_8x8_4536_504_504 \
  --output results/grid_8x8_proxy_4536_504_504 --dry-run

# Run a selected cell with one seed/model.
python mmd_proxy/tools/train_grid.py \
  --data prepared_data/grid_8x8_4536_504_504 \
  --output results/grid_8x8_proxy_4536_504_504 \
  --models dlinear --cells 0 --seeds 0 --resume
```

`--arms`, `--epochs`, repeatable `--set training.lr=...`, `--stages`, and
`--plot-every` expose the existing experiment controls. Defaults run `gap`,
`subset`, and `train`; the gap here is train-to-validation for selectors, distinct
from the generation-stage test-reference diagnostic. With both models, four
arms, and three configured seeds, the complete schedule is 1,536 training runs.
`bash run_grid_8x8_proxy.sh` is a convenience wrapper for stage 2 only; `DATA_DIR`
and `OUT_DIR` can override its defaults.

The data directory is portable: copy the entire artifact to another machine and
pass its new path to `--data`. The training entry point resolves paths there;
raw CSVs are unnecessary. `prepared_data/` is ignored by Git, as is `results/`.
The raw-CSV entry points remain available for existing experiments.

### Control the prepared-data grid run

The prepared-data entry point uses the existing experiment sweep driver. Its
controls are configurable rather than hardcoded. A training-only example is
`configs/grid_8x8_training.json`; it points to the data artifact but does not
repeat its quotas, split definitions, or scaler settings.

From the repository root:

```bash
python mmd_proxy/tools/train_grid.py \
  --config mmd_proxy/configs/grid_8x8_training.json \
  --models cats dlinear \
  --methods random greats wasserstein_val mmd_val \
  --seeds 0 1 2 --resume --dry-run
```

Remove `--dry-run` to run it. The config supplies data/output paths and training
settings; `--data` and `--output` can override those paths. Relative paths in the
config resolve from the config directory; CLI paths resolve from the working
directory. `--config` may also be an existing full experiment config: provide
`--data` if that config does not specify a prepared data directory.

| Control | Meaning |
|---|---|
| `--config FILE` | Overlay a training/experiment config on the saved experiment |
| `--models cats dlinear` | Models to run; `--model` is an alias |
| `--methods greats mmd_val` | Methods to run; `--arms` remains an alias |
| `--seeds 0 2 7` | Explicit seed IDs; `--seed` is an alias |
| `--num-seeds 5` | Seeds 0–4, as an alternative to `--seeds` |
| `--cells 0 7 15` | Only these grid cells, numbered in the dry-run listing |
| `--trains electricity --vals SWaT` | Filter source/validation names |
| `--max-cells 4` | Limit the selected cells |
| `--epochs 15 --gpu 1` | Override epoch count and CUDA device index |
| `--set training.lr=0.0002` | Other existing config overrides; repeatable |
| `--stages gap subset train` | Which existing experiment stages to execute |
| `--resume` | Reuse completed method/seed runs and fill missing ones |
| `--reuse-shared-data` | Explicitly reuse caches and resume model results across a prepared-data ID difference, when every other fingerprint setting matches |
| `--no-resume` | Rerun requested method/seed runs |
| `--dry-run` | Validate data compatibility and list the requested schedule |
| `--keep-going` | Record failed cells and continue |

Precedence is **saved experiment < supplied config < `--set` < explicit flags**.
Seeds and methods selected by flags are saved in each effective run config.
With `--config`, omitting `--models` uses its top-level `models` list when
present, otherwise its `model.name`. An explicit `--set model.name=...` selects
one model, and `--models ...` takes precedence over both. Without
`--config`, the original CATS+DLinear default is preserved, unless `model.name`
is explicitly changed with `--set`. When switching models, unrelated architecture
fields are cleared; explicit `--set model.*` overrides are still applied.

Data compatibility is checked before a dry run or training. A new training
config may change model, method, seeds, or optimizer settings; changing data
quotas or geometry still requires a newly generated artifact. Resume can extend
seeds/methods, but different epochs, learning rates, or other fingerprinted
settings require a separate results directory.

When adding architectures to the same experiment, the prepared datasets,
distances, and saved subsets are shared. If legacy `gap.json` or `subsets.json`
records a different prepared-data ID and you are continuing with the same
prepared data, pass `--reuse-shared-data` alongside `--resume`. This asserts
reuse of the existing data; it does not prove numerical equivalence to an
unavailable older artifact. The option accepts only the ID difference: source
selectors, quotas, geometry, sampling seed, scaling, held-out blocks, kernel,
representation, and selection ratio must still match. Current prepared files
retain checksum validation. For partial model results, the same option allows
`--resume` to preserve completed method/seed runs and fill missing ones across
an ID-only difference; architecture, optimizer, epochs, selector options, and
report settings must all match. Existing last-checkpoint evaluations are also
preserved when extending the corresponding final-evaluation artifact.
Original cache fingerprints are preserved, and `shared_data_reuse.json` records
the original/current IDs for each reused cache. Model folders record original
and current fingerprints in `prepared_data_reuse.json`, before results are
extended. No data generation or cache
recalculation is needed for this continuation.

### Additional attention backbones: TimeXer, MLF, PDF

`configs/grid_8x8_extra_models.json` schedules `timexer`, `mlf`, and `pdf` with
the same frozen 4,536/504/504 data, 8×8 grid, four selection methods, 15 epochs,
and seeds 0/1/2. Install the requirements (including `einops`, needed by
TimeXer and PDF), then run from the repository root:

```bash
python -m pip install -r mmd_proxy/requirements.txt
python mmd_proxy/tools/train_grid.py \
  --config mmd_proxy/configs/grid_8x8_extra_models.json \
  --seeds 0 --resume --gpu 0
```

Remove `--seeds 0` to run all three configured seeds. Append `--dry-run` to
validate and list the schedule without training. `--output` can point at the
existing results root; each model writes into its own directory within each
cell. Use `--models timexer mlf pdf` with the original training config for the
same model selection. No data regeneration is needed.

For post-hoc last-checkpoint evaluation, rerun that command with
`--stages last_eval`. For matrices, use `run.py matrix --summary last` once per
model, with the same results root and matching model name. The matrix command
continues to take one model per invocation.

These are forecasting-MSE experiments under the shared pipeline: MLF auxiliary
outputs are excluded from the training loss, and MLF/PDF receive the adapter's
standard normalization defaults. TimeXer receives one channel and no real
exogenous features in this experiment. They do not reproduce the full original
paper training recipes. Integration tests cover all four selectors, active
GREATS scoring without fallback, and final-checkpoint reloads on frozen 96/96
windows for all three models. TFPS remains excluded from the single-channel grid.

The shell wrapper forwards the same flags. For example:

```bash
bash run_grid_8x8_proxy.sh \
  --config mmd_proxy/configs/grid_8x8_training.json \
  --model dlinear --methods mmd_val --seeds 0 1 --cells 0 7 --dry-run
```

Without `--config`, it retains the usual `DATA_DIR`/`OUT_DIR` defaults. With an
explicit config, paths come from that config or explicit CLI path flags.

### Plot all used datasets in one overview

```bash
python mmd_proxy/tools/plot_grid_data.py \
  --config mmd_proxy/configs/grid_8x8_training.json
```

This writes `used_data_mmd.png` and `used_data_wasserstein.png` inside
`prepared_data/grid_8x8_4536_504_504`: eight training panels in the left column,
eight validation panels in the right column, and one fixed test panel spanning
the bottom. Each column is sorted independently from smallest to largest
distance to the fixed test subset. The curves and their internal window order
are identical across the two figures. For a source/data-generation config without a prepared path, also pass
`--data prepared_data/grid_8x8_4536_504_504`.

Distances use every saved window with the configured representation and window
portion (`revin` and `xy` in this experiment). MMD² uses the shared configured
RBF kernel gamma; its unbiased estimate can be slightly negative. Wasserstein
uses exact empirical W₂ with squared Euclidean transport cost. The single
coordinate displayed in each curve is only for visualization; distances use
the full represented windows. `used_data_distances.csv` records both scores
and rankings. Use `--sort-by mmd` or `--sort-by wasserstein` for just one figure,
or `--sort-by config` for the original config order.

The horizontal axis counts **used windows**: 4,536 training points and 504
validation/test points. Each plotted point is the **last observed input value
of one saved window**, in the experiment's scaled units. This gives a simple
quota-length curve without plotting the entire raw timeline or pretending that
4,536 windows are 4,536 consecutive original time steps. It does not show all
192 coordinates of every window. `--point first-input`, `first-target`, or
`last-target` selects another fixed coordinate. No extra sampling, display cap,
or dataset generation occurs. A matching CSV contains every plotted point;
JSON records the selected sources, counts, coordinate, and prepared dataset ID.
`--output path/to/figure.png` changes the destination base name; ranked figures
receive `_mmd` and `_wasserstein` suffixes.
