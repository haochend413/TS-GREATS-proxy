# Joint Wasserstein / MMD outcome-proxy analysis

From the `TS-GREATS-proxy` repository root:

```bash
python mmd_proxy/tools/compare_proxy_failures.py \
  --results-root results/grid_8x8_proxy \
  --models cats dlinear
```

Paths are relative to your working directory, so an absolute results path works
from anywhere. Point to the sweep root containing `<cell>/<model>/results.json`,
not `_sweep/figures/comparisons`. Requires `numpy`, `scipy`, and `matplotlib`.
The script imports only the repository's pure selector helpers; no GPU is needed.

By default all available seeds common to **all four arms** are used per cell.
To require the original three seeds:

```bash
python mmd_proxy/tools/compare_proxy_failures.py \
  --results-root results/grid_8x8_proxy \
  --models cats dlinear --seeds 0 1 2 --min-seeds 3 \
  --tolerance-pp 1 --zero-pct 0.5
```

Gain is the average of `100 * (random_loss - arm_loss) / random_loss` over
matched seeds. Positive means better than random. A proxy is descriptively
"good" if its mean gain is within 1 percentage point of GREATS and has the
same direction. Gains in [-0.5%, +0.5%] count as neutral. If all three methods'
mean gains fall in that neutral band, the cell is classified `near_zero`.
These are configurable descriptive thresholds, not statistical significance
criteria. Compare sensible threshold choices before interpreting group counts.

Default outputs: `results/grid_8x8_proxy/_sweep/proxy_comparison/`.

- **Start with `report.md`**: lists every actual train/validation pair in the
  five groups (both succeed, only Wasserstein, only MMD, both fail, near-zero),
  with the three gains and two prediction errors. Includes success-set and
  failure-set overlap counts, plus overlap across models.
- `<model>_overlap.png`: a 2x2 count of success/failure combinations. Near-zero
  cases are set aside. Success means predicting the GREATS outcome, including
  correctly predicting harm; it does not necessarily mean lower forecasting loss.
- `overlap.csv`: intersection, union-based Jaccard, unique, and neither counts
  for success/failure sets. Two empty sets have undefined Jaccard. Cross-model
  overlap uses matching pairs with identical seed sets and excludes near-zero
  cases in either model.
- `<model>_<group>.csv`: every sample in each success/failure group, including
  source paths for further inspection. Sample IDs are local to this analysis;
  use train/val names to match cells between runs.
- `<model>_heatmaps.png`: Wasserstein error minus MMD error, plus success groups.
  Blue means Wasserstein is closer to GREATS; red means MMD is closer.
- `<model>_agreement.png`: GREATS gain vs each proxy's gain; bars show seed SD.
- `cells.csv`: matched-seed gains, errors, direction agreement, seed SDs,
  seed-level agreement fractions, groups, and source file paths.
- `paired_seeds.csv`: the individual losses underlying the comparisons.
- `summary.csv`: magnitude error, direction accuracy, ordinary Spearman, and
  disjoint-seed Spearman diagnostics for each model and each train/val slice.
  The two split diagnostics swap the seed partitions. They are noisier and may
  be undefined with too few cells or constant gains; no p-values are reported.
- `representative_cases.csv`: up to three cells per model per group, ranked by
  the absolute GREATS gain. Check the seed SD and seed agreement fraction before
  treating a case as stable. The source paths identify cases for further timeline
  or selected-window inspection; this script does not load raw series.
- `cross_model.csv`: matched train/val cells and whether the preferred proxy
  changes between forecasting models. Ties use `--tie-pp` (default 0.1 pp).
- `missing.csv`: existing results that lack enough common seeds, plus missing
  model directories. Entirely absent grid cells cannot be enumerated without a
  sweep config. Heatmap axes are the union of comparable cells for that model.
- `analysis.json`: arguments, definitions, exclusions, and interpretation notes.

`error_pp` is the absolute difference of mean gains. `seed_mae_pp` is the mean
absolute paired-seed difference and can reveal cancellation across seeds.
Because gains are normalized per seed, raw-loss baseline cancellation does not
remove the random loss in the denominator. The split correlations use entirely
disjoint arm and baseline runs, in both directions, to diagnose shared-run noise.
Cells sharing sources or validation targets are dependent, so cell counts must
not be interpreted as independent statistical replicates.

Use `--summary last` to read `results_last.json` if final-checkpoint evaluations
already exist. Use `--output-dir` to keep different threshold or checkpoint
analyses separate. The script reads stored outcomes and never retrains or changes
experiment files. This is post-hoc analysis of test outcomes. The current 8x8 grid
was selected using MMD distances to a single test target; fresh targets are needed
to test explanations discovered here.

Verification (from `mmd_proxy/`):

```bash
python -m unittest discover -s tests -p test_compare_proxy_failures.py
```
