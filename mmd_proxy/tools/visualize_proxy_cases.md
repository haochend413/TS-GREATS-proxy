# Simple train / validation / test curves for proxy cases

From `TS-GREATS-proxy/`:

```bash
python mmd_proxy/tools/visualize_proxy_cases.py \
  --results-root results/grid_8x8_proxy \
  --models cats dlinear --seeds 0 --n-good 3 --n-bad 3
```

Each case is a single figure with three plain line plots: train, validation,
and test. The heading identifies the model, proxy, and difference from GREATS.
There are no heatmaps or arbitrary example windows.

The script reconstructs the saved experiment through its actual Config/Bundle
loader. Each curve includes only time points covered by its dataset's windows,
in the scaled units the model receives. Overlapping points are drawn once;
excluded gaps remain disconnected. The horizontal axis is original time order,
relative to the first used point in each split. Every panel identifies the
source and the actual number of windows.

The training curve comes from the budgeted candidate corpus (4,536 windows in
the 8x8 configuration), before arm-specific selection. Budget sampling is spread
across time, so it is not generally a single contiguous prefix. Validation/test
use their full configured evaluation datasets; the training budget does not cap
them. No extra display cap or new data cap is imposed. This view does not replay
GREATS' dynamic choices, arm-specific subsets, shuffling, or optimizer batches.

For each proxy/model, cases are ranked by the absolute difference of mean
percentage gains over random relative to GREATS. "Closest" is relative rank;
large disagreement can include a proxy outperforming GREATS. All four arms use
common seeds. Near-zero cases are excluded unless `--include-near-zero` is set.

Output: `results/grid_8x8_proxy/_sweep/visual_cases/index.html`, with PNGs in
`<model>/<proxy>/`, a `cases.csv` ranking, and `manifest.json` recording exact
covered source spans and reconstructed dataset metadata. `missing.csv` lists
incomplete comparisons. Use `--output-dir` to keep runs separate; selected
filenames are replaced on rerun.

To relocate CSVs, pass `--data-path /absolute/path/to/local_data`. The script
uses `compare_proxy_failures.py` beside it and the normal experiment packages,
including torch, numpy, scipy, matplotlib, pandas, and scikit-learn. It loads
data without loading models or retraining. This is post-hoc test-outcome
analysis; one seed cannot establish stability.

Verification:

```bash
python -m unittest discover -s mmd_proxy/tests -p test_visualize_proxy_cases.py
```
