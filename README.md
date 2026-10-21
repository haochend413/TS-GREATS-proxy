# TSF-DS-Proxy

This folder is the independent workspace for MMD, Wasserstein, and GREATS data
selection experiments. Run the experiment CLI from this directory. The root
`proxy.py` launcher uses the copied `mmd_proxy/` code and resolves its configs
consistently, regardless of the shell's starting directory.

```
TSF-DS-Proxy/
  proxy.py               experiment launcher
  requirements.txt       Python dependencies for the experiment
  mmd_proxy/             selectors, training, tests, configs, analysis tools
  demos/local_data/      local CSV datasets
  demos/<model>/         optional demo model implementations
  results/               generated experiments (created on first run)
```

Create an environment once:

```bash
cd /path/to/TSF-DS-Proxy
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The included smoke comparison uses `dlinear`, ETTh1 and ETTh2. It runs the
random, GREATS, MMD, and both Wasserstein arms:

```bash
.venv/bin/python proxy.py all --config configs/smoke_wasserstein.json --states init 1
.venv/bin/python proxy.py status --config configs/smoke_wasserstein.json
```

For a larger cross-domain comparison:

```bash
.venv/bin/python proxy.py all --config configs/cross_domain.json \
  --set selection.arms='["random","greats","mmd_val","wasserstein_val","wasserstein_batch"]'
```

The `all` command runs `gap`, `subset`, `train`, `probe`, and `report`. For a
staged run, use those stage names one at a time with the same config. Use
`--out_dir /path/to/other/results` to put a study elsewhere. By default,
outputs go under `results/<experiment>/<model>/`; model-independent `gap.json`
and `subsets.json` sit at `results/<experiment>/`. Choose a separate output root
when changing the experimental protocol or selector settings.

Configs use `data.path: "../demos/local_data"` relative to `mmd_proxy/`; the
loader resolves that path from the project location, so running from another
working directory reads the same CSVs. To use another dataset, place its CSV
in `demos/local_data/` and name it in the config, or set `data.path` to an
absolute directory.

The built-in `cats` and `dlinear` models need only `mmd_proxy/` code. Other
backbones such as LSINet, MLF, PDF, SEMixer, and TimeXer load their implementations
from the matching `demos/<model>/` directory. The `paper/` folder is reference
material and is not read by the experiment CLI.

For diagnostic scripts, run from `mmd_proxy/` so their relative config and
output paths match their documented examples:

```bash
cd mmd_proxy
../.venv/bin/python tools/plot_gap_grid.py --config configs/grid_5x5.json
```

See [mmd_proxy/README.md](mmd_proxy/README.md) for the full experiment design,
stage options, grid sweeps, and diagnostic tools.
