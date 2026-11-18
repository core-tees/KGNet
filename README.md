# 2026-KGNet-Paper
Code for Xu and Younis (2026a)

## Reproduction Package

Companion to **KGNet: a kaleidoscopic Green's network for elliptic problems on fixed domains**, including Online Resource 1. The source PDFs are identified by SHA-256 in `provenance/manuscripts.json`; they are not redistributed.

## What Is Included

- The KGNet numerical core, bounding-box MFS-SVD/Arnoldi fit, point evaluation, and merged-image single-convolution evaluation.
- Frozen KGNet coefficients, the exact physical test-source positions, and manufactured-load parameters.
- Constant-coefficient, variable-coefficient flower, cube, and supplementary study recipes from the current manuscript.
- Analytic-label Geo-FNO/FNO for the constant-coefficient comparisons; the published Shortley-Weller labels for the flower benchmarks.
- Accepted numerical CSV/NPZ data and raw timing arrays, separated from new computations.
- Notebook entry points with explicit run switches. No expensive fit starts merely by importing a module.

## Quick Start

Use a **source checkout and editable installation**. A standalone wheel does not include the numerical data directories.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-recorded.txt
python -m pip install -e . --no-deps
python -m kgnet_paper doctor
python -m kgnet_paper verify
python -m unittest discover -s tests -v
```

The recorded environment was Python 3.13, PyTorch 2.8/CUDA 12.6, an RTX 3070 Laptop GPU (8 GiB), Ryzen 7 5800H, eight CPU threads, TF32 off. CPU numerical smoke tests are supported for the constant-coefficient core; CPU times must not replace the paper's GPU timings.

Open `notebooks/00_Quickstart.ipynb` in VS Code and select this environment. An example fresh computation, without training:

```powershell
python -m kgnet_paper run grid --domain square --M 64 --count 50
python -m kgnet_paper run points --domain square --q 1 --K 3 --M 128 --count 1000
```

## Reproduction Levels

1. **Archive audit / replot:** read deposited measurements; do not describe these as new experiments.
2. **Frozen-model numerical reproduction:** compute new predictions from supplied coefficients and fixed test inputs.
3. **Refitting and long training:** explicitly enabled with `--allow-training`. Neural training can take hours or days. Selected learned-network weights are not included in this small source release; their training code and accepted measurements are included.
4. **Timing reproduction:** requires an idle GPU, host preflight, the stated synchronization/repeat protocol, and fresh processes for cold offline costs. Times are hardware-dependent, not exact numerical invariants.

`provenance/VERIFICATION.md` states what was actually tested while assembling this release. It does **not** claim every large experiment was rerun.

## Guide

- [Paper-to-code map](docs/PAPER_MAP.md)
- [Numerical protocol and run instructions](docs/REPRODUCTION.md)
- [GitHub upload guide, Chinese](docs/GITHUB_UPLOAD_ZH.md)
- [Third-party provenance and licenses](THIRD_PARTY_NOTICES.md)

The public API is `kgnet`. `lgnn` and `experiments/recorded` retain historical identifiers for provenance; launch published experiments through `kgnet_paper` or the notebooks, not their old workstation-specific administrative `main` functions.

The superseded constant-coefficient FD training runs and classical comparison experiments are not part of this release. The flower FD recipe and polygon reference solvers are still required by the paper; they are not deprecated.
