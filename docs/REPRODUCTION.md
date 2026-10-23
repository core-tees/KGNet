# Numerical Reproduction

## Keep the Two Load Families Separate

The fixed manufactured problem in Figure 3/11 and Figures S2-S5 is `manufactured_solution` in `experiments/fixed/fixed_quadrature.py`: a boundary-vanishing factor times a baseline and three signed isotropic Gaussians. All grid sizes use the same parameters.

The multi-query experiments use the **frozen 50-load parameter files**, not a new sample drawn with count 50. The family is a boundary-vanishing factor times a positive baseline and five anisotropic Gaussians. A different number of random draws can change this set even at the same seed. `kgnet.load_family` reads the deposited parameters.

The historical fixed-load refinement curves also retain their **equal-area-disk self-cell value**. Later multi-query performance experiments use the exact square-cell self value, and the tight flower box uses the exact rectangular-cell mean. These are distinct diagonal quadrature conventions, not different FFT backends. `fixed-grid` sets `self_scheme='disk'`; the public API defaults to `'square'` for the performance cases. At square q1,K3,M32, using the disk convention gives 0.00165281645 as in Figure 3, whereas silently substituting the square convention gives about 0.00173743. Both use the merged-image single convolution. Keep this distinction when regenerating figures.

## Fits and References

- Bounding-box MFS-SVD/Arnoldi, double precision, `rcond=1e-12`, 2,000 boundary points.
- Training sources per occupied cell: `max(16, ceil(1024/q**2))`; validation: `max(4, ceil(256/q**2))`. Seed 2026 plus the original deterministic domain offset; held-out offset 7919.
- Frozen coefficients are never overwritten. Fresh fits and predictions go to a separate output directory.
- Point-source physical positions are deposited CSV files. Use the same positions across methods, not independently sampled cases.
- Main square/triangle point statistics: theta-function references. `kgnet_paper.references` is an independent implementation of the closed form, not a redistributed third-party reference file.
- Fixed single-source maps: the original 512-mode Fourier reference; per-source refit comparison: the original 1024-mode convention. These discrepancies are not silently called error against an exact infinite series.
- Raw image-trace numerical rank and MFS retained solver rank are distinct; the original fixed-map code retains both.
- The main point mask uses the **deposited physical cutoff 11.72** (the rounded value of `3*500/128`), independent of M. The corrector norm needs no source mask.
- Engine bracket fixed maps use FDM, not the later exploratory FEM branch; the fixed monitor selection is 500, heptagon 600. The reusable bracket benchmark has a separate, supplied fine/coarse reference pair; do not conflate these references.

## Useful Numerical Commands

All examples start at the repository root after editable installation. `--output` is optional except when resuming a training run; for resume, reuse the same output directory.

```powershell
# Frozen reusable models, no refit
python -m kgnet_paper run grid --domain circle --q 16 --K 3 --grids 64 128 256 --count 50
python -m kgnet_paper run points --domain triangle --q 16 --K 5 --M 128 --count 1000
python -m kgnet_paper run structural --domain circle --q 16 --K 3
python -m kgnet_paper run backend --domain square --q 1 --K 3 --M 32 --count 50
python -m kgnet_paper run dirichlet --domain circle --q 16 --K 3 --M 128

# Explicit refits; the large grid sequence can need substantial memory
python -m kgnet_paper run fixed-grid --domain square --q 1 --K 3 --grids 32 64 128 256 512 1024 2048 --allow-training
python -m kgnet_paper run fixed-map --domain triangle --allow-training
python -m kgnet_paper run solver --domain circle --q 1
python -m kgnet_paper run refit --domain circle --q 16 --K 3 --M 128 --count 1000 --allow-training
python -m kgnet_paper run ranks --domain square --q 1 --K 3
python -m kgnet_paper run compression --domain circle --q 16 --K 3 --allow-training

# Classical comparisons; eta/N_s are prescribed or selected only on tuning loads
python -m kgnet_paper run classical --domain circle --mode B1 --M 128 --Ns 32 --eta 4
python -m kgnet_paper run classical --domain square --mode M --M 128 --Ns 512 --eta 4
python -m kgnet_paper run classical --domain square --mode M+I --M 64 --Ns 256 --eta 4
python -m kgnet_paper run classical --domain circle --mode B2c --M 32 --eval-M 64
python -m kgnet_paper run classical --domain triangle --mode B2c --M 32 --eval-M 64

# Flower, selected accurate or cheap model; do not refit per coefficient field
python -m kgnet_paper run variable --domain flower --role accurate --field H1 --M 64
python -m kgnet_paper run variable --domain flower --role accurate --field H1 --M 128 --mode jcp-load --save-fields
python -m kgnet_paper run variable --domain flower --role accurate --field H1 --M 128 --mode jcp-point --save-fields
python -m kgnet_paper run variable --domain flower --role accurate --field H1 --M 128 --mode point
python -m kgnet_paper run variable --domain flower --role accurate --all --M 64
python -m kgnet_paper run variable-classical --domain flower --field H1 --M 64

# Same-device timing and 3D require the specified CUDA path
python -m kgnet_paper run benchmark --domain square --M 128
python -m kgnet_paper run profile --domain square --q 1 --K 3 --allow-training
python -m kgnet_paper run cube --grid3d 50 50 25 --mode both
```

The solver-selection recipe intentionally runs circle, square and triangle together, as in the retained source. `--q` limits q; K runs through 20. Fixed-map K runs through 10. Fixed-grid defaults are q=1,2,4,8,16 and K=1,3,5,7. Each CLI invocation uses a fresh interpreter, avoiding stale notebook globals and modified basis caches.

## Flower Model

The boundary is `r(theta)=0.8+0.15*cos(5*theta)`. Both selected models use the deposited tight box. Accurate: q=16,K=5 with certified pocket enrichment; cheap: q=8,K=5 without enrichment. The coefficient families and all random-feature seeds are defined in `experiments/flower/cp6/materials/cp6_definitions.py`.

The variable layer solves `(I+S0 V)v=S0(f/s)`, `u=v/s`, with `s=sqrt(a)` and `V=Delta(s)/s`. For a point load it solves for the regular corrector, with the exact rectangular cell mean in the source cell. GMRES: projected residual <=1e-8, restart 50, maximum 400. Acceptance additionally requires the true residual <=max(1e-6,5*rounding_floor), using the deposited `R3_thresholds.csv`.

Reference grids: 64 -> 960/check832, 128 ->1152/check896, 256 ->1280/check768. Evaluation cell centers coincide with reference centers; restriction, not interpolation. The standalone variable recipes recompute predictions and references. For the identical frozen tests they reuse only the deposited per-query reference-resolution metadata (not predictions or error values), explicitly labelled in the new CSV. Unmatched tests remain `unchecked_new_run`, not accepted as resolved by default. Keep raw errors separate from the `error >= 2*rho` reporting flag and the `resolution_proxy` marker.

The E3 mixed-triangle experiment from the revision work was not included as a passed result in this paper. It is not an advertised reproduction target.

For the matched flower classical rows, omitting `--Ns` and `--eta` loads the published selection: Ns=64, eta=0.5 for B1-V distributed loads and eta=1.0 for M-V point loads, at M64/128. Explicit overrides are new configurations, not the selected paper rows. Constant-coefficient B2c can be run with `classical --mode B2c`; `--M` sets its solve mesh and `--eval-M` sets the receiver grid (default128). It uses the recorded Shortley-Weller stencil and reused COLAMD sparse LU, **not** AMG. This naming distinction is retained from the final manuscript.

## Learned Baselines

```powershell
python -m kgnet_paper run neural-distributed --domain circle --method Geo-FNO --seed 20261009 --allow-training --output outputs/geofno_circle_s20261009
python -m kgnet_paper run neural-distributed --domain square --method FNO --seed 20261009 --allow-training --output outputs/fno_square_s20261009
python -m kgnet_paper run neural-point --domain circle --allow-training --output outputs/geofno_point_circle
python scripts/fetch_upstream.py --sun
python -m kgnet_paper run sun --domain circle --allow-training --output outputs/sun_original
python -m kgnet_paper run sun-evaluate --domain circle --M 64 --output outputs/sun_original
python -m kgnet_paper run neural-flower --domain flower --mode load --seed 20261015 --allow-training --output outputs/flower_geofno_load_s20261015
python -m kgnet_paper run neural-flower --domain flower --mode point --seed 20261015 --allow-training --output outputs/flower_geofno_point_s20261015
python -m kgnet_paper run neural-flower --domain flower --mode coefficient --seed 20261015 --allow-training --output outputs/flower_geofno_coefficient_s20261015
python -m kgnet_paper run sun-flower --domain flower --allow-training --output outputs/flower_sun
python -m kgnet_paper run sun-flower-evaluate --domain flower --M 64 --output outputs/flower_sun
```

Distributed Geo-FNO selected (width,modes): disc (32,16), square (32,20), triangle (64,16). Square plain FNO: (64,16). Repeat selected fits with seeds 20261009/10/11. Physical and latent grids are both 64, not a hidden 40x40 grid. The point Geo-FNO target stop is disabled; epoch limit 500, other stopping rules unchanged. Flower selected seeds: 20261015/21/22, load (32,16), point and coefficient-conditioned (32,12). Sun's original disc script runs the specified 30,000 epochs; its flower adaptation retains the stated Eq.43/44 loss. Resume files are local outputs and excluded from Git.

The frozen selected architectures reproduce the **reported configuration**, not the earlier architecture-selection search. All validation-sweep records and original search functions are retained for audit. Use the same seeds/validation rules before comparing a different architecture; never select on the 50/1000 test cases.

## Timing and Memory

The paper's A is a median of three independent cold-process setup/fit measurements, excluding interpreter import/CUDA context creation where documented. b is median of 20 synchronized host-to-host batch times after 3 warmups. Kernel/mapping preparation is offline; source-dependent scatter, RHS formation, inference/solve, and result transfer are online. Learned training-data generation is disclosed separately and included where stated. Exceptions (one full Sun training or the point Geo-FNO run) must stay exceptions, not fabricated three-fit medians.

`benchmark` measures online b and plan preparation with **frozen** coefficients: it does not invent a new A. `profile` executes three fresh worker interpreters and preserves phase costs and validation inclusion. The preflight stops when process visibility is insufficient or competing computations are detected; run from the selected VS Code kernel/terminal with proper host visibility, not by disabling the guard.

Large-grid memory guards and nonconvergence are outcomes. Never silently use a smaller grid, another precision, an analytic predictor, or a cheaper method in their place. Archived `.npy` timing arrays and original CSV remain the source for reproducing the manuscript's numerical cost tables. New timings should be reported as new measurements.
