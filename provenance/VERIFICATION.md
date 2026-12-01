# Release Verification Scope

## Analytic-label data verification (2026-11-17)

The constant-coefficient target generators were checked on all seven reported
dataset/domain/grid combinations. Their input/target SHA-256 values match the
accepted analytic-label fit records exactly. Comparison tables and figure data
are copied from completed runs. No full neural training or production timing
was repeated for this refresh. The smoke results below are from the original
assembly of 2026-10-22, with out-of-scope cases omitted here.

## Passed

- Fourteen automated tests: source/data hashes and syntax, notebook syntax, fixed physical source positions, selected flower coefficient metadata, frozen load construction, historical fixed-refinement self-cell convention, theta symmetry/boundary identities, vectorized point evaluation against the scalar callable, merged FFT numerical smoke, standalone runtime/revision loading, and a batched GMRES linear-system test.
- Independent CPU solver-selection smoke: three domains, q=1,K=1, all six solvers, 18 rows. This is not the full K<=20 GPU sweep.
- Fresh square q=1,K=3, M64, all 50 frozen loads: mean relative error **0.0008442452635610405**, consistent with the paper's rounded **8.4e-4**.
- The historical single fixed-MMS refinement at square q1,K3,M32 gives **0.00165281645** with its original equal-area-disk self-cell rule. The multi-query square-cell diagonal must not be silently substituted into that figure.
- Fresh square q=1,K=3, M128, the first eight frozen sources: maximum absolute difference of corrector-error values from the archived theta-rescored rows **2.43e-17**.
- Separate merged and historical per-cell/parity implementations were actually evaluated, not compared to an alias of the same function. A small M16, one-load check gave relative difference **7.00e-14**.
- Nonzero Dirichlet CPU smoke: analytic image-derivative route and independent boundary-only Poisson lift execute separately; the lift alone agreed with its reference to about **1.6e-16** in that small check. No claim that the learned source derivative is thereby accurate.
- A raw/stacked square rank study executed and saved separately from solver retained rank.

All of the above numerical smoke runs used CPU with CUDA hidden to avoid competing with the user's GPU jobs. No CPU time was substituted into a published GPU cost table.

## Not Rerun During Assembly

- All 30 flower coefficient fields and the full source-band/reference-resolution studies.
- Full 3D CUDA solves and GPU memory refinements.
- Every high-q/high-K fit, all K<=20 solver curves, and the complete fixed-source heatmaps.
- Full neural architecture sweeps, three-seed long fits, and the 30,000-epoch Sun trainings.
- All formal GPU cold-process and online timing repetitions.

These recipes and the accepted measurements are supplied. Passing integrity/smoke tests is not equivalent to independently re-running every paper table. Neural results can vary with GPU/software/nondeterministic kernels; timing is device- and system-dependent.

## Release Audit

`source_manifest.json` records the origin and current hashes of the source and data files. `release_manifest.json` inventories the distribution, excluding itself and generated outputs. The public copy uses descriptive module names and omits private workstation paths. Original source hashes and recorded numerical values are retained. `.gitattributes` disables newline conversion so the deposited byte hashes survive a Git checkout on another OS. These hashes validate file identity, not scientific correctness.
