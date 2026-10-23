# Manuscript and Supplement Map

This map targets `Zexuan_Xu_paper1_v3.pdf` and `Zexuan_Xu_paper1_supplementary.pdf` identified in `provenance/manuscripts.json`, not the older Section 4 numbering. Run commands are `python -m kgnet_paper run RECIPE ...`. Published data are under `data/published`; `scripts/archive_index.py` lists every deposited file and its columns. A diagram or mathematical definition is not a numerical experiment.

| Paper item | Fresh numerical recipe | Deposited evidence / note |
|---|---|---|
| Figures 1-2: construction and workflow | Core image-generation functions in `lgnn/core.py` | Conceptual drawings; no fabricated numerical recreation |
| Tables 1-2: scope/settings | Definitions and run protocol | Descriptive, not new fits |
| Figure 3: fixed square grid convergence | `fixed-grid --domain square --K 1 --allow-training`, then K=3 | `fixed/` and original source `fixed_quadrature.py`; single fixed MMS, not the 50-load family |
| Table 3: reciprocity and source-cell jumps | `structural` for circle(4,3),(16,3), triangle(4,5),(16,5), square(1,3),(16,3) | Frozen 2,000 pairs; source-face sets where q>1; no new random pairs |
| Table 4 and Figure 4: point loads | `points --domain ... --q ... --K ... --M 128 --count 1000` | `cp5/wp1b_pointload_L_theta.csv`; group/band records in `cp5/wp1b_bands_theta.csv` |
| Table 5: q dependence | `grid` (M256,50 loads) and `points` (M256,count200); q=1,2,4,8,16, K=3 disc/square, K=5 triangle | `revision/E1/T2.csv` and `E1b_*` per-source/load records; missing frozen q values require `--refit --allow-training` |
| Table 6: distributed learned comparisons | `neural-distributed`, `sun`, plus `grid` | `cp5/e1_geofno_selected.csv`, `e2_fno.csv`, `e3_sun_distributed.csv`, `wp2e.csv` |
| Table 7: learned point comparisons | `neural-point`, `sun` + retained Sun point evaluator; `points` for KGNet | `cp5/e3_sun_point_summary_EN.csv`, `cp4/wp1b_geofno_pointsource.csv`, theta rescoring in `cp5/` |
| Figure 5: learned accuracy/cost | Replot deposited Tables 6-7 | Do not infer training time from a test-only inference run |
| Table 8: KGNet grid, cost, storage | `grid`, `benchmark`, selected cold fitting functions | `cp3/wp2c.csv`, `cp4/wp2d.csv`, `revision/E1/T2.csv`; new timing != archived timing |
| Table 9: coefficient families | `experiments/flower/cp6/materials/cp6_definitions.py` | Definition/seeds, no training |
| Tables 10-11: flower H1/all 30 fields | `variable`, `neural-flower`, `sun-flower` | Latest `cp6/` amended per-load/per-source CSV plus neural summaries in `cp6/` |
| Figures 6-7,12: flower fields/coefficient families/convergence/cost | `variable --save-fields` and supplied field inputs; use archived arrays for paper layout | `cp6/F8_panels.npz`, `cp6/` amended tables. `variable` emits fresh error records; legacy F8 plotting code remains in flower sources |
| Figure 8: both 3D cube cases | `cube --grid3d 50 50 25 --mode both` | `revision/E4/`; analytic reference for both cases; no new MOOSE requirement |
| Table 12: trace compression sensitivity | `compression --domain ... --q ... --K ... --allow-training` | `revision/E0/T0b.csv`, pooled residuals, cold audit; half/baseline/double |
| Table 13: merged/per-cell equivalence | `backend` (M32); `benchmark` and retained oracle timing functions | Retained `experiments/parity_oracle` is an actual separate evaluator; archived fixed/CP data contain the prior comparison |
| Figures 9-10: fixed-source solver and rank maps | `solver`, `fixed-map` | `fixed/`, original solver/map source retained; numerical rank in raw trace basis |
| Figure 11: fixed distributed grid refinement | `fixed-grid --domain circle --K 3`, triangle K5, heptagon K5, each with `--allow-training` | `fixed/`; one MMS per domain |
| Table 14: matched classical comparisons | `classical --mode B1/M/M+I`, `variable-classical`; B2c retained source | `cp5/matched_distributed_costs_v2.csv`, `matched_point_costs_v2.csv`, `cp6/e10_table8_rows.csv` |
| Nonzero Dirichlet paragraph | `dirichlet --domain circle --q 4 --K 3`, then q16 | `boundary/boundary_repair_summary.csv`; separate source-derivative route from the successful harmonic-lift route |

## Online Resource 1

| Supplement item | Recipe / source | Evidence |
|---|---|---|
| Figure S1: triangle/heptagon/bracket fixed-source rank/error maps | `fixed-map`; q=1,2,4,6,8,10,12,14,16, K=1..10 | `fixed/`; engine bracket FDM setting explicitly restored |
| Figures S2-S5: fixed-load refinement | `fixed-grid` with domain/K in the caption | `fixed/`; disc K1/5/7, triangle K1/3/7, heptagon K1/3/7, square K5/7 |
| Figure S6: polygon FDM monitor | `fd-monitor --domain heptagon`, then engine_bracket | Original monitor/audit code and `fixed/` CSV; M100..1000, selected600/500 |
| Figures S7-S9: solver comparisons | `solver`, q=1/2/4, K=1..20 | Same six solver labels; conditions have method-specific definitions |
| Table S1 and Figure S10: raw single/stacked rank and spectra | `ranks` | `revision/E0/T0a.csv`, `rank_summary.csv`, `spectra/` CSV/NPZ |
| Table S2 and Figure S11: shared vs per-source refit | `refit --allow-training` | `revision/E1/T1.csv` and per-source tables; Fourier1024 refit reference retained |
| Table S3: offline phase profile | `profile --allow-training` | `revision/E2/E2c_phases.csv`; three cold processes, M128, profiling overhead included |
| Table S4: all coefficient fields | `variable --all --M 64`, M128; selected H4 fields at M256 | `cp6/e2_kgnetv_loads.csv` and amended per-load records |
| Table S5: source distance bands | `variable --mode point ...` on the listed fields | `cp6/e3_bands.csv`, amended per-source records |

## Selection and Audit Boundaries

The archive contains full-precision sweep tables as well as paper-selected rows. A CSV filename inherited from a checkpoint (for example `e10_table8_rows`) is **not** the final paper table number. Use this map and the PDF caption together. Historical failures and reference-limited values are not silently relabelled as successes.

Large neural training and CUDA-only flower/3D/profile recipes are provided but were **not all rerun during release assembly**. See `provenance/VERIFICATION.md` for the actual tests. Sun evaluation after training uses the original retained evaluator and its online tiled summation, not an invented N-by-N cached Green matrix.
