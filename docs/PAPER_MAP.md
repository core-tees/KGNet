# Manuscript and Supplement Map

Run recipes with `python -m kgnet_paper run RECIPE ...`. Archive paths are relative to `data/published`. Figure and table numbers follow the current manuscript and Online Resource 1; archived filenames are unchanged.

| Manuscript item | Recipe or source | Archive or note |
|---|---|---|
| Table 1: properties of learned methods | Manuscript literature comparison | No numerical run |
| Figures 1-3: KGNet workflow and image lattice | `lgnn/core.py` | Schematics |
| Table 2 and Figure 4: shared point-load errors | `points --domain ... --q ... --K ... --M 128 --count 1000` | `cp5/wp1b_pointload_L_theta.csv` and `cp5/wp1b_bands_theta.csv` |
| Table 3: accuracy versus q | `grid` (50 loads) and `points` (200 sources), M=256 | `revision/E1/T2.csv`; q=1,2,4,8,16; K=3 for disc/square, K=5 for triangle. Missing fits require `--refit --allow-training`. |
| Figure 5: square grid convergence | `fixed-grid --domain square --K 1 --allow-training`, then K=3 | `fixed/grid_refinement_square.csv`; one manufactured load |
| Section 4.2.4: nonzero Dirichlet data | `dirichlet --domain circle --q 4 --K 3`, then q=16 | `boundary/boundary_repair_summary.csv`; source-derivative and harmonic-lift results |
| Table 4: reciprocity and source-cell jumps | `structural` | Frozen 2,000 pairs and source-face sets under `structural/` |
| Table 5: KGNet accuracy and cost | `grid` for errors, `benchmark` for online time | `cp3/wp2c.csv` and `revision/E1/T2.csv`; use the archived records for offline fit times. |
| Table 6: learned point-load comparisons | `neural-point`, `sun`, `sun-evaluate`, `points` | `analytic_labels/A_paper_summary.csv` and `cp5/e3_sun_point_summary_EN.csv` |
| Table 7: learned distributed-load comparisons | `neural-distributed`, `sun`, `sun-evaluate`, `grid` | `analytic_labels/A_paper_summary.csv` and `cp5/e3_sun_distributed.csv` |
| Figure 6: learned accuracy and cost | Replot the archived data | `analytic_labels/Fig5_replacement_plot_data.csv` |
| Figure 7: auxiliary images in the flower box | `lgnn/core.py` | Geometry illustration; exterior layers are not shown. |
| Table 8 and Figure 14: flower coefficient families and example fields | `experiments/flower/cp6/materials/cp6_definitions.py` | Coefficient definitions and seeds |
| Figure 8 and Table 10: reuse across flower coefficients | `variable --domain flower --all --M 64` and `neural-flower --mode coefficient` | Plot inputs in `cp6/F9_plot.csv`; evaluation records in `cp6/e2_kgnetv_loads.csv` and `cp6/e7_geofno_a_byfield_byseed.csv` |
| Table 9: H1 point and distributed loads | `variable`, `neural-flower`, `sun-flower`, `sun-flower-evaluate` | H1 records at M=64 under `cp6/` |
| Figure 9: H1 solution and error fields | `variable` with H1, M=128, `--save-fields` and `--mode jcp-load` or `jcp-point` | `cp6/F8_panels.npz` |
| Figure 10: mixed and Dirichlet cube cases | `cube --grid3d 50 50 25 --mode both` | `revision/E4/`; both references are analytic. |
| Table 11: trace-basis size | `compression --domain ... --q ... --K ... --allow-training` | `revision/E0/T0b.csv`; half, baseline, and double basis |
| Table 12: merged and per-cell evaluation | `backend` for equivalence, `benchmark` for online time | `fixed/backend_equivalence.csv`; per-cell evaluator in `experiments/parity_oracle` |
| Figure 11: disc solver comparison | `solver --q 1` and `solver --q 4` | K=1 to 20; use the disc rows. |
| Figure 12: disc and square lattice-parameter maps | `fixed-map --domain circle --allow-training` and the square counterpart | `fixed/fixed_source_rank_error_all.csv` |
| Figure 13: disc, triangle, and heptagon grid convergence | `fixed-grid --allow-training` with disc K=3, triangle and heptagon K=5 | `fixed/grid_refinement_all.csv`; one manufactured load per domain |

## Online Resource 1

| Supplement item | Recipe / source | Evidence |
|---|---|---|
| Figure S1: triangle, heptagon, and bracket lattice maps | `fixed-map --allow-training` | `fixed/fixed_source_rank_error_all.csv`; heptagon and bracket use finite-difference references. |
| Figures S2-S5: fixed-load grid refinement | `fixed-grid --allow-training` | `fixed/grid_refinement_all.csv`; disc K=1,5,7; triangle and heptagon K=1,3,7; square K=5,7 |
| Figure S6: finite-difference monitor | `fd-monitor --domain heptagon`, then `engine_bracket` | `fixed/monitor_reference_audit.csv`; retained grids M=600 and 500, respectively |
| Figures S7-S9: solver comparisons | `solver` for q=1,2,4 and K=1 to 20 | Disc at q=2, square, and triangle, respectively |
| Table S1 and Figure S10: single-source and stacked ranks and spectra | `ranks` | `revision/E0/T0a.csv`, `revision/E0/rank_summary.csv`, and `revision/E0/spectra/` |
| Table S2 and Figure S11: shared and per-source fits | `refit --allow-training` | `revision/E1/T1.csv` and per-source records; 1024-term Fourier reference for square and triangle |
| Table S3: offline time by stage | `profile --allow-training` | `revision/E2/E2c_phases.csv`; three cold processes, M=128 |
| Table S4: all 30 coefficient fields | `variable --all --M 64` and M=128; selected H4 fields at M=256; `neural-flower --mode coefficient` | `cp6/e2_kgnetv_loads.csv` and `cp6/e7_geofno_a_byfield_byseed.csv` |
| Table S5: point-source errors by distance band | `variable --mode point --M 128` for the listed flower fields | `cp6/e3_bands.csv` and `cp6/e3_kgnetv_sources_persource.csv` |

See [reproduction notes](REPRODUCTION.md) for full commands and [verification scope](../provenance/VERIFICATION.md) for the runs checked during release assembly.
