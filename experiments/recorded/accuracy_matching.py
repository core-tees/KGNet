"""Reproduce accuracy-matched selections from the complete archived CSV pool."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

PROTOCOL = "review-v7-kgnet-20261007"


def valid(frame):
    frame = frame.copy()
    for key in ("A_s", "b_s", "b_median_s", "E_mean", "storage_MiB", "q", "K", "N_s", "eta"):
        if key not in frame:
            frame[key] = np.nan
        frame[key] = pd.to_numeric(frame[key], errors="coerce")
    frame.b_s = frame.b_s.combine_first(frame.b_median_s)
    return frame[np.isfinite(frame.A_s) & np.isfinite(frame.b_s)]


def select(target, pool, error_columns):
    reaches = pool.copy()
    for key in error_columns:
        reaches = reaches[pd.to_numeric(reaches[key], errors="coerce") <= float(target[key])]
    dominating = reaches[(reaches.A_s <= target.A_s) & (reaches.b_s <= target.b_s)]
    columns = [k for k in ("method", "domain", "M", "q", "K", "N_s", "eta", "device", "A_s", "b_s", "pool_sources") if k in dominating]
    def serial(rows):
        return [{k: None if pd.isna(v) else v for k, v in row.items()} for row in rows[columns].to_dict("records")]
    record = dict(protocol=PROTOCOL, dominating_configs=json.dumps(serial(dominating), allow_nan=False),
                  status="dominated" if len(dominating) else "matched_not_dominated" if len(reaches) else "no_configuration_reaches",
                  reached_configs=len(reaches), cost_selection_N_query=1000,
                  finer_configuration_run=bool(len(pool) and pd.to_numeric(pool.M, errors="coerce").max() > target.M),
                  pool_sources=";".join(sorted(set(pool.pool_sources.astype(str)))))
    if len(reaches):
        row = reaches.loc[(reaches.A_s + 1000 * reaches.b_s).idxmin()]
        for key, value in row.items():
            if key in ("method", "domain", "M", "q", "K", "N_s", "eta", "device", "A_s", "b_s", "storage_MiB") or key in error_columns:
                record["comparator_" + key] = value
        record.update(comparator_total_s=float(row.A_s+1000*row.b_s), target_total_s=float(target.A_s+1000*target.b_s))
    return record


def match_distributed(path):
    pool = []
    for label, name in (("cp2", "wp2b.csv"), ("cp3", "wp2c.csv"), ("cp4", "wp2d.csv")):
        frame = pd.read_csv(path / "inputs" / label / name, low_memory=False)
        frame["pool_sources"] = label + "/" + name
        pool.append(frame)
    frame = pd.read_csv(path / "wp2e.csv", low_memory=False)
    frame["pool_sources"] = "cp5/wp2e.csv"
    pool.append(frame)
    all_rows = valid(pd.concat(pool, ignore_index=True))
    all_rows["method"] = all_rows.method.replace({"B1 FFT+MFS": "B1", "B2 SW-LU": "B2"})
    classical = all_rows[all_rows.method.isin(("B1", "B2"))].copy()
    # Both earlier tables and E5 carry locked eta. Unlocked sweeps never enter.
    locked = pd.to_numeric(classical.get("eta_locked_on_tune", pd.Series(np.nan, index=classical.index)), errors="coerce")
    classical = classical[(classical.method == "B2") | np.isclose(classical.eta, locked, equal_nan=False)]
    key = ["domain", "method", "M", "N_s", "eta"]
    classical["priority"] = classical.pool_sources.str.startswith("cp5").astype(int) * 2 + classical.pool_sources.str.startswith("cp4").astype(int)
    classical = classical.sort_values("priority").drop_duplicates(key, keep="last").reset_index(drop=True)
    targets = all_rows[all_rows.method == "LGNN"].copy()
    targets = targets[targets.pool_sources.str.startswith(("cp3", "cp4"))]
    rows = []
    for _, target in targets.iterrows():
        candidates = classical[classical.domain == target.domain].copy().reset_index(drop=True)
        record = dict(domain=target.domain, target_q=target.q, target_K=target.K, target_M=target.M,
                      target_backend=target.get("backend"), target_E_mean=target.E_mean, target_A_s=target.A_s,
                      target_b_s=target.b_s, target_origin=target.pool_sources, error_reference="series")
        record.update(select(target, candidates, ("E_mean",)))
        rows.append(record)
    all_rows.to_csv(path / "matching_distributed_input.csv", index=False)
    classical.to_csv(path / "matching_distributed_eligible_pool.csv", index=False)
    pd.DataFrame(rows).to_csv(path / "matched_distributed_costs_v2.csv", index=False)


def match_point(path):
    from comparison_experiments import normalized
    timings = []
    for label in ("cp2", "cp3", "cp4"):
        frame = normalized(pd.read_csv(path / "inputs" / label / "wp1b_timings.csv", low_memory=False))
        if label == "cp2":
            # CP2 point timings were measured only at the M128 receivers.
            frame["M"] = frame.M.fillna(128)
            frame["evaluation_grid_M"] = frame.evaluation_grid_M.fillna(128)
        frame["storage_MiB"] = frame.get("storage_MiB", pd.Series(np.nan, index=frame.index)).combine_first(frame.persistent_mib)
        frame["pool_sources"] = label + "/wp1b_timings.csv"
        timings.append(frame)
    frame = normalized(pd.read_csv(path / "wp1b_timings_theta.csv", low_memory=False))
    frame["pool_sources"] = "cp5/wp1b_timings_theta.csv"
    timings.append(frame)
    extra_file = path / "matching_missing_point_timings.csv"
    if extra_file.exists():
        frame = normalized(pd.read_csv(extra_file, low_memory=False))
        frame["pool_sources"] = "cp5/matching_missing_point_timings.csv"
        timings.append(frame)
    timings = valid(pd.concat(timings, ignore_index=True))
    locks = {}
    for method, file in (("M", "tuning_M.csv"), ("M+I", "tuning_MI.csv")):
        frame = pd.read_csv(path / "inputs/cp2" / file)
        for row in frame[frame.selected.astype(str).str.lower().eq("true")].itertuples(index=False):
            for receiver in (64, 128):
                locks[(row.domain, method, int(row.N_s), receiver)] = float(row.eta)
    for file in (path / "chunks").glob("MI_Ns*_lock.json"):
        count = int(file.stem.split("Ns")[1].split("_")[0])
        locks[("square", "M+I", count, 64)] = json.loads(file.read_text())["eta"]
    catalogue = []
    fields_cache, audit = {}, []
    for _, timed in timings.iterrows():
        suffix = "MI" if timed.method == "M+I" else timed.method
        if timed.domain in ("square", "triangle"):
            file = path / f"wp1b_pointload_{suffix}_theta.csv"
            score, reference = "err_corrector_theta", "theta"
        else:
            file = path / "inputs/cp4" / f"wp1b_pointload_{suffix}.csv"
            score, reference = "err_corrector", "series"
        if not file.exists():
            continue
        if file not in fields_cache:
            fields_cache[file] = normalized(pd.read_csv(file, low_memory=False), timed.method)
        fields = fields_cache[file]
        fields = fields[fields.domain == timed.domain]
        for key in ("q", "K", "N_s", "eta", "M", "evaluation_grid_M", "backend"):
            value = timed.get(key)
            if pd.notna(value):
                subset = fields[fields[key].eq(value)]
                if key == "backend" and not len(subset) and timed.get("error_backend_origin") == "accepted_original":
                    subset = fields[fields[key].isna()]
                fields = subset
            elif key == "backend":
                fields = fields[fields[key].isna()]
        expected_count = 200 if timed.domain == "bracket" else 1000
        if len(fields) != expected_count:
            audit.append(dict(**timed.to_dict(), reason="Score layout/source count mismatch", observed_samples=len(fields), expected_samples=expected_count))
            continue
        values = pd.to_numeric(fields[score], errors="coerce")
        if not values.notna().all():
            continue
        record = timed.to_dict()
        record.update(protocol=PROTOCOL, samples=len(values), corrector_median=float(values.median()), corrector_p95=float(values.quantile(.95)), error_reference=reference,
                      locked_eta=locks.get((timed.domain, timed.method, int(timed.N_s), int(timed.evaluation_grid_M))) if pd.notna(timed.N_s) else np.nan)
        catalogue.append(record)
    all_rows = pd.DataFrame(catalogue)
    all_rows.to_csv(path / "matching_point_input.csv", index=False)
    classical = all_rows[all_rows.method.isin(("M", "M+I", "B2c", "B2d"))].copy()
    classical = classical[classical.method.isin(("B2c", "B2d")) | np.isclose(classical.eta, pd.to_numeric(classical.locked_eta, errors="coerce"))]
    classical["priority"] = classical.pool_sources.str.startswith("cp5").astype(int)*3 + classical.pool_sources.str.startswith("cp4").astype(int)*2 + classical.pool_sources.str.startswith("cp3").astype(int)
    classical = classical.sort_values("priority").drop_duplicates(["domain", "method", "N_s", "eta", "M", "evaluation_grid_M"], keep="last").reset_index(drop=True)
    result = []
    for _, target in all_rows[all_rows.method == "L"].iterrows():
        pool = classical[(classical.domain == target.domain) & (classical.evaluation_grid_M == target.evaluation_grid_M)].copy().reset_index(drop=True)
        record = dict(domain=target.domain, target_q=target.q, target_K=target.K, evaluation_grid_M=target.evaluation_grid_M,
                      target_backend=target.get("backend"), target_median=target.corrector_median, target_p95=target.corrector_p95,
                      target_A_s=target.A_s, target_b_s=target.b_s, target_origin=target.pool_sources, error_reference=target.error_reference)
        record.update(select(target, pool, ("corrector_median", "corrector_p95")))
        result.append(record)
    classical.to_csv(path / "matching_point_eligible_pool.csv", index=False)
    pd.DataFrame(audit).to_csv(path / "matching_point_score_audit.csv", index=False)
    pd.DataFrame(result).to_csv(path / "matched_point_costs_v2.csv", index=False)


def complete_point_timing_coverage(path):
    """Retain every original 1000-source target without borrowing FFT costs."""
    import comparison_experiments as cp5
    from benchmark_experiments import POINT_ORIGINAL
    source = pd.read_csv(path / "inputs/cp4/wp1b_pointload_L.csv", low_memory=False)
    timings = cp5.normalized(pd.read_csv(path / "inputs/cp4/wp1b_timings.csv", low_memory=False))
    output = path / "matching_missing_point_timings.csv"
    measured = pd.read_csv(output).to_dict("records") if output.exists() else []
    for (name, q, K, M), values in source.groupby(["domain", "q", "K", "M"]):
        if name not in ("circle", "square", "triangle"):
            continue
        old = timings[(timings.method == "L") & (timings.domain == name) & (timings.q == q) & (timings.K == K) & (timings.evaluation_grid_M == M)]
        if len(old) or any(row["domain"] == name and row["q"] == q and row["K"] == K and row["M"] == M for row in measured):
            continue
        spec = dict(stage="G3", method="L", domain=name, q=int(q), K=int(K), M=int(M), evaluation_grid_M=int(M), backend=POINT_ORIGINAL)
        destination = path / "chunks" / f"matching_point_{name}_q{int(q)}_K{int(K)}_M{int(M)}.json"
        if not destination.exists():
            print("[CP5 matching: missing original point timing]", spec, flush=True)
            cp5.c4.run_child(path, "case", spec, destination)
        row = cp5.read(destination)
        row.update(protocol=PROTOCOL, error_backend_origin="accepted_original", measurement_origin="CP5 independently retimed original point evaluator")
        measured.append(row)
        pd.DataFrame(measured).to_csv(output, index=False)


def match_all(path):
    path = Path(path)
    complete_point_timing_coverage(path)
    match_distributed(path)
    match_point(path)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    match_all(parser.parse_args().directory)
