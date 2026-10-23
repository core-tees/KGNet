"""Checkpoint 3: frozen-weight merged-FFT retiming and paired backend audit.

All numerical workers are independent Python processes. Accepted CP2/WP1 rows
are copied, never recomputed or overwritten. No Geo-FNO training is performed.
"""
from __future__ import annotations

import os
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "8"
os.environ.setdefault("MPLBACKEND", "Agg")
import argparse
import hashlib
import json
import math
import platform
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import paper1_checkpoint2 as cp

ROOT = Path(__file__).resolve().parent
CP2 = ROOT / "paper1_checkpoint2_results" / "run_20261002"
PACKAGE = ROOT / "paper1_data_20261003"
REQUIREMENTS = Path("D:/博士/research/Article/Lattice Green's NN/Drafts/2026-10-02/paper1/checkpoint3_for_zexuan/checkpoint3_for_zexuan")
PROTOCOL = "review-v5-paper1-20261005"
MERGED = "all-images-merged-v1"
PARITY = "four-parity-CP1"
LATEST = ROOT / "paper1_checkpoint3_latest.json"


def dump(path, value):
    cp.write_json(path, value)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stamp():
    return datetime.now().isoformat(timespec="seconds")


def label(spec):
    return f"{spec['domain']}_q{int(spec['q'])}_K{int(spec['K'])}_M{int(spec['M'])}"


def code(directory):
    return Path(directory) / "paper1_checkpoint3.py"


def new_run(directory=None):
    directory = Path(directory or ROOT / "paper1_checkpoint3_results" / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "config.json").exists():
        return directory
    for folder in ("inputs/requirements", "inputs/cp1", "inputs/accepted", "models", "cold", "timings", "chunks", "logs", "references", "figures", "four_parity_oracle", "reports"):
        (directory / folder).mkdir(parents=True, exist_ok=True)
    for path in REQUIREMENTS.iterdir():
        if path.is_file():
            shutil.copy2(path, directory / "inputs/requirements" / path.name)
    original = Path(cp.config(CP2)["cp1"])
    for path in original.glob("*.csv"):
        if path.name.startswith(("wp2", "wp1_timings", "wp1_kelvin", "offline_worker")):
            shutil.copy2(path, directory / "inputs/cp1" / path.name)
    for path in original.glob("loads_*.json"):
        shutil.copy2(path, directory / "inputs/cp1" / path.name)
    shutil.copy2(PACKAGE / "data/current/WP2/wp2_versioned.csv", directory / "inputs/accepted/wp2_versioned.csv")
    for name in ("wp1_lgnn_merged_fft.csv", "lgnn_records.json"):
        shutil.copy2(PACKAGE / "updates" / name, directory / "inputs/accepted" / name)
    shutil.copy2(CP2 / "wp2b.csv", directory / "inputs/accepted/wp2b.csv")
    shutil.copy2(CP2 / "runtime_cells.json", directory / "runtime_cells.json")
    shutil.copy2(CP2 / "four_parity_oracle/runtime_cells.json", directory / "four_parity_oracle/runtime_cells.json")
    for name in ("paper1_checkpoint2.py", "paper1_checkpoint3.py", "geofno_official.py"):
        shutil.copy2(ROOT / name, directory / name)
    shutil.copy2(ROOT / "plot_paper1_checkpoint3.py", directory / "plot_paper1_checkpoint3.py")
    provenance = []
    for path in (CP2 / "models").glob("*_q*_K*.pt"):
        target = directory / "models" / path.name
        shutil.copy2(path, target)
        provenance.append(dict(file=str(target.relative_to(directory)), origin=str(path), sha256=cp.digest(path), status="unchanged_CP2_coefficients"))
    specs = pd.read_csv(directory / "inputs/requirements/e2_configurations.csv")
    config = dict(protocol=PROTOCOL, created=stamp(), cp1=str(directory / "inputs/cp1"),
                  archived_cp1=str(original), accepted_cp2=str(CP2), accepted_package=str(PACKAGE),
                  dtype="float64", cpu_threads=8, tf32=False, offline_repeats=3,
                  warmup_batches=3, timed_batches=20, queries=50, memory_limit_gib=7,
                  test_load_policy="Unchanged archived 50 loads, seed 20260924; no tuning on test loads",
                  error_policy="Same in-domain cell centres and uniform area weights; no source mask for smooth distributed loads",
                  allow_seeded_reconstruction=True, reconstructed_models=["circle_q2_K3", "triangle_q2_K3", "triangle_q16_K3"],
                  reconstruction_permission="User approved original seed/sampling/solver reconstruction and timing-only repeat fits",
                  existing_model_policy="Original CP2 coefficient files are immutable; fresh timing fits never replace them",
                  backend=MERGED, self_scheme="square", specifications=specs.to_dict("records"),
                  requested_counts=dict(E1=17, E2_pairs=9, wp2c=28, wp2c_backend_pairs=18),
                  external_identifiers="Repository, unpublished reserved DOI and user ORCID not supplied; no upload/publication authorized")
    dump(directory / "config.json", config)
    dump(directory / "four_parity_oracle/config.json", config)
    (directory / "config.yaml").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    dump(directory / "model_provenance.json", provenance)
    dump(directory / "protocol.json", dict(**config,
        clock="perf_counter with torch.cuda.synchronize before/after; host-to-host",
        b="Median of 20 batch wall times divided by 50; Q1/Q3 across those 20 batch averages",
        A="Median of 3 independent post-import cold-process fit + plan + first-use wall times, each backend separately",
        excluded="Imports/CUDA context, analytic dataset construction, file I/O and correctness checks",
        includes="Fitting includes original source/boundary sampling, assembly, projection and factorization; plan includes kernel storage and first FFT use",
        memory="Reduce source subbatch on CUDA OOM or allocated peak >7 GiB; preserve failed attempts; do not change accuracy parameters",
        historical_rows="Eleven accepted rows retain their original measurements/session. E2 rows are new same-session pairs."))
    env = dict(python=sys.version, executable=sys.executable, platform=platform.platform(), numpy=np.__version__, torch=torch.__version__, threads=8)
    dump(directory / "environment.json", env)
    for filename, command in (("pip_freeze.txt", [sys.executable, "-m", "pip", "freeze"]), ("nvidia_smi.txt", ["nvidia-smi"])):
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        (directory / filename).write_text(result.stdout + result.stderr, encoding="utf-8")
    carry_accepted(directory)
    dump(directory / "progress.json", dict(status="prepared", time=stamp(), completed_cases=0))
    dump(LATEST, dict(directory=str(directory)))
    manifest(directory)
    return directory


def geometry_fields(q, K, M):
    fine = M if M % q == 0 else 2 * math.lcm(M, q)
    shift = K * (fine // q)
    images = (q + 2 * K) ** 2 - q ** 2
    return dict(lattice_side=fine + 2 * shift, fft_pad=2 * (fine + shift),
                image_cells=images, image_points_total=images * M * M)


def carry_accepted(directory):
    directory = Path(directory)
    records = read(directory / "inputs/accepted/lgnn_records.json")
    a2 = pd.read_csv(directory / "inputs/accepted/wp2b.csv")
    for record in a2[a2.task.eq("A2")].to_dict("records"):
        path = CP2 / "chunks" / f"A2_{record['domain']}_q16_K{int(record['K'])}_M{int(record['M'])}_v2.json"
        record = read(path)
        record["record_path"] = str(path)
        records.append(record)
    assert len(records) == 11
    for row in records:
        origin = Path(row["record_path"])
        original_row = read(origin)
        for key, value in original_row.items():
            row[key] = value
        snapshot = directory / "inputs/accepted" / origin.name
        shutil.copy2(origin, snapshot)
        for suffix in (".npy",):
            raw = CP2 / "timings" / (origin.stem + suffix)
            if raw.is_file():
                shutil.copy2(raw, directory / "timings" / raw.name)
        row.update(geometry_fields(int(row["q"]), int(row["K"]), int(row["M"])))
        row.update(device="GPU", data_source=str(snapshot.relative_to(directory)),
                   b_median_s=row["b_s"], timed_loads=row.get("queries", 50),
                   storage_MiB=row["persistent_mib"], gpu_peak_allocated_MiB=row["peak_gib"] * 1024,
                   status="ok", accepted_measurement=True, updated_fft=True, A_repeats=3)
        row["T_50_s"] = row["A_s"] + 50 * row["b_median_s"]
    dump(directory / "accepted_records.json", records)
    return records


def model_data(directory, spec, ns):
    path = cp.model_path(directory, spec["domain"], int(spec["q"]), int(spec["K"]))
    if not path.is_file():
        raise FileNotFoundError(f"No frozen coefficients: {path}; run the cold worker first")
    data = torch.load(path, map_location="cpu", weights_only=False)
    model = ns["LGNNModel2D"](ns["DOMAINS"][spec["domain"]], int(spec["q"]), int(spec["K"]), data["alpha"], use_a0=True, alpha_mode="cellwise")
    model.solver_backend = data["metadata"]["solver_backend"]
    return model


def make_plan(ns, model, spec, backend, limit=50):
    domain = ns["DOMAINS"][spec["domain"]]
    if backend == MERGED:
        plan = ns["build_merged_image_fft_plan"](model, domain, int(spec["M"]), dtype=torch.float64, device=ns["DEVICE"], self_scheme="square")
        plan["max_sample_batch"] = min(int(plan["max_sample_batch"]), int(limit))
    else:
        plan, _ = ns["g47_lgnn_plan"](domain, int(spec["M"]), {"model": model})
        plan["sample_batch"] = min(int(plan.get("sample_batch", 50)), int(limit))
    return plan


def apply(ns, model, plan, source, backend):
    domain = model.domain
    if backend == MERGED:
        out = ns["apply_merged_image_fft_batch"](model, domain, source, plan)
        return (out * plan["domain_mask"]).cpu()
    return ns["g47_lgnn_predict"](source, plan, domain, model).cpu()


def plan_details(ns, model, plan, spec, backend):
    sizes = ns["g47_storage_bytes"]({"plan": plan, "alpha": model.alpha})
    metadata = dict(storage_MiB=sum(sizes.values()) / 2**20,
                    storage_breakdown_bytes=sizes,
                    subbatch_size=int(plan["max_sample_batch"] if backend == MERGED else plan["sample_batch"]))
    if backend == MERGED:
        metadata.update(geometry_fields(int(spec["q"]), int(spec["K"]), int(spec["M"])))
        metadata.update(image_chunk=int(plan["image_chunk"]), mapping_cached=bool(plan["mapping_cached"]))
    else:
        metadata.update(fft_pad=2 * int(spec["M"]), lattice_side=None, mapping_cached=False, image_chunk=None)
    return metadata


@torch.inference_mode()
def cold_worker(directory, spec, backend, repeat, limit, destination):
    directory = Path(directory)
    ns = cp.load_scope(directory if backend == MERGED else directory / "four_parity_oracle")
    torch.empty(1, device=ns["DEVICE"])
    cp.sync()
    cp.release()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trained = ns["_section45_train_manual_model"](spec["domain"], spec)
    cp.sync()
    fit_s = time.perf_counter() - start
    model = trained["model"]
    start = time.perf_counter()
    plan = make_plan(ns, model, spec, backend, limit)
    cp.sync()
    kernel_s = time.perf_counter() - start
    dummy = torch.zeros((50, int(spec["M"]), int(spec["M"])), dtype=torch.float64)
    first = apply(ns, model, plan, dummy, backend)
    del first
    cp.sync()
    plan_s = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**30
    if peak > 7:
        raise MemoryError(f"Allocated cold peak {peak:.3f} GiB exceeds 7 GiB; reduce subbatch")
    alpha = model.alpha.detach().cpu()
    path = cp.model_path(directory, spec["domain"], int(spec["q"]), int(spec["K"]))
    rebuilt = not path.exists()
    if rebuilt:
        torch.save(dict(alpha=alpha, provenance="authorized original-configuration seeded reconstruction; not a recovered CP1 checkpoint",
                        metadata={k: v for k, v in trained.items() if isinstance(v, (str, int, float, bool))}), path)
        dump(path.with_suffix(".provenance.json"), dict(status="authorized_seeded_reconstruction", backend=backend,
             seed=int(ns["SEED"]), sources_per_cell=max(16, math.ceil(1024 / int(spec["q"])**2)), boundary_points=2000,
             validation_sources_per_cell=0, time=stamp(), note="Validation omitted during fixed-configuration timing; fit samples/solver unchanged",
             sha256=cp.digest(path)))
    saved = torch.load(path, map_location="cpu", weights_only=False)["alpha"]
    gap = float(torch.linalg.vector_norm(alpha - saved) / torch.linalg.vector_norm(saved).clamp_min(1e-300))
    result = dict(**spec, backend=backend, repeat=repeat, offline_s=fit_s + plan_s, fit_s=fit_s, plan_s=plan_s,
                  kernel_storage_s=kernel_s, fft_first_use_s=plan_s - kernel_s, peak_gib=peak,
                  pid=os.getpid(), time=stamp(), reconstructed=rebuilt, coefficient_relative_gap_to_frozen=gap,
                  cpu_threads=torch.get_num_threads(), **plan_details(ns, model, plan, spec, backend))
    dump(destination, result)


def subprocess_checked(directory, arguments, logfile):
    with Path(logfile).open("w", encoding="utf-8") as stream:
        completed = subprocess.run([sys.executable, str(code(directory)), *arguments], stdout=stream, stderr=subprocess.STDOUT)
    if completed.returncode:
        tail = Path(logfile).read_text(encoding="utf-8", errors="replace")[-5000:]
        raise RuntimeError(f"Worker failed (exit {completed.returncode}), log {logfile}\n{tail}")


def cold_repeats(directory, spec, backend):
    directory = Path(directory)
    short = "merged" if backend == MERGED else "parity"
    results = []
    for repeat in range(3):
        path = directory / "cold" / f"{label(spec)}_{short}_r{repeat}.json"
        if not path.exists():
            for limit in (50, 25, 12, 6, 3, 1):
                log = path.with_name(path.stem + f"_batch{limit}.log")
                try:
                    subprocess_checked(directory, ["cold", "--directory", str(directory), "--spec", json.dumps(spec),
                        "--backend", backend, "--repeat", str(repeat), "--limit", str(limit), "--destination", str(path)], log)
                    break
                except RuntimeError as exc:
                    message = str(exc)
                    if not any(s in message.lower() for s in ("out of memory", "memoryerror", "exceeds 7 gib")) or limit == 1:
                        raise
                    print(f"[CP3 memory retry] {label(spec)} {short}, limit={limit}", flush=True)
        results.append(read(path))
    return results


def fields(directory, ns, domain, M):
    path = Path(directory) / "references" / f"distributed_{domain}_M{M}.npz"
    if not path.exists():
        loads = read(Path(directory) / "inputs/cp1" / f"loads_{domain}.json")
        parameters = {key: np.asarray(value) for key, value in loads["parameters"].items()}
        generated = ns["_evaluate_mms_family"](ns["DOMAINS"][domain], M, parameters, output_dtype=np.float64)
        np.savez(path, f=generated["f"], u=generated["u"], mask=generated["mask"],
                 load_sha256=cp.digest(Path(directory) / "inputs/cp1" / f"loads_{domain}.json"))
    with np.load(path) as data:
        assert str(data["load_sha256"]) == cp.digest(Path(directory) / "inputs/cp1" / f"loads_{domain}.json")
        return {k: data[k] for k in ("f", "u", "mask")}


def scalar_errors(prediction, exact, mask):
    denominator = np.linalg.norm(exact[:, mask], axis=1)
    if np.any(denominator == 0):
        raise FloatingPointError("Zero analytic reference norm")
    return np.linalg.norm((prediction - exact)[:, mask], axis=1) / denominator


@torch.inference_mode()
def online_one(directory, spec, backend, session):
    directory = Path(directory)
    ns = cp.load_scope(directory if backend == MERGED else directory / "four_parity_oracle")
    model = model_data(directory, spec, ns)
    data = fields(directory, ns, spec["domain"], int(spec["M"]))
    mask = np.asarray(data["mask"], dtype=bool)
    source = torch.as_tensor(data["f"], device="cpu", dtype=torch.float64)
    short = "merged" if backend == MERGED else "parity"
    tag = f"wp2c_{label(spec)}" + ("_parity" if backend == PARITY else "")
    errors = None
    for limit in (50, 25, 12, 6, 3, 1):
        plan = None
        try:
            cp.release()
            plan = make_plan(ns, model, spec, backend, limit)
            cp.sync()
            torch.cuda.reset_peak_memory_stats()
            pred = apply(ns, model, plan, source, backend).numpy()
            cp.sync()
            if torch.cuda.max_memory_allocated() > 7 * 2**30:
                raise MemoryError("Online peak exceeds 7 GiB")
            errors = scalar_errors(pred, np.asarray(data["u"]), mask)
            measured = cp.timing(directory, tag + "_timings", lambda: apply(ns, model, plan, source, backend), 50)
            if measured["peak_gib"] > 7:
                raise MemoryError("Timed online peak exceeds 7 GiB")
            break
        except (torch.OutOfMemoryError, MemoryError):
            dump(directory / "logs" / f"{tag}_batch{limit}_memory.json", dict(time=stamp(), traceback=traceback.format_exc()))
            del plan
            cp.release()
            if limit == 1:
                raise
    cold = [read(directory / "cold" / f"{label(spec)}_{short}_r{i}.json") for i in range(3)]
    np.save(directory / "chunks" / f"{tag}_errors.npy", errors)
    detail = plan_details(ns, model, plan, spec, backend)
    result = dict(**spec, task="E1/E2" if int(spec["M"]) == 128 else "E1", method="LGNN", device="GPU",
        backend=backend, updated_fft=(backend == MERGED), E_mean=float(errors.mean()), E_median=float(np.median(errors)), E_max=float(errors.max()),
        A_s=float(np.median([x["offline_s"] for x in cold])), fit_s=float(np.median([x["fit_s"] for x in cold])),
        plan_s=float(np.median([x["plan_s"] for x in cold])), A_repeats=3,
        b_median_s=measured["b_s"], b_q1_s=measured["b_q1_s"], b_q3_s=measured["b_q3_s"], b_mean_s=measured["b_mean_s"],
        gpu_peak_allocated_MiB=measured["peak_gib"] * 1024, cold_peak_allocated_MiB=max(x["peak_gib"] for x in cold) * 1024,
        warmups=3, repeats=20, timed_loads=50, status="ok", memory_status="within_7GiB", session_id=session,
        precision="float64", cpu_threads=8, frozen_coefficients_sha256=cp.digest(cp.model_path(directory, spec["domain"], int(spec["q"]), int(spec["K"]))),
        data_source=f"chunks/{label(spec)}_{short}.json", accepted_measurement=False,
        notes="Independent cold processes; frozen coefficients for errors/online; square-cell self integral; all 50 archived loads; H2D+D2H included", **detail)
    result["T_50_s"] = result["A_s"] + 50 * result["b_median_s"]
    result["headline_eligible"] = True
    dump(directory / result["data_source"], result)
    del plan, model, source
    cp.release()
    return result, pred, mask


def online_worker(directory, spec, paired):
    session = f"{datetime.now().strftime('%Y%m%dT%H%M%S')}_{os.getpid()}"
    rows = []
    merged, prediction, mask = online_one(directory, spec, MERGED, session)
    rows.append(merged)
    if paired:
        parity, reference, other_mask = online_one(directory, spec, PARITY, session)
        assert np.array_equal(mask, other_mask)
        difference = prediction[:, mask] - reference[:, mask]
        denominator = np.linalg.norm(reference[:, mask], axis=1)
        if np.any(denominator == 0):
            raise FloatingPointError("Zero four-parity field norm")
        per_load = np.linalg.norm(difference, axis=1) / denominator
        merged.update(max_rel_l2_diff_merged_vs_parity=float(per_load.max()),
                      max_abs_diff_merged_vs_parity=float(np.abs(difference).max()),
                      equivalence_within_1e_7=bool(per_load.max() < 1e-7))
        pd.DataFrame(dict(query_index=np.arange(50), relative_backend_gap=per_load)).to_csv(Path(directory) / "chunks" / f"{label(spec)}_backend_gap.csv", index=False)
        dump(Path(directory) / merged["data_source"], merged)
        rows.append(parity)
    dump(Path(directory) / "chunks" / f"{label(spec)}_completed.json", rows)


def assemble(directory):
    directory = Path(directory)
    config = read(directory / "config.json")
    specs = pd.DataFrame(config["specifications"])
    e1 = {label(r) for r in specs[specs.task.eq("E1")].to_dict("records")}
    e2 = {label(r) for r in specs[specs.task.eq("E2")].to_dict("records")}
    records = read(directory / "accepted_records.json")
    pairs = []
    for path in (directory / "chunks").glob("*_completed.json"):
        content = read(path)
        tag = label(content[0])
        if tag in e1:
            records.extend(x for x in content if x["backend"] == MERGED)
        if tag in e2:
            pairs.extend(content)
    old_columns = pd.read_csv(directory / "inputs/accepted/wp2_versioned.csv", nrows=0).columns.tolist()
    table = pd.DataFrame(records).drop_duplicates(["domain", "q", "K", "M"])
    for column in old_columns:
        if column not in table:
            table[column] = np.nan
    table = table[old_columns + [c for c in table if c not in old_columns]].sort_values(["domain", "q", "K", "M"])
    table.to_csv(directory / "wp2c.csv", index=False)
    if pairs:
        pd.DataFrame(pairs).sort_values(["domain", "q", "K", "backend"]).to_csv(directory / "wp2c_backend_pairs.csv", index=False)
    historical = pd.read_csv(directory / "inputs/accepted/wp2_versioned.csv")
    audit = []
    for row in records:
        match = historical[(historical.method == "LGNN") & (historical.domain == row["domain"]) &
                           (historical.q == row["q"]) & (historical.K == row["K"]) & (historical.M == row["M"])]
        match = match[match.backend == PARITY]
        if len(match):
            prior = match.iloc[0]
            audit.append(dict(domain=row["domain"], q=row["q"], K=row["K"], M=row["M"],
                              old_E_mean=prior.E_mean, new_E_mean=row["E_mean"], absolute_gap=row["E_mean"] - prior.E_mean,
                              relative_gap=(row["E_mean"] - prior.E_mean) / max(abs(prior.E_mean), 1e-300),
                              note="Historical error agreement is not proof of recovering identical historical coefficients"))
    pd.DataFrame(audit).to_csv(directory / "historical_error_audit.csv", index=False)
    return len(table), len(pairs)


def manifest(directory):
    directory = Path(directory)
    records = []
    for path in directory.rglob("*"):
        if path.is_file() and path.name not in ("file_manifest.csv", "coordinator.log", "finalization.log"):
            records.append(dict(path=str(path.relative_to(directory)), bytes=path.stat().st_size, sha256=cp.digest(path)))
    pd.DataFrame(records).to_csv(directory / "file_manifest.csv", index=False)


def delivery(directory, complete=False):
    directory = Path(directory)
    n, p = assemble(directory)
    rows = [dict(item="E1", status="delivered" if n == 28 else "partial", reason=f"{n-11}/17 newly retimed rows; eleven accepted rows preserved"),
            dict(item="E2", status="delivered" if p == 18 else "partial", reason=f"{p}/18 same-session backend rows"),
            dict(item="E3/F4", status="delivered" if (directory / "figures/F4_merged_error_cost.png").is_file() and n == 28 else "partial", reason="CSV-only redraw; archived B1/B2, no retuning"),
            dict(item="Geo-FNO", status="reused", reason="No training or retiming; prior results retained"),
            dict(item="repository", status="not_run", reason="No user account/repository supplied; no publishing authorization"),
            dict(item="reserved_DOI", status="not_run", reason="No Zenodo account/draft supplied; no invented DOI"),
            dict(item="ORCID", status="not_run", reason="User has not provided ORCID")]
    for number in range(1, 9):
        rows.append(dict(item=f"answer_{number}", status="partial", reason="See answers_cp2.md and evidence report; account-dependent answers cannot be completed locally"))
    for item in ("F5", "F6", "Figure16"):
        rows.append(dict(item=item, status="partial", reason="Source/provenance audit separate from numerical run; see reports"))
    pd.DataFrame(rows).to_csv(directory / "delivery_status.csv", index=False)
    if not (directory / "failures.csv").exists():
        pd.DataFrame(columns=["case", "time", "status", "message"]).to_csv(directory / "failures.csv", index=False)


def run(directory):
    directory = Path(directory).resolve()
    config = read(directory / "config.json")
    specs = pd.DataFrame(config["specifications"])
    all_specs = specs.drop_duplicates(["domain", "q", "K", "M"])
    paired_tags = {label(s) for s in specs[specs.task.eq("E2")].to_dict("records")}
    previous_failures = directory / "failures.csv"
    failures = pd.read_csv(previous_failures).to_dict("records") if previous_failures.exists() else []
    new_failures = []
    for count, (_, row) in enumerate(all_specs.iterrows(), 1):
        spec = {k: int(row[k]) if k in ("q", "K", "M") else row[k] for k in ("domain", "q", "K", "M")}
        tag = label(spec)
        paired = tag in paired_tags
        finished = directory / "chunks" / f"{tag}_completed.json"
        if finished.exists():
            continue
        dump(directory / "progress.json", dict(status="running", current=tag, paired=paired, case=count, total_cases=len(all_specs), time=stamp()))
        print(f"[CP3 {count}/{len(all_specs)}] {tag}; paired={paired}", flush=True)
        try:
            cold_repeats(directory, spec, MERGED)
            if paired:
                cold_repeats(directory, spec, PARITY)
            subprocess_checked(directory, ["online", "--directory", str(directory), "--spec", json.dumps(spec)] + (["--paired"] if paired else []), directory / "logs" / f"{tag}_online.log")
        except Exception:
            failed = dict(case=tag, time=stamp(), status="failed", message=traceback.format_exc())
            failures.append(failed)
            new_failures.append(failed)
            dump(directory / "chunks" / f"{tag}_failure.json", failed)
            print(f"[CP3 failure] {tag}: {failed['message'][-1200:]}", flush=True)
        n, p = assemble(directory)
        print(f"[CP3 tables] wp2c={n}/28; backend_pairs={p}/18", flush=True)
        delivery(directory)
    if failures:
        pd.DataFrame(failures).to_csv(directory / "failures.csv", index=False)
    subprocess.run([sys.executable, str(directory / "plot_paper1_checkpoint3.py"), str(directory)], check=True)
    n, p = assemble(directory)
    delivery(directory, complete=True)
    dump(directory / "progress.json", dict(status="numerical_complete" if (n, p) == (28, 18) and not new_failures else "partial_with_failures", wp2c_rows=n, pair_rows=p, failures=len(failures), unresolved_failures=len(new_failures), time=stamp()))
    manifest(directory)
    print(f"[CP3 finished] {directory}", flush=True)


def launch(directory):
    directory = Path(directory).resolve()
    active = directory / "launcher.json"
    if active.exists():
        import psutil
        previous = read(active)
        if psutil.pid_exists(previous["pid"]):
            process = psutil.Process(previous["pid"])
            if abs(process.create_time() - previous.get("process_created", 0)) < 1:
                raise RuntimeError(f"Coordinator already running: PID {process.pid}")
    stream = (directory / "coordinator.log").open("a", encoding="utf-8")
    try:
        process = subprocess.Popen([sys.executable, str(code(directory)), "run", "--directory", str(directory)],
            stdout=stream, stderr=subprocess.STDOUT, cwd=str(directory),
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    finally:
        stream.close()
    import psutil
    dump(active, dict(pid=process.pid, process_created=psutil.Process(process.pid).create_time(), time=stamp()))
    return status(directory)


def status(directory):
    directory = Path(directory)
    progress = read(directory / "progress.json")
    print(json.dumps(progress, indent=2, ensure_ascii=False))
    log = directory / "coordinator.log"
    if log.is_file():
        print("\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-8:]))
    return progress


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "run", "launch", "status", "cold", "online", "assemble"))
    parser.add_argument("--directory")
    parser.add_argument("--spec")
    parser.add_argument("--backend", default=MERGED)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--destination")
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        print(new_run(args.directory))
        return
    directory = Path(args.directory or read(LATEST)["directory"])
    if args.command == "cold":
        cold_worker(directory, json.loads(args.spec), args.backend, args.repeat, args.limit, args.destination)
    elif args.command == "online":
        online_worker(directory, json.loads(args.spec), args.paired)
    else:
        {"run": run, "launch": launch, "status": status, "assemble": assemble}[args.command](directory)


if __name__ == "__main__":
    main()
