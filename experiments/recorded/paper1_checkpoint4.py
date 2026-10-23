"""Checkpoint 4 matched-accuracy measurements, with resumable case workers.

Accepted checkpoint-3 inputs stay immutable. No figure work or FNO training.
"""
from __future__ import annotations

import os
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "8"
os.environ.setdefault("MPLBACKEND", "Agg")
import argparse
import contextlib
import gc
import hashlib
import json
import math
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
import paper1_checkpoint2 as cp
import paper1_checkpoint3 as c3
import paper1_cp3_point_addendum as a3
import paper1_cp3_sw_point as sw
import paper1_cp4_kernels as kernels

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "paper1_checkpoint3_results/20261005_144649"
REQUIREMENTS = Path("D:/博士/research/Article/Lattice Green's NN/Drafts/2026-10-02/paper1/checjpoint3_for_zexuan3")
LATEST = ROOT / "paper1_checkpoint4_latest.json"
PROTOCOL = "review-v6-paper1-20261006"
P2 = ROOT / "lgf-benchmark/results/p2_original_20261005_102300_172689"
CACHED = "all-images-merged-v1-cached"
POINT_BATCHED = "point-batched-tensor-v1"
POINT_ORIGINAL = "point-original-vectorized-v1"


def write(path, value):
    cp.write_json(path, value)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def now():
    return datetime.now().isoformat(timespec="seconds")


def digest(path):
    return cp.digest(path)


def require_idle():
    """Refuse benchmark timings while the known P2 training process is alive."""
    for filename in ("worker.lock", "launcher.json"):
        path = P2 / filename
        if not path.exists():
            continue
        item = read(path)
        try:
            process = psutil.Process(item["pid"])
            if abs(process.create_time() - item["create_time"]) < 1 and process.is_running():
                raise RuntimeError(f"P2 process {process.pid} is still running. Stop it from its VS Code notebook before CP4 timing.")
        except psutil.NoSuchProcess:
            pass


def directory(path=None):
    if path is not None:
        return Path(path).resolve()
    if LATEST.exists():
        return Path(read(LATEST)["directory"])
    raise RuntimeError("Run prepare() once before using checkpoint 4.")


def prepare(path=None):
    path = Path(path or ROOT / "paper1_checkpoint4_results" / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    path.mkdir(parents=True, exist_ok=True)
    if (path / "config.json").exists():
        return path
    for folder in ("inputs/requirements", "inputs/cp1", "inputs/accepted", "models", "cold", "chunks", "timings", "logs", "references", "sources", "reports"):
        (path / folder).mkdir(parents=True, exist_ok=True)
    for file in REQUIREMENTS.iterdir():
        if file.is_file():
            shutil.copy2(file, path / "inputs/requirements" / file.name)
    for file in (SOURCE / "inputs/cp1").glob("loads_*.json"):
        shutil.copy2(file, path / "inputs/cp1" / file.name)
    for name in ("wp2c.csv", "wp1b_bands.csv", "wp1b_timings.csv", "wp1b_corner_sources.csv", "answers_cp2.md"):
        shutil.copy2(SOURCE / name, path / "inputs/accepted" / name)
    for file in SOURCE.glob("wp1b_pointload_*.csv"):
        shutil.copy2(file, path / "inputs/accepted" / file.name)
    for file in (SOURCE / "models").glob("*.pt"):
        shutil.copy2(file, path / "models" / file.name)
    for name in ("circle", "square", "triangle"):
        shutil.copy2(SOURCE / "point_addendum/sources" / f"{name}_test.csv", path / "sources" / f"{name}_test.csv")
        corner = SOURCE / "point_addendum/sources" / f"{name}_corners.csv"
        if corner.exists():
            shutil.copy2(corner, path / "sources" / corner.name)
    shutil.copy2(SOURCE / "runtime_cells.json", path / "runtime_cells.json")
    inputs = {str(file.relative_to(path)): digest(file) for file in (path / "inputs").rglob("*") if file.is_file()}
    inputs.update({str(file.relative_to(path)): digest(file) for file in (path / "models").glob("*.pt")})
    inputs.update({str(file.relative_to(path)): digest(file) for file in (path / "sources").glob("*.csv")})
    inputs["runtime_cells.json"] = digest(path / "runtime_cells.json")
    write(path / "frozen_inputs.json", inputs)
    code_names = ("paper1_checkpoint4.py", "paper1_cp4_kernels.py", "paper1_checkpoint2.py", "paper1_checkpoint3.py", "paper1_cp3_point_addendum.py", "paper1_cp3_sw_point.py")
    config = dict(protocol=PROTOCOL, created=now(), accepted_checkpoint3=str(SOURCE),
                  cp1=str(path / "inputs/cp1"), precision="float64", threads=8,
                  cold_repeats=3, warmups=3, timed_repeats=20, distributed_queries=50,
                  point_queries=1000, mask_radius=11.72, gpu_limit_gib=7,
                  figure_policy="G7 hold: no figures before the consolidated list; G8 F6/Figure16 closed",
                  ORCID="0009-0002-3592-6623", credit_roles_confirmed=True,
                  code_hashes={name: digest(ROOT / name) for name in code_names})
    write(path / "config.json", config)
    write(path / "environment.json",dict(python=sys.version,executable=sys.executable,
        platform=platform.platform(),torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,
        cpu=platform.processor(),physical_cores=psutil.cpu_count(logical=False),logical_cores=psutil.cpu_count(),
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
        threads=8,precision="float64",TF32=False))
    (path / "code").mkdir()
    for name in code_names:
        shutil.copy2(ROOT / name,path / "code" / name)
    write(path / "progress.json", dict(status="prepared", stage=None, updated=now()))
    write(LATEST, dict(directory=str(path)))
    write(path / "protocol.json", dict(**config,
        A="Median of three independent cold post-import fit-plus-preparation workers. Authorized seeded fitting is repeated only for cost measurement and checked against frozen coefficients; test predictions always use the unchanged frozen model.",
        b="Median and quartiles of 20 host-to-host batch wall times / query count after 3 warmups; CUDA synchronize before and after GPU work",
        distributed_error="Native WP2 cell-centre grid, uniform area weights, same 50 continuous manufactured loads; no mask or new interpolation rule",
        point_error="Original 1000 continuous sources; common receiver grid M128 or explicitly separate M64 comparison; corrector norm, fixed 11.72 physical mask, nearfield inside the same radius",
        frozen_policy="No tuning on test loads/sources; B1 eta selected from original five independent tuning loads before opening test fields; failures retained",
        administrative_policy="Author-provided ORCID and confirmed CRediT; no account access, DOI creation or publication"))
    administrative(path)
    update_status(path)
    manifest(path)
    print("Prepared checkpoint 4:", path, flush=True)
    return path


def administrative(path):
    record = dict(ORCID="0009-0002-3592-6623", checksum_valid=kernels.orcid_checksum("0009-0002-3592-6623"),
        confirmed_by_author=True,
        roles={"Zexuan Xu": ["Conceptualization", "Methodology", "Software", "Validation", "Writing - Original draft"],
               "R. M. Younis": ["Conceptualization", "Methodology", "Supervision", "Writing - Review & Editing", "Funding acquisition"]})
    write(path / "author_information.json", record)
    (path / "AUTHOR_INFORMATION_EN.md").write_text(
        "# Author Information\n\nZexuan Xu ORCID: 0009-0002-3592-6623 (author supplied).\n\n"
        "Confirmed CRediT roles:\n\n- Zexuan Xu: Conceptualization; Methodology; Software; Validation; Writing - Original draft.\n"
        "- R. M. Younis: Conceptualization; Methodology; Supervision; Writing - Review & Editing; Funding acquisition.\n\n"
        "Funding wording remains the supervisor's responsibility. G7 figure work is on hold. G8 F6 and Figure16 are closed; existing figures are retained unchanged.\n",
        encoding="utf-8")


def verify(path):
    for relative, expected in read(path / "frozen_inputs.json").items():
        if digest(path / relative) != expected:
            raise RuntimeError(f"Frozen input changed: {relative}")
    for name, expected in read(path / "config.json")["code_hashes"].items():
        if digest(ROOT / name) != expected:
            raise RuntimeError(f"Frozen code changed: {name}; preserve the old run and prepare a new run for code changes")


def scope(path):
    return cp.load_scope(path)


def tag(spec):
    keys = {"method":"meth","domain":"dom","N_s":"Ns","evaluation_grid_M":"evalM","backend":"be"}
    values = {POINT_BATCHED:"tensor",POINT_ORIGINAL:"original"}
    return "_".join(f"{keys.get(key,key)}{values.get(value,value)}" for key, value in spec.items())


def g1_specs():
    pairs = [(name, M) for name in ("circle", "triangle", "square") for M in (32, 64)] + [("square", 128)]
    return [dict(stage="G1", method=method, domain=name, M=M, N_s=N_s)
            for name, M in pairs for method, counts in (("B1", (16, 32, 64)), ("B2", (0,))) for N_s in counts]


def g2_specs():
    rows = [("triangle", 16, 5, M) for M in (128, 256, 512)]
    rows += [("triangle", q, K, M) for q, K in ((16, 3), (4, 5)) for M in (256, 512)]
    rows += [("circle", 16, 3, M) for M in (256, 512)]
    rows += [("circle", q, 3, 512) for q in (4, 2)]
    rows += [("square", 1, 3, 512)]
    # The prose says eleven; its explicitly enumerated configurations total twelve.
    return [dict(stage="G2", method="LGNN", domain=name, q=q, K=K, M=M) for name, q, K, M in rows]


def g3_specs():
    rows = []
    for receiver in (128, 64):
        for name in ("circle", "square", "triangle"):
            for M in (16, 32, 512):
                rows.append(dict(stage="G3", method="B2c", domain=name, M=M, evaluation_grid_M=receiver))
            for N_s in (32, 64, 256):
                rows.append(dict(stage="G3", method="M", domain=name, N_s=N_s, eta=4., M=receiver, evaluation_grid_M=receiver))
            if name != "circle":
                for N_s in (32, 64):
                    rows.append(dict(stage="G3", method="M+I", domain=name, N_s=N_s, eta=4., M=receiver, evaluation_grid_M=receiver))
            if name == "square":
                rows.append(dict(stage="G3", method="L", domain=name, q=1, K=3, M=receiver,
                                 evaluation_grid_M=receiver, backend=POINT_ORIGINAL))
            for q, K in (((16, 5),) if name == "triangle" else ((16, 3),)):
                rows.append(dict(stage="G3", method="L", domain=name, q=q, K=K, M=receiver,
                                 evaluation_grid_M=receiver, backend=POINT_BATCHED))
            if name == "square":
                rows.append(dict(stage="G3", method="L", domain=name, q=1, K=3, M=receiver,
                                 evaluation_grid_M=receiver, backend=POINT_BATCHED))
    return rows


def load_fields(path, ns, name, M, tuning=False):
    suffix = "_tune" if tuning else ""
    input_file = path / "inputs/cp1" / f"loads_{name}{suffix}.json"
    if tuning and not input_file.exists():
        template = read(path / "inputs/cp1/loads_circle_tune.json")
        parameters = ns["_sample_mms_parameters"](ns["DOMAINS"][name], template["count"], template["n_terms"], template["seed"])
        record = dict(domain=name, seed=template["seed"], count=template["count"], n_terms=template["n_terms"],
                      parameters={k: np.asarray(v).tolist() for k, v in parameters.items()})
        input_file = path / "sources" / f"loads_{name}_tune.json"
        if not input_file.exists():
            write(input_file, record)
        else:
            record = read(input_file)
    else:
        record = read(input_file)
    cache = path / "references" / f"distributed_{name}_M{M}{suffix}.npz"
    input_hash = digest(input_file)
    if not cache.exists():
        values = ns["_evaluate_mms_family"](ns["DOMAINS"][name], M,
                    {k: np.asarray(v) for k, v in record["parameters"].items()}, output_dtype=np.float64)
        np.savez(cache, f=values["f"], u=values["u"], mask=values["mask"], input_sha256=input_hash)
    with np.load(cache) as data:
        if str(data["input_sha256"]) != input_hash:
            raise RuntimeError("Load cache mismatch")
        return {key: data[key] for key in ("f", "u", "mask")}


def timing(path, name, function, count, gpu):
    for _ in range(3):
        result = function()
        del result
    if gpu:
        cp.sync()
        torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated() / 2**20 if gpu else 0.
    samples = []
    with sw.PeakRSS() as memory:
        for _ in range(20):
            if gpu:
                cp.sync()
            start = time.perf_counter()
            result = function()
            if isinstance(result, torch.Tensor) and result.device.type != "cpu":
                raise RuntimeError("Measured callable must return host fields")
            if gpu:
                cp.sync()
            samples.append((time.perf_counter() - start) / count)
            del result
    np.save(path / "timings" / f"{name}.npy", samples)
    peak = torch.cuda.max_memory_allocated() / 2**30 if gpu else 0.
    if gpu and peak > 7:
        raise MemoryError(f"Measured peak {peak:.3f} GiB exceeds the 7 GiB limit")
    return dict(b_s=float(np.median(samples)), b_median_s=float(np.median(samples)),
                b_q1_s=float(np.percentile(samples, 25)), b_q3_s=float(np.percentile(samples, 75)),
                b_mean_s=float(np.mean(samples)), warmups=3, repeats=20, queries=count,
                timed_loads=count, peak_gib=peak, gpu_peak_allocated_MiB=peak * 1024,
                gpu_resident_allocated_MiB=resident, peak_query_extra_MiB=peak*1024-resident,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30 if gpu else 0.,
                peak_rss_gib=memory.peak_bytes / 2**30, timing_scope="host-to-host batch wall time / query count",
                raw_timing_file=f"timings/{name}.npy")


def archival_fit(path, spec):
    candidates = []
    pattern = f"{spec['domain']}_q{spec['q']}_K{spec['K']}_M*_merged_r?.json"
    for file in (SOURCE / "cold").glob(pattern):
        item = read(file)
        if "fit_s" in item:
            candidates.append((file, item))
    if not candidates:
        for file in (c3.CP2 / "cold").glob("*.json"):
            item = read(file)
            if (item.get("method") == "LGNN" and item.get("domain") == spec["domain"]
                    and int(item.get("q", -1)) == int(spec["q"]) and int(item.get("K", -1)) == int(spec["K"]) and "fit_s" in item):
                candidates.append((file, item))
    groups = {}
    for file, item in candidates:
        key = re.sub(r"_r\d+$", "", file.stem)
        groups.setdefault(key, []).append((file, item))
    valid = [rows for rows in groups.values() if len(rows) == 3]
    if not valid:
        raise FileNotFoundError(f"Three accepted cold-fit records not found for {spec}")
    rows = sorted(valid, key=lambda xs: (int(xs[0][1].get("M", 0)) != 128, xs[0][0].name))[0]
    rows.sort(key=lambda x: x[0].name)
    return dict(fit_samples=[float(item["fit_s"]) for _, item in rows],
                accepted_fit_files=[str(file) for file, _ in rows],
                fit_s=float(np.median([item["fit_s"] for _, item in rows])))


def point_storage(ns, plan, model=None):
    sizes = ns["g47_storage_bytes"](dict(plan=plan, alpha=None if model is None else model.alpha))
    return sum(sizes.values()) / 2**20, sizes


def make_b1(ns, name, M, N_s, eta):
    domain = ns["DOMAINS"][name]
    factor = ns["g47_mfs_factor"](cp.mfs_geometry(domain), N_s, eta)
    return ns["g47_mfs_grid_plan"](domain, M, N_s, eta, factor)


def cold_worker(path, spec, destination):
    require_idle()
    ns = scope(path)
    domain = ns["DOMAINS"][spec["domain"]]
    cp.release()
    torch.empty(1, device=ns["DEVICE"])
    cp.sync()
    torch.cuda.reset_peak_memory_stats()
    model = None
    fit_s = 0.
    coefficient_gap = None
    with sw.PeakRSS() as memory:
        if spec["method"] in ("L", "LGNN"):
            frozen = torch.load(cp.model_path(path, spec["domain"], spec["q"], spec["K"]),
                                map_location="cpu", weights_only=False)["alpha"]
            fit_start = time.perf_counter()
            trained = ns["_section45_train_manual_model"](spec["domain"], spec)
            cp.sync()
            fit_s = time.perf_counter() - fit_start
            model = trained["model"]
            alpha = model.alpha.detach().cpu()
            coefficient_gap = float(torch.linalg.vector_norm(alpha - frozen) /
                                    torch.linalg.vector_norm(frozen).clamp_min(1e-300))
            del alpha, frozen
        start = time.perf_counter()
        phase = {}
        if spec["stage"] == "G1":
            if spec["method"] == "B1":
                plan = make_b1(ns, spec["domain"], spec["M"], spec["N_s"], spec["eta"])
                ns["g47_mfs_predict"](torch.zeros((50, spec["M"], spec["M"]), dtype=torch.float64), plan, domain).cpu()
                storage = plan["storage_bytes"] / 2**20
                phase = dict(plan["offline_phases"])
            else:
                plan = ns["g47_b2_build"](cp.mfs_geometry(domain), spec["M"])
                ns["g47_b2_predict"](torch.zeros((50, spec["M"], spec["M"]), dtype=torch.float64), plan)
                storage = plan["storage_bytes"] / 2**20
                phase = dict(assembly_s=plan["assembly_time_s"], factor_s=plan["factor_time_s"])
        elif spec["stage"] == "G2":
            plan = kernels.cached_fft_plan(ns, model, domain, spec["M"], spec.get("sample_limit", 50))
            ns["apply_merged_image_fft_batch"](model, domain, torch.zeros((50, spec["M"], spec["M"]), dtype=torch.float64), plan).cpu()
            storage, sizes = point_storage(ns, plan, model)
            phase.update(mapping_cached=bool(plan["mapping_cached"]), mapping_bytes=plan["cp4_mapping_bytes"],
                         subbatch_size=plan["max_sample_batch"], cache_fallback_reason=plan["cp4_cache_fallback_reason"],
                         storage_breakdown_bytes=sizes)
        elif spec["method"] == "B2c":
            plan = sw.build_system(sw.Geometry.from_domain(domain), spec["M"])
            storage = plan["storage_bytes"] / 2**20
            phase = dict(assembly_s=plan["assembly_time_s"], factor_s=plan["factor_time_s"])
        elif spec["method"] in ("M", "M+I"):
            plan = a3.mfs_plan(ns, spec["domain"], spec["N_s"], spec["eta"], M=spec["evaluation_grid_M"])
            storage, sizes = point_storage(ns, plan)
            phase = dict(rank=plan["factor"]["rank"], cond_A=plan["factor"]["cond_A"], storage_breakdown_bytes=sizes)
        else:
            targets = a3.target_points(ns, spec["domain"], spec["evaluation_grid_M"])
            if spec.get("backend") == POINT_ORIGINAL:
                plan = dict(targets=targets)
            else:
                plan = kernels.point_plan(ns, model, targets)
            storage, sizes = point_storage(ns, plan, model)
            phase = dict(source_subbatch_size=plan.get("source_batch", 8),
                         image_count=plan.get("image_count", len(model.alpha[1:]) // (model.q**2)),
                         receiver_count=len(targets), storage_breakdown_bytes=sizes)
        cp.sync()
        elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**30
    if peak > 7:
        raise MemoryError(f"Cold peak {peak:.3f} GiB exceeds budget")
    write(destination, dict(**spec, setup_s=elapsed, fit_s=fit_s, offline_s=fit_s + elapsed,
                             coefficient_relative_gap_to_frozen=coefficient_gap,
                             storage_MiB=storage, persistent_mib=storage,
                             cold_peak_gib=peak, cold_peak_rss_gib=memory.peak_bytes / 2**30,
                             pid=os.getpid(), threads=8, precision="float64", **phase))


def run_child(path, mode, spec, destination, suffix=""):
    log = path / "logs" / f"{tag(spec)}_{mode}{suffix}.log"
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run([sys.executable, "-u", str(ROOT / "paper1_checkpoint4.py"), mode,
                                "--directory", str(path), "--spec", json.dumps(spec), "--destination", str(destination)],
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        message = log.read_text(encoding="utf-8", errors="replace")[-6000:]
        raise RuntimeError(f"{mode} worker failed, log={log}\n{message}")


def cold_repeats(path, spec):
    base = dict(spec)
    rows = []
    for repeat in range(3):
        destination = path / "cold" / f"{tag(base)}_r{repeat}.json"
        if not destination.exists():
            run_child(path, "cold", base, destination, f"_r{repeat}")
        rows.append(read(destination))
    totals = [r["offline_s"] for r in rows]
    phase = {}
    if spec["method"] in ("L", "LGNN"):
        phase.update(fit_s=float(np.median([r["fit_s"] for r in rows])),
                     fit_samples=[r["fit_s"] for r in rows], setup_samples=[r["setup_s"] for r in rows],
                     coefficient_relative_gap_to_frozen=max(r["coefficient_relative_gap_to_frozen"] for r in rows),
                     offline_origin="three new independent cold fit-plus-preparation workers; frozen test coefficients unchanged")
    else:
        phase.update(offline_origin="three newly measured independent post-import cold workers")
    return dict(A_s=float(np.median(totals)), A_q1_s=float(np.percentile(totals, 25)),
                A_q3_s=float(np.percentile(totals, 75)), A_repeats=3, offline_repeats=3,
                storage_MiB=max(r["storage_MiB"] for r in rows), persistent_mib=max(r["persistent_mib"] for r in rows),
                cold_peak_allocated_MiB=max(r["cold_peak_gib"] for r in rows) * 1024,
                offline_peak_rss_gib=max(r["cold_peak_rss_gib"] for r in rows),
                cold_files=[str((path / "cold" / f"{tag(base)}_r{i}.json").relative_to(path)) for i in range(3)], **phase)


def tune_b1(path, ns, spec):
    destination = path / "chunks" / f"{tag(spec)}_tune_lock.json"
    if destination.exists():
        return read(destination)["eta"]
    fields = load_fields(path, ns, spec["domain"], spec["M"], tuning=True)
    records = []
    for eta in ns["G47_WP2_ETA"]:
        plan = None
        try:
            plan = make_b1(ns, spec["domain"], spec["M"], spec["N_s"], eta)
            prediction = ns["g47_mfs_predict"](torch.as_tensor(fields["f"]), plan, ns["DOMAINS"][spec["domain"]]).cpu().numpy()
            error = c3.scalar_errors(prediction, fields["u"], fields["mask"].astype(bool))
            records.append(dict(**spec, eta=float(eta), E_mean_tune=float(error.mean()), status="ok"))
        except Exception as exception:
            records.append(dict(**spec, eta=float(eta), E_mean_tune=None, status="failed", error=repr(exception)))
        finally:
            del plan
            cp.release()
    pd.DataFrame(records).to_csv(destination.with_suffix(".csv"), index=False)
    valid = [r for r in records if r["status"] == "ok"]
    if not valid:
        raise RuntimeError("All independent eta tuning trials failed")
    eta = min(valid, key=lambda x: (x["E_mean_tune"], x["eta"]))["eta"]
    write(destination, dict(eta=eta, locked_at=now(), tuning_seed=20260925, tuning_count=5,
                           test_fields_opened=False, trials=records))
    return eta


def common_row(spec, measured, cold):
    return dict(**spec, **measured, **cold, status="ok", protocol=PROTOCOL, precision="float64", cpu_threads=8,
                device="CPU" if spec["method"] in ("B2", "B2c") else "GPU", headline_eligible=True,
                accepted_measurement=False, session_id=f"{datetime.now().strftime('%Y%m%dT%H%M%S')}_{os.getpid()}")


def g1_online(path, spec):
    require_idle()
    ns = scope(path)
    spec = dict(spec)
    if spec["method"] == "B1":
        spec["eta"] = tune_b1(path, ns, spec)
    # Tuning was locked before any test-field access.
    cold = cold_repeats(path, spec)
    domain = ns["DOMAINS"][spec["domain"]]
    data = load_fields(path, ns, domain.name, spec["M"])
    source = torch.as_tensor(data["f"], dtype=torch.float64)
    if spec["method"] == "B1":
        plan = make_b1(ns, domain.name, spec["M"], spec["N_s"], spec["eta"])
        call = lambda: ns["g47_mfs_predict"](source, plan, domain).cpu()
    else:
        plan = ns["g47_b2_build"](cp.mfs_geometry(domain), spec["M"])
        call = lambda: ns["g47_b2_predict"](source, plan)
    pred = call().numpy()
    error = c3.scalar_errors(pred, data["u"], data["mask"].astype(bool))
    label = tag(spec)
    measured = timing(path, label, call, 50, spec["method"] == "B1")
    pd.DataFrame(dict(query_index=np.arange(50), rel_l2_error=error)).to_csv(path / "chunks" / f"{label}_errors.csv", index=False)
    row = common_row(spec, measured, cold)
    row.update(E_mean=float(error.mean()), E_median=float(np.median(error)), E_max=float(error.max()),
               backend="WP2-FFT-MFS-unchanged" if spec["method"] == "B1" else "WP2-SW-LU-unchanged",
               receiver_count=int(data["mask"].sum()),
               eta_locked_on_tune=spec.get("eta"), basis_stored=plan.get("basis_stored"),
               notes="Unchanged WP2 algorithms; 50 frozen test loads; native cell-centre L2; eta never selected on tests")
    row["T_50_s"] = row["A_s"] + 50 * row["b_s"]
    return row


def matched_comparisons(path):
    accepted = pd.read_csv(path / "inputs/accepted/wp2c.csv")
    fresh = pd.read_csv(path / "wp2d.csv")
    accepted["measurement_origin"] = "accepted_checkpoint3"
    fresh["measurement_origin"] = "checkpoint4"
    distributed = pd.concat([accepted, fresh], ignore_index=True)
    for field in ("A_s", "E_mean", "b_s", "b_median_s", "storage_MiB"):
        if field not in distributed:
            distributed[field] = np.nan
        distributed[field] = pd.to_numeric(distributed[field], errors="coerce")
    distributed["b_s"] = distributed.b_s.combine_first(distributed.b_median_s)
    valid = distributed[distributed.status.eq("ok") & distributed.A_s.notna() & distributed.b_s.notna()]
    targets = valid[valid.method.eq("LGNN") & valid.backend.isin((c3.MERGED, CACHED))].copy()
    targets["target_key"] = targets.apply(lambda r:f"{r.domain}_q{int(r.q)}_K{int(r.K)}_M{int(r.M)}",axis=1)
    targets["cached_priority"] = targets.backend.eq(CACHED).astype(int)
    targets = targets.sort_values("cached_priority").drop_duplicates("target_key",keep="last")
    pairs = []
    for _, target in targets.iterrows():
        for method in ("B1", "B2"):
            pool = valid[valid.domain.eq(target.domain) & valid.method.eq(method) & (valid.E_mean <= target.E_mean)]
            for queries in (1, 50, 1000):
                rec = dict(problem="distributed", domain=target.domain, target_key=target.target_key,
                           target_q=target.q, target_K=target.K, target_M=target.M, target_E_mean=target.E_mean,
                           comparison_method=method, cost_selection_N_query=queries,
                           target_A_s=target.A_s, target_b_s=target.b_s, target_storage_MiB=target.storage_MiB)
                if pool.empty:
                    rec.update(status="no measured comparable-accuracy configuration")
                else:
                    selected = pool.loc[(pool.A_s + queries*pool.b_s).idxmin()]
                    crossing, interpretation = kernels.crossing(target.A_s,target.b_s,selected.A_s,selected.b_s)
                    rec.update(status="matched", comparator_M=selected.M, comparator_N_s=selected.N_s,
                        comparator_eta=selected.eta, comparator_E_mean=selected.E_mean,
                        comparator_A_s=selected.A_s, comparator_b_s=selected.b_s,
                        comparator_storage_MiB=selected.storage_MiB, comparator_device=selected.device,
                        target_total_s=target.A_s+queries*target.b_s,
                        comparator_total_s=selected.A_s+queries*selected.b_s,
                        N_crossing=crossing, crossing_interpretation=interpretation)
                pairs.append(rec)
    pd.DataFrame(pairs).to_csv(path / "matched_distributed_costs.csv",index=False)
    timings = pd.read_csv(path / "wp1b_timings.csv")
    point_rows = []
    for _, row in timings.iterrows():
        method = "M+I" if row.method in ("MI", "M+I") else row.method
        suffix = "MI" if method == "M+I" else method
        filename = path / f"wp1b_pointload_{suffix}.csv"
        if not filename.exists() or pd.isna(row.get("A_s")) or pd.isna(row.get("b_s")):
            continue
        fields = pd.read_csv(filename)
        fields = fields[fields.domain.eq(row.domain)]
        for key in ("q", "K", "eta", "M", "evaluation_grid_M"):
            if key in fields and pd.notna(row.get(key)):
                fields = fields[pd.to_numeric(fields[key],errors="coerce").eq(float(row[key]))]
        ns_count = row.get("N_s", row.get("Ns"))
        if pd.isna(ns_count):
            ns_count = row.get("Ns")
        if pd.notna(ns_count) and "N_s" in fields:
            fields = fields[pd.to_numeric(fields.N_s,errors="coerce").eq(float(ns_count))]
        if pd.notna(row.get("backend")) and "backend" in fields:
            fields = fields[fields.backend.eq(row.backend)]
        if len(fields) != 1000:
            continue
        raw = fields.err_corrector_discrepancy.combine_first(fields.err_corrector) if "err_corrector_discrepancy" in fields else fields.err_corrector
        values = pd.to_numeric(raw,errors="coerce")
        if values.notna().sum() != 1000:
            continue
        record = row.to_dict()
        record.update(method=method,N_s=ns_count,corrector_median=float(values.median()),corrector_p95=float(values.quantile(.95)))
        point_rows.append(record)
    point = pd.DataFrame(point_rows)
    point.to_csv(path / "point_accuracy_cost_catalogue.csv",index=False)
    result = []
    if len(point):
        for _, target in point[point.method.eq("L")].iterrows():
            for method in ("B2c", "M", "M+I"):
                pool = point[point.domain.eq(target.domain) & point.method.eq(method) & point.evaluation_grid_M.eq(target.evaluation_grid_M)
                    & (point.corrector_median <= target.corrector_median) & (point.corrector_p95 <= target.corrector_p95)]
                rec = dict(domain=target.domain, target_q=target.q,target_K=target.K,
                    evaluation_grid_M=target.evaluation_grid_M,target_backend=target.get("backend"),
                    target_median=target.corrector_median,target_p95=target.corrector_p95,
                    target_A_s=target.A_s,target_b_s=target.b_s,comparison_method=method,cost_selection_N_query=1000)
                if pool.empty:
                    rec["status"] = "no measured configuration passes both median and p95"
                else:
                    selected = pool.loc[(pool.A_s + 1000*pool.b_s).idxmin()]
                    crossing, interpretation = kernels.crossing(target.A_s,target.b_s,selected.A_s,selected.b_s)
                    rec.update(status="matched", comparator_M=selected.M,comparator_N_s=selected.N_s,comparator_eta=selected.eta,
                        comparator_median=selected.corrector_median,comparator_p95=selected.corrector_p95,
                        comparator_A_s=selected.A_s,comparator_b_s=selected.b_s,
                        target_total_s=target.A_s+1000*target.b_s,comparator_total_s=selected.A_s+1000*selected.b_s,
                        comparator_storage_MiB=selected.get("persistent_mib"),comparator_device=selected.device,
                        N_crossing=crossing,crossing_interpretation=interpretation)
                result.append(rec)
    pd.DataFrame(result).to_csv(path / "matched_point_costs.csv",index=False)


def g2_online(path, spec):
    require_idle()
    cold = cold_repeats(path, spec)
    ns = scope(path)
    model = c3.model_data(path, spec, ns)
    domain = ns["DOMAINS"][spec["domain"]]
    data = load_fields(path, ns, domain.name, spec["M"])
    source = torch.as_tensor(data["f"], dtype=torch.float64)
    plan = kernels.cached_fft_plan(ns, model, domain, spec["M"])
    def call():
        return (ns["apply_merged_image_fft_batch"](model, domain, source, plan) * plan["domain_mask"]).cpu()
    prediction = call().numpy()
    error = c3.scalar_errors(prediction, data["u"], data["mask"].astype(bool))
    measured = timing(path, tag(spec), call, 50, True)
    details = c3.plan_details(ns, model, plan, spec, c3.MERGED)
    accepted = pd.read_csv(path / "inputs/accepted/wp2c.csv")
    previous = accepted[(accepted.domain == spec["domain"]) & (accepted.q == spec["q"]) & (accepted.K == spec["K"]) & (accepted.M == spec["M"]) & (accepted.backend == c3.MERGED)]
    row = common_row(spec, measured, cold)
    row.update(details)
    row.update(backend=CACHED, mapping_cache_limit_MiB=7 * 1024, mapping_bytes=plan["cp4_mapping_bytes"],
               mapping_cached=bool(plan["mapping_cached"]), cache_fallback_reason=plan["cp4_cache_fallback_reason"],
               E_mean=float(error.mean()), E_median=float(np.median(error)), E_max=float(error.max()),
               frozen_coefficients_sha256=digest(cp.model_path(path, spec["domain"], spec["q"], spec["K"])),
               notes="Unchanged alpha/image rules/self integral; mapping includes every image; storage includes cached destinations and weights")
    if len(previous) == 1:
        prior = previous.iloc[0]
        row.update(previous_b_s=float(prior.b_median_s), previous_mapping_cached=None if pd.isna(prior.mapping_cached) else bool(prior.mapping_cached),
                   previous_E_mean=float(prior.E_mean), E_mean_change=float(error.mean() - prior.E_mean),
                   online_speed_ratio=float(prior.b_median_s / row["b_s"]))
    if not plan["mapping_cached"]:
        row["memory_status"] = "mapping could not fit; uncached fallback explicitly retained"
    else:
        row["memory_status"] = "cached mapping plus actual timed query within 7 GiB"
    row["T_50_s"] = row["A_s"] + 50 * row["b_s"]
    pd.DataFrame(dict(query_index=np.arange(50), rel_l2_error=error)).to_csv(path / "chunks" / f"{tag(spec)}_errors.csv", index=False)
    return row


def point_inputs(path, ns, name, receiver):
    xi = pd.read_csv(path / "sources" / f"{name}_test.csv")[["xi_x", "xi_y"]].to_numpy()
    target = a3.target_points(ns, name, receiver)
    reference, free = a3.exact_reference(SOURCE, ns, name, xi, M=receiver)
    if reference.shape != (1000, len(target)):
        raise AssertionError("Reference receiver/source layout mismatch")
    return xi, target, reference, free


def g3_online(path, spec):
    require_idle()
    cold = cold_repeats(path, spec)
    ns = scope(path)
    receiver = spec["evaluation_grid_M"]
    xi, target, reference, free = point_inputs(path, ns, spec["domain"], receiver)
    measured_extra = {}
    if spec["method"] == "B2c":
        system = sw.build_system(sw.Geometry.from_domain(ns["DOMAINS"][spec["domain"]]), spec["M"])
        call = lambda: sw.predict(system, xi, target)
        gpu = False
        measured_extra.update(interpolation="identity" if sw.interpolation_plan(system, target)["identity"] else "bilinear with SW-cut ghosts", online_scope="RHS + reused LU solve + interpolation + analytic Phi add-back")
    elif spec["method"] in ("M", "M+I"):
        plan = a3.mfs_plan(ns, spec["domain"], spec["N_s"], spec["eta"], M=receiver)
        call = lambda: cp.mfs_predict(plan, xi, spec["domain"], mirrors=spec["method"] == "M+I")
        gpu = True
        measured_extra.update(rank=plan["factor"]["rank"], cond_A=plan["factor"]["cond_A"],
                              online_scope="Source boundary potential + fixed-factor coefficient solve + field matrix product + Phi/image terms + transfers")
    else:
        model = c3.model_data(path, spec, ns)
        gpu = True
        if spec["backend"] == POINT_ORIGINAL:
            call = lambda: cp.lgnn_points(ns, model, target, xi)
            measured_extra.update(online_scope="Accepted receiver/source subbatching with all image terms vectorized; per-source GEMV loop retained")
        else:
            plan = kernels.point_plan(ns, model, target)
            call = lambda: kernels.point_predict(plan, xi)
            measured_extra.update(source_subbatch_size=plan["source_batch"], image_count=plan["image_count"],
                online_scope="All image and receiver terms per source subbatch + one bmm; H2D/D2H; no FFT")
            audit_count = min(25, len(xi))
            old = cp.lgnn_points(ns, model, target, xi[:audit_count]).numpy()
            new = kernels.point_predict(plan, xi[:audit_count]).numpy()
            difference = np.linalg.norm(new - old, axis=1) / np.linalg.norm(reference[:audit_count] - free[:audit_count], axis=1)
            measured_extra.update(original_max_corrector_normalized_gap=float(difference.max()),
                                  original_max_absolute_gap=float(np.max(np.abs(new - old))),
                                  original_oracle_source_count=audit_count)
            if difference.max() > 1e-7:
                raise AssertionError("Batched tensor evaluation changes the Green field beyond the equivalence tolerance")
    prediction = np.asarray(call())
    records = a3.metric_records(ns, spec["domain"], xi, target, reference, free, prediction,
                               **{k: v for k, v in spec.items() if k != "domain"})
    pd.DataFrame(records).to_csv(path / "chunks" / f"{tag(spec)}_points.csv", index=False)
    measured = timing(path, tag(spec), call, 1000, gpu)
    row = common_row(spec, measured, cold)
    row.update(measured_extra)
    row.update(receiver_count=len(target), corrector_median=float(np.median([r["err_corrector"] for r in records])),
               corrector_p95=float(np.percentile([r["err_corrector"] for r in records], 95)),
               online_source_count=1000, alpha_mode="cellwise" if spec["method"] == "L" else None)
    row["T_1000_s"] = row["A_s"] + 1000 * row["b_s"]
    return row


def g4(path):
    require_idle()
    ns = scope(path)
    rows = []
    for name, q, K in (("circle", 16, 3), ("triangle", 16, 5), ("square", 16, 3), ("square", 1, 3)):
        xi, target, reference, free = point_inputs(path, ns, name, 128)
        model = c3.model_data(path, dict(domain=name, q=q, K=K), ns)
        predicted = kernels.point_predict(kernels.point_plan(ns, model, target), xi).numpy()
        rows.extend(a3.metric_records(ns, name, xi, target, reference, free, predicted,
                    method="L", q=q, K=K, M=128, evaluation_grid_M=128, stage="G4", backend="evaluation-only-nearfield"))
        cp.release()
    pd.DataFrame(rows).to_csv(path / "chunks/G4_nearfield_points.csv", index=False)
    return dict(stage="G4", method="evaluation-only", status="ok", rows=len(rows),
                notes="No training or quadrature changed; nearfield uses receiver distance <=11.72 and the Green norm on those same receivers")


def reference_array(ns, name, sources, modes, receiver=128):
    domain = ns["DOMAINS"][name]
    _, mask = cp.point_grid(ns, domain, receiver)
    values = cp.square_reference_grid(ns, domain, sources, M=receiver, terms=modes)
    if name == "triangle":
        values -= cp.square_reference_grid(ns, domain, 500 - sources[:, ::-1], M=receiver, terms=modes)
    return values[:, mask]


def g5(path):
    require_idle()
    ns = scope(path)
    records = []
    for name in ("square", "triangle"):
        full = pd.read_csv(path / "sources" / f"{name}_test.csv")
        distance, face = a3.edge_metadata(sw.Geometry.from_domain(ns["DOMAINS"][name]), full[["xi_x", "xi_y"]].to_numpy())
        near = full[(distance > 0) & (distance <= 2)].copy()
        corner = pd.read_csv(path / "sources" / f"{name}_corners.csv")
        for label, frame in (("test_0_2", near), ("corner", corner)):
            points = frame[["xi_x", "xi_y"]].to_numpy()
            if not len(points):
                continue
            target = a3.target_points(ns, name)
            coarse = reference_array(ns, name, points, 1024)
            fine = reference_array(ns, name, points, 2048)
            free = sw.free_field(target, points)
            difference = fine - coarse
            radii = np.linalg.norm(target[None] - points[:, None], axis=-1)
            mask = radii > 11.72
            den = np.linalg.norm(coarse - free, axis=1)
            corrector = np.linalg.norm(difference, axis=1) / den
            green = np.linalg.norm(difference, axis=1) / np.linalg.norm(coarse, axis=1)
            masked = np.linalg.norm(np.where(mask, difference, 0), axis=1) / np.linalg.norm(np.where(mask, coarse, 0), axis=1)
            for i, (_, source) in enumerate(frame.iterrows()):
                rec = dict(domain=name, source_set=label, source_index=int(source.get("source_index", i)),
                           xi_x=points[i, 0], xi_y=points[i, 1], evaluation_grid_M=128,
                           low_modes=1024, high_modes=2048, receiver_count=len(target),
                           corrector_reference_difference=float(corrector[i]),
                           green_reference_difference=float(green[i]), masked_reference_difference=float(masked[i]),
                           max_absolute_reference_difference=float(np.max(np.abs(difference[i]))),
                           status="measured reference difference; not a certified error bound")
                if label == "corner":
                    rec.update(vertex_id=source.get("vertex_id", source.get("vertex", None)),
                               d_over_h=source.get("d_over_h"),
                               angle_deg=source.get("angle_deg", float(source.get("angle_rad", np.nan))*180/np.pi))
                else:
                    original = int(source.source_index)
                    rec.update(distance_to_boundary=float(distance[original]), edge_on_box_face=bool(face[original]))
                records.append(rec)
            del coarse, fine, free, difference
            cp.release()
    pd.DataFrame(records).to_csv(path / "reference_floor.csv", index=False)
    return dict(stage="G5", method="reference-only", status="ok", rows=len(records),
                notes="Same single-index separated series and axis-selection convention; only truncation 1024 -> 2048 changed")


def case_worker(path, spec, destination):
    require_idle()
    if spec["stage"] == "G1":
        row = g1_online(path, spec)
    elif spec["stage"] == "G2":
        row = g2_online(path, spec)
    elif spec["stage"] == "G3":
        row = g3_online(path, spec)
    elif spec["stage"] == "G4":
        row = g4(path)
    else:
        row = g5(path)
    write(destination, row)


def update_status(path):
    rows = []
    expected = {"G1": len(g1_specs()), "G2": len(g2_specs()), "G3": len(g3_specs()), "G4": 1, "G5": 1}
    for name, count in expected.items():
        results = [read(file) for file in (path / "chunks").glob(f"stage{name}_*_result.json")]
        ok = sum(row.get("status") == "ok" for row in results)
        rows.append(dict(item=name, status="delivered" if ok == count else ("partial" if results else "not_run"),
                         completed=ok, requested=count, reason="Complete" if ok == count else "Pending cases or preserved failures; see logs and chunks"))
    rows.extend([dict(item="G6", status="delivered", reason="Author ORCID supplied; CRediT roles explicitly confirmed"),
                 dict(item="G7", status="not_run", reason="Supervisor explicitly requires waiting for consolidated figure list"),
                 dict(item="G8", status="delivered", reason="F6 and Figure16 closed; old figures retained without Origin export")])
    pd.DataFrame(rows).to_csv(path / "delivery_status.csv", index=False)
    return rows


def refresh(path):
    result_files = sorted((path / "chunks").glob("*_result.json"))
    results = [read(file) for file in result_files]
    distributed = [row for row in results if row.get("stage") in ("G1", "G2")]
    schema = list(pd.read_csv(path / "inputs/accepted/wp2c.csv", nrows=0).columns)
    frame = pd.DataFrame(distributed)
    for key in schema:
        if key not in frame:
            frame[key] = np.nan
    frame = frame.reindex(columns=schema + [key for key in frame if key not in schema])
    frame.to_csv(path / "wp2d.csv", index=False)
    trials = sorted((path / "chunks").glob("*_tune_lock.csv"))
    if trials:
        pd.concat([pd.read_csv(file) for file in trials], ignore_index=True).to_csv(path / "wp2d_tuning.csv", index=False)
    timing_old = pd.read_csv(path / "inputs/accepted/wp1b_timings.csv")
    timing_old["measurement_origin"] = "accepted_checkpoint3"
    timing_old["evaluation_grid_M"] = timing_old.evaluation_grid_M.fillna(timing_old.M) if "evaluation_grid_M" in timing_old else timing_old.M
    timing_new = pd.DataFrame([row for row in results if row.get("stage") == "G3"])
    pd.concat([timing_old, timing_new], ignore_index=True).to_csv(path / "wp1b_timings.csv", index=False)
    point_files = sorted((path / "chunks").glob("*_points.csv"))
    point_new = pd.concat([pd.read_csv(file) for file in point_files], ignore_index=True) if point_files else pd.DataFrame()
    all_points = []
    for original in (path / "inputs/accepted").glob("wp1b_pointload_*.csv"):
        prior = pd.read_csv(original)
        suffix = original.stem.split("_")[-1]
        if "method" not in prior:
            prior["method"] = "M+I" if suffix == "MI" else suffix
        prior["measurement_origin"] = "accepted_checkpoint3"
        prior["evaluation_grid_M"] = prior.evaluation_grid_M.fillna(prior.M) if "evaluation_grid_M" in prior else prior.M
        if suffix == "L" and len(point_new):
            near = point_new[point_new.get("stage", pd.Series(index=point_new.index, dtype=str)).eq("G4")]
            if len(near):
                keys = ["domain", "q", "K", "source_index", "evaluation_grid_M"]
                updates = near[keys + ["err_nearfield"]].drop_duplicates(keys).rename(columns={"err_nearfield":"err_nearfield_cp4"})
                prior = prior.merge(updates, on=keys, how="left")
                if "err_nearfield" not in prior:
                    prior["err_nearfield"] = prior.err_nearfield_cp4
                else:
                    prior["err_nearfield"] = prior.err_nearfield_cp4.combine_first(prior.err_nearfield)
                prior = prior.drop(columns=["err_nearfield_cp4"], errors="ignore")
        additional = point_new[point_new.method.eq("M+I" if suffix == "MI" else suffix)] if len(point_new) else pd.DataFrame()
        extra = additional[~additional.get("stage", pd.Series(index=additional.index, dtype=str)).eq("G4")] if len(additional) else additional
        combined = pd.concat([prior, extra], ignore_index=True)
        combined = reference_annotations(path, combined)
        combined.to_csv(path / original.name, index=False)
        all_points.append(combined)
    if len(point_new) and "B2c" in point_new.method.unique():
        # B2c exists above in accepted data; only create it if it was absent.
        if not (path / "wp1b_pointload_B2c.csv").exists():
            point_new[point_new.method.eq("B2c")].to_csv(path / "wp1b_pointload_B2c.csv", index=False)
    if all_points:
        all_frame = pd.concat(all_points, ignore_index=True)
        keys = [key for key in ("domain", "method", "q", "K", "N_s", "eta", "M", "evaluation_grid_M", "backend", "edge_on_box_face") if key in all_frame]
        for key in keys:
            if key not in all_frame:
                all_frame[key] = np.nan
        all_frame["band"] = pd.cut(all_frame.distance_to_boundary, [0, 2, 5, 15, 60, 250], include_lowest=True).astype(str)
        aggregate = all_frame.copy()
        aggregate["band"] = np.where(aggregate.distance_to_boundary <= 15, "near<=15", "far>15")
        all_frame = pd.concat([all_frame, aggregate], ignore_index=True)
        bands = []
        for group, data in all_frame.groupby(keys + ["band"], dropna=False, observed=True):
            row = dict(zip(keys + ["band"], group))
            row.update(n=len(data), indicative=len(data) < 20)
            for metric in ("err_corrector", "err_masked", "err_abs", "err_nearfield"):
                if metric in data:
                    raw_key = f"{metric}_discrepancy"
                    raw = data[raw_key].combine_first(data[metric]) if raw_key in data else data[metric]
                    value = pd.to_numeric(raw, errors="coerce").dropna()
                    if len(value):
                        row.update({f"{name}_{metric}":float(np.percentile(value, percentile)) for name, percentile in (("median", 50), ("p95", 95), ("maximum", 100))})
                    flag = f"{metric}_reference_limited"
                    if flag in data:
                        row[f"count_reference_limited_{metric}"] = int(data[flag].fillna(False).sum())
            bands.append(row)
        pd.DataFrame(bands).to_csv(path / "wp1b_bands.csv", index=False)
    update_status(path)


def run_cases(path, stage):
    specs = {"G1": g1_specs, "G2": g2_specs, "G3": g3_specs,
             "G4": lambda: [dict(stage="G4", method="nearfield")],
             "G5": lambda: [dict(stage="G5", method="reference_floor")]}[stage]()
    for index, spec in enumerate(specs):
        destination = path / "chunks" / f"{tag(spec)}_result.json"
        if destination.exists() and read(destination).get("status") == "ok":
            continue
        require_idle()
        write(path / "progress.json", dict(status="running", stage=stage, case=index+1, cases=len(specs), spec=spec, updated=now()))
        print(f"[CP4/{stage}] {index+1}/{len(specs)} {spec}", flush=True)
        try:
            run_child(path, "case", spec, destination)
            row = read(destination)
            print(f"[CP4/{stage}] complete b={row.get('b_s')} E={row.get('E_mean',row.get('corrector_median'))}", flush=True)
        except Exception as exception:
            failure = dict(**spec, status="failed", error=repr(exception), traceback=traceback.format_exc(), updated=now())
            write(destination, failure)
            print(f"[CP4/{stage}] preserved failure: {exception}", flush=True)
        refresh(path)
    manifest(path)


def manifest(path):
    rows = []
    for file in sorted(path.rglob("*")):
        if file.is_file() and file.name not in ("manifest.csv", "file_manifest.csv") and not file.name.endswith(".tmp"):
            rows.append(dict(file=str(file.relative_to(path)), bytes=file.stat().st_size, sha256=digest(file)))
    pd.DataFrame(rows).to_csv(path / "manifest.csv", index=False)


def run(path=None, stages=("G1", "G2", "G3", "G4", "G5")):
    path = directory(path)
    require_idle()
    verify(path)
    lock = path / "worker.lock"
    if lock.exists():
        old = read(lock)
        try:
            process = psutil.Process(old["pid"])
            if abs(process.create_time() - old["create_time"]) < 1:
                raise RuntimeError("A checkpoint-4 coordinator is already running")
        except psutil.NoSuchProcess:
            lock.unlink()
    with lock.open("x", encoding="utf-8") as stream:
        json.dump(dict(pid=os.getpid(), create_time=psutil.Process().create_time()), stream)
    try:
        for stage in stages:
            run_cases(path, stage)
        refresh(path)
        matched_comparisons(path)
        report(path)
        status = pd.read_csv(path / "delivery_status.csv")
        complete = status[status.item.isin(("G1", "G2", "G3", "G4", "G5"))].status.eq("delivered").all()
        write(path / "progress.json", dict(status="complete" if complete else "partial_with_failures", updated=now()))
        manifest(path)
    finally:
        lock.unlink(missing_ok=True)
    return path


def markdown(frame):
    text = frame.fillna("").astype(str)
    rows = ["| " + " | ".join(map(str, text.columns)) + " |", "| " + " | ".join(["---"]*len(text.columns)) + " |"]
    rows += ["| " + " | ".join(v.replace("|", "/").replace("\n", " ") for v in row) + " |" for row in text.to_numpy()]
    return "\n".join(rows)


def reference_annotations(path, frame):
    floor_file = path / "reference_floor.csv"
    if not floor_file.exists() or frame.empty:
        return frame
    floors = pd.read_csv(floor_file)
    floors = floors[floors.source_set.eq("test_0_2")]
    columns = {"err_corrector":"corrector_reference_difference", "err_masked":"masked_reference_difference", "err_abs":"max_absolute_reference_difference"}
    updated = frame.copy()
    for metric, reference_column in columns.items():
        if metric not in updated:
            continue
        key = f"{metric}_reference_floor_1024_2048"
        values = floors[["domain", "source_index", reference_column]].rename(columns={reference_column:key})
        updated = updated.merge(values, on=["domain", "source_index"], how="left")
        raw_key = f"{metric}_discrepancy"
        raw = updated[raw_key].combine_first(updated[metric]) if raw_key in updated else updated[metric]
        value = pd.to_numeric(raw, errors="coerce")
        updated[f"{metric}_reference_limited"] = (value <= updated[key]) & updated.evaluation_grid_M.eq(128)
    return updated


def report(path):
    status = pd.read_csv(path / "delivery_status.csv")
    lines = ["# Paper1 Checkpoint 4: Matched-Accuracy Measurements", "", f"Protocol: {PROTOCOL}", "",
             "Checkpoint 3 numerical results are retained unchanged. This run supplies the missing coarse-grid and point-query costs, cached-map timing, nearfield measurements and the reference-truncation audit. No new figure work or Geo-FNO training was performed.", "",
             "## Status", "", markdown(status), "",
             "## Cost Protocol", "", "Online values are medians and quartiles of twenty host-to-host full-query batch averages after three warmups. CUDA synchronization brackets every GPU timing. CPU threading is fixed to eight; real arithmetic is float64 and TF32 is disabled. Offline costs use three new independent cold Python processes and include fitting and preparation. Seeded LGNN fits are repeated solely for cost measurement and compared against the frozen coefficients; all test fields use those frozen coefficients, never a newly selected fit.", "",
             "## Accuracy", "", "Distributed rows retain the native-grid WP2 error definition over the same fifty continuous loads. Point-source rows use the original thousand physical positions and an explicitly identified M128 or M64 receiver grid. Both the median and p95 corrector discrepancy must pass for a point-source matched-accuracy comparison; mean relative L2 controls distributed matching.", "",
             "## Configuration Count", "", "G2's sentence says eleven configurations, but its explicit list contains twelve, including square q1 K3 M512. All twelve enumerated configurations are handled and archived; no row is silently omitted.", "",
             "## Scope", "", "The additional LGNN point path changes only tensor execution, not coefficients, source locations, image family or arithmetic precision. Source subbatches bound memory; every image term and receiver is evaluated. The reference-floor check compares identical separated-series conventions at 1024 and 2048 modes; their difference is an empirical resolution indicator, not a certified exact-solution error bound.", "",
             "G7 figure work remains on hold. G8 F6 and Figure16 are closed and the old figures stay unchanged. Author ORCID and confirmed CRediT roles are in AUTHOR_INFORMATION_EN.md."]
    for filename,title,columns in (
        ("wp2d.csv","New Distributed Measurements",["stage","domain","method","q","K","M","N_s","eta","E_mean","E_max","A_s","b_median_s","b_q1_s","b_q3_s","storage_MiB","mapping_cached","status"]),
        ("wp1b_timings.csv","New Point-Query Measurements",["domain","method","q","K","N_s","M","evaluation_grid_M","corrector_median","corrector_p95","A_s","b_s","b_q1_s","b_q3_s","persistent_mib","backend","status"]),
    ):
        file = path / filename
        if file.exists():
            frame = pd.read_csv(file)
            if "stage" in frame:
                frame = frame[frame.stage.notna()]
            if len(frame):
                frame = frame[[key for key in columns if key in frame]].copy()
                for key in frame.select_dtypes(include="number"):
                    frame[key] = frame[key].map(lambda x:"" if pd.isna(x) else f"{x:.6g}")
                lines += ["","## "+title,"","A and b are in seconds; persistent storage is in MiB. Raw arrays retain the unrounded measurements.","",markdown(frame)]
    for filename,title in (("matched_distributed_costs.csv","Distributed Matched-Accuracy Selection"),("matched_point_costs.csv","Point Matched-Accuracy Selection")):
        file = path / filename
        if file.exists() and file.stat().st_size > 2:
            frame = pd.read_csv(file)
            if filename.startswith("matched_distributed"):
                frame = frame[frame.cost_selection_N_query.eq(50)]
            columns = [key for key in ("domain","target_key","target_q","target_K","evaluation_grid_M","comparison_method","status",
                "comparator_M","comparator_N_s","comparator_E_mean","comparator_median","comparator_p95",
                "target_A_s","target_b_s","comparator_A_s","comparator_b_s","target_total_s","comparator_total_s","N_crossing") if key in frame]
            lines += ["","## "+title,"","Selection minimizes measured A + N_query b among the tested configurations that pass the stated accuracy rule, not among all possible configurations. Cost-line crossings use reported batch means; they are not tests of statistically stable speed superiority.","",markdown(frame[columns])]
    if (path / "reference_floor.csv").exists():
        frame = pd.read_csv(path / "reference_floor.csv")
        grouped = frame.groupby(["domain","source_set"]).agg(samples=("source_index","size"),
            median_corrector_gap=("corrector_reference_difference","median"),max_corrector_gap=("corrector_reference_difference","max"))
        lines += ["","## Reference Truncation Audit","",markdown(grouped.reset_index()),"",
            "Per-source reference-limited flags are added without changing the reported raw discrepancies. They only apply at the audited M128 receivers and source positions. The two truncations do not certify convergence to an exact Green function."]
    lines += ["","## Point Execution Audit","",
        "The accepted LGNN point evaluator already forms all image terms simultaneously. Its remaining loops are over source and receiver subbatches, followed by per-source matrix-vector products. The additional tensor path keeps all receivers in a memory-bounded source subbatch and replaces those products by a batched matrix product. This is an execution change, not a change in approximation space. In contrast, a fixed-MFS field basis is cached offline: it need not reconstruct every logarithmic image potential for every moved source, which explains why equal term counts do not imply equal online costs."]
    (path / "CHECKPOINT4_RESULTS_EN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def status(path=None):
    path = directory(path)
    print("Run directory:", path)
    print(json.dumps(read(path / "progress.json"), indent=2))
    print(pd.read_csv(path / "delivery_status.csv").to_string(index=False))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "run", "case", "cold", "status", "refresh"))
    parser.add_argument("--directory")
    parser.add_argument("--spec")
    parser.add_argument("--destination")
    parser.add_argument("--stages", nargs="+", default=["G1", "G2", "G3", "G4", "G5"])
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.directory)
    else:
        path = directory(args.directory)
        if args.command == "run":
            run(path, args.stages)
        elif args.command == "case":
            case_worker(path, read_spec := json.loads(args.spec), Path(args.destination))
        elif args.command == "cold":
            cold_worker(path, json.loads(args.spec), Path(args.destination))
        elif args.command == "refresh":
            refresh(path)
            matched_comparisons(path)
            report(path)
            manifest(path)
        else:
            status(path)
