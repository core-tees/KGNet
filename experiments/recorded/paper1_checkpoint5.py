"""Paper 1 checkpoint 5: immutable-reference rescoring and settling runs.

Each numerical case runs in its own process. Accepted CP3/CP4 are read-only.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "8"
os.environ.setdefault("MPLBACKEND", "Agg")
import argparse
import hashlib
import importlib.util
import json
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

if __name__ == "__main__":
    # Workers and their imported helpers must share the same pause exception.
    sys.modules["paper1_checkpoint5"] = sys.modules[__name__]

import numpy as np
import pandas as pd
import psutil
import torch
import paper1_checkpoint4 as c4
import paper1_checkpoint2 as c2
import paper1_checkpoint3 as c3
import paper1_cp3_point_addendum as point
import paper1_cp3_sw_point as sw
import paper1_cp4_sw_interpolation as interpolation
import paper1_cp3_point_geofno as gf

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "paper1_checkpoint5/requirements"
CP4 = ROOT / "paper1_checkpoint4_results/20261006_184904"
CP3 = c4.SOURCE
CP2 = c3.CP2
LATEST = ROOT / "paper1_checkpoint5_latest.json"
PROTOCOL = "review-v7-paper1-20261007"
ITEMS = ("E5a", "E5b", "E5c", "E5d", "E3.1", "E3.2", "E1", "E2", "E4")
CONFIG_KEYS = ("domain", "q", "K", "N_s", "eta", "M", "evaluation_grid_M", "backend")


class CheckpointPause(Exception):
    pass


def read(file):
    return json.loads(Path(file).read_text(encoding="utf-8"))


def write(file, value):
    file=Path(file)
    file.parent.mkdir(parents=True,exist_ok=True)
    temporary=file.with_name(file.name+f".{os.getpid()}.{time.time_ns()}.tmp")
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,
                         default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding="utf-8")
    for attempt in range(10):
        try:
            temporary.replace(file)
            break
        except PermissionError:
            if attempt==9: raise
            time.sleep(.05)


def directory(path=None):
    return Path(path or read(LATEST)["directory"]).resolve()


def stamp():
    return datetime.now().isoformat(timespec="seconds")


def set_status(path, item, state, reason):
    write(path / "status" / f"{item}.json", dict(item=item, status=state, reason=reason, updated=stamp()))
    status(path)


def status(path=None):
    path = directory(path)
    rows = []
    for item in ITEMS:
        file = path / "status" / f"{item}.json"
        rows.append(read(file) if file.exists() else dict(item=item, status="not_run", reason="Pending in teacher-specified order"))
    frame = pd.DataFrame(rows)
    frame.to_csv(path / "delivery_status.csv", index=False)
    lines = ["# Checkpoint 5 Results", "", f"Updated: {stamp()}", "",
             "Protocol: " + PROTOCOL + ". Accepted checkpoint-3/4 inputs are unchanged.", "",
             "| Item | Status | Detail |", "|---|---|---|"]
    lines += [f"| {r['item']} | {r['status']} | {r['reason'].replace('|', ';')} |" for r in rows]
    lines += ["", "## Interpretation", "",
              "Paper 1's main comparison class is learned Green functions and neural operators (Engineering with Computers). The settling classical comparisons are retained for the companion project and the compact disclosure appendix.", "",
              "Theta scores are discrepancies against the supplied closed-form reference, not certified continuum error bounds. Old series-based scores are retained alongside them. Matched selections require the specified accuracy criterion before comparing costs.", "",
              "The Sun gate uses the author's original loss, FP64, width 40, depth 3, AdamW, sample counts and all 30,000 epochs. Resume scaffolding preserves optimizer, scheduler and random states; it does not add early stopping. E3.2 is prohibited if the retraining gate fails.", "",
              "No figures, public repository, DOI or uploads have been created. Author identifiers are recorded in the E4 coverage and author-information files.", ""]
    check = path / "theta_check.json"
    if check.exists():
        values = read(check)
        lines += ["## Supplied Reference Checks", "",
                  f"Theta versus mpmath, maximum relative discrepancy: {values['1_theta_vs_mpmath_max_rel_err']:.8e}.",
                  f"Maximum absolute Dirichlet boundary values: square {values['2_boundary_max_abs_G_square']:.8e}; triangle {values['2_boundary_max_abs_G_triangle']:.8e}.",
                  "The finite-difference Laplacian diagnostic is at its documented roundoff floor; it is not a certified error bound.", ""]
    distributed = path / "wp2e.csv"
    if distributed.exists():
        measured = pd.read_csv(distributed, low_memory=False)
        lines += [f"New distributed cost rows currently saved: {len(measured)} (expected 40). Individual raw timing arrays and independent cold-worker records are retained.", ""]
    progress = path / "e3_sun/progress.json"
    if progress.exists():
        lines += ["## Original Sun Training Progress", "", "```json", json.dumps(read(progress), indent=2), "```", ""]
    report_fragment=path / "report_sections_EN.md"
    if report_fragment.exists():
        lines += [report_fragment.read_text(encoding="utf-8")]
    (path / "CHECKPOINT5_RESULTS_EN.md").write_text("\n".join(lines), encoding="utf-8")
    return frame


def prepare(path=None):
    if path is None and LATEST.exists():
        return directory()
    path = Path(path or ROOT / "paper1_checkpoint5_results" / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    path.mkdir(parents=True, exist_ok=True)
    for name in ("inputs/cp1", "inputs/cp2", "inputs/cp3", "inputs/cp4", "inputs/requirements", "code/reference", "models", "sources", "references", "fields", "chunks", "cold", "timings", "logs", "status", "e3_sun", "config"):
        (path / name).mkdir(parents=True, exist_ok=True)
    if not (path / "failures.csv").exists():
        pd.DataFrame(columns=["stage", "method", "domain", "status", "error", "log"]).to_csv(path / "failures.csv", index=False)
    if not (path / "config.json").exists():
        for source, label in ((CP2, "cp2"), (CP3, "cp3"), (CP4, "cp4")):
            for file in source.glob("*.csv"):
                shutil.copy2(file, path / "inputs" / label / file.name)
        for file in (CP4 / "inputs/cp1").glob("loads_*.json"):
            shutil.copy2(file, path / "inputs/cp1" / file.name)
        for file in (CP4 / "models").glob("*.pt"):
            shutil.copy2(file, path / "models" / file.name)
        for file in (CP4 / "sources").glob("*.csv"):
            shutil.copy2(file, path / "sources" / file.name)
        for file in INPUT.glob("checkpoint5*"):
            shutil.copy2(file, path / "inputs/requirements" / file.name)
        for file in (INPUT / "reference").glob("*.py"):
            shutil.copy2(file, path / "code/reference" / file.name)
        shutil.copy2(CP4 / "runtime_cells.json", path / "runtime_cells.json")
        cfg = dict(protocol=PROTOCOL, created=stamp(), CP2=str(CP2), CP3=str(CP3), CP4=str(CP4),
                   threads=8, precision="float64; Geo-FNO/FNO FP32; Sun original FP64", tf32=False,
                   cold_repeats=3, warmups=3, online_repeats=20, loads=50, sources=1000,
                   mask_radius=11.72, test_load_seed=20260924, test_source_seed=20260926,
                   E3_seed=20261007, E3_epochs=30000, E3_immediate_after_E5=True,
                   order=list(ITEMS), figure_work="on hold", publication="local only")
        write(path / "config.json", cfg)
        write(path / "protocol.json", dict(**cfg,
              A="Median of three independent post-import cold fit/setup workers; neural training time disclosed separately, not fabricated as repeated fits",
              b="Three warmups then twenty synchronized host-to-host batch times, divided by query count; median and quartiles, raw arrays retained",
              field_metric="Native WP2 equal-area cell-centre relative L2; point corrector norm plus fixed physical 11.72 mask",
              rescore="Same positions, receivers, coefficients and operators; unchanged supplied theta functions; predictions retained in compressed FP64 NPZ"))
        write(path / "environment.json", dict(python=sys.version, executable=sys.executable, torch=torch.__version__, numpy=np.__version__,
              gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None, threads=8, TF32=False))
        for command, name in (([sys.executable, "-m", "pip", "freeze"], "pip_freeze.txt"), (["nvidia-smi"], "nvidia_smi.txt")):
            completed = subprocess.run(command, capture_output=True, text=True, errors="replace")
            (path / name).write_text(completed.stdout + completed.stderr, encoding="utf-8")
        frozen = {str(f.relative_to(path)): c4.digest(f) for folder in ("inputs", "models", "sources", "code/reference") for f in (path / folder).rglob("*") if f.is_file()}
        write(path / "frozen_inputs.json", frozen)
    write(LATEST, dict(directory=str(path)))
    status(path)
    manifest(path)
    print("Checkpoint 5:", path, flush=True)
    return path


def manifest(path):
    rows = [dict(path=str(file.relative_to(path)), bytes=file.stat().st_size, sha256=c4.digest(file))
            for file in path.rglob("*") if file.is_file() and file.name != "file_manifest.csv"]
    pd.DataFrame(rows).to_csv(path / "file_manifest.csv", index=False)


def scope(path):
    ns = c4.scope(path)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return ns


def normalized(frame, method=None):
    frame = frame.copy()
    for key in CONFIG_KEYS:
        if key not in frame:
            frame[key] = np.nan
    if "Ns" in frame:
        old = pd.to_numeric(frame.N_s, errors="coerce")
        frame.N_s = old.where(old.notna(), pd.to_numeric(frame.Ns, errors="coerce"))
    frame.evaluation_grid_M = pd.to_numeric(frame.evaluation_grid_M, errors="coerce").fillna(frame.M)
    if method:
        frame["method"] = method
    frame.method = frame.method.replace({"MI": "M+I"})
    return frame


def identifier(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:20]


def point_specs(path):
    specs = []
    for file in sorted((path / "inputs/cp4").glob("wp1b_pointload_*.csv")):
        method = file.stem.replace("wp1b_pointload_", "")
        frame = normalized(pd.read_csv(file, low_memory=False), method)
        frame = frame[frame.domain.isin(("square", "triangle"))]
        frame["source_set"] = "test"
        for key, rows in frame.groupby(list(CONFIG_KEYS) + ["method", "source_set"], dropna=False):
            spec = {k: v.item() if isinstance(v, np.generic) else v for k, v in zip(list(CONFIG_KEYS) + ["method", "source_set"], key) if pd.notna(v)}
            spec.update(stage="E5a", input_file=str(file.relative_to(path)), rows=len(rows))
            specs.append(spec)
    file = path / "inputs/cp4/wp1b_corner_sources.csv"
    frame = normalized(pd.read_csv(file, low_memory=False))
    frame = frame[frame.domain.isin(("square", "triangle"))]
    frame["source_set"] = "corners"
    for key, rows in frame.groupby(list(CONFIG_KEYS) + ["method", "source_set"], dropna=False):
        spec = {k: v.item() if isinstance(v, np.generic) else v for k, v in zip(list(CONFIG_KEYS) + ["method", "source_set"], key) if pd.notna(v)}
        spec.update(stage="E5a", input_file=str(file.relative_to(path)), rows=len(rows))
        specs.append(spec)
    return specs


def original_rows(path, spec):
    rows = normalized(pd.read_csv(path / spec["input_file"], low_memory=False), None if spec["source_set"] == "corners" else spec["method"])
    for key in CONFIG_KEYS + ("method",):
        if key in spec:
            rows = rows[rows[key].eq(spec[key])]
        elif key in ("backend", "eta", "q", "K", "N_s"):
            rows = rows[rows[key].isna()]
    rows = rows.sort_values("source_index").reset_index(drop=True)
    if len(rows) != spec["rows"]:
        raise AssertionError(f"Ambiguous accepted configuration: {spec}; rows={len(rows)}")
    return rows


def theta_reference(path, ns, name, xi, receiver, label):
    key = identifier(dict(domain=name, receiver=receiver, source_hash=hashlib.sha256(xi.tobytes()).hexdigest()))
    file = path / "references" / f"theta_{key}.npz"
    target = point.target_points(ns, name, receiver)
    if not file.exists():
        module_spec = importlib.util.spec_from_file_location("cp5_square_green", path / "code/reference/square_green.py")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        corrector = module.corrector_rect if name == "square" else module.corrector_triangle
        C = np.stack([corrector(target[:, 0], target[:, 1], float(s[0]), float(s[1])) for s in xi])
        free = sw.free_field(target, xi)
        if not np.isfinite(C).all():
            raise FloatingPointError("Nonfinite theta corrector")
        # Use archived series caches when present; otherwise compute without changing CP3.
        source_hash = hashlib.sha256(xi.astype(np.float64).tobytes()).hexdigest()[:16]
        old = CP3 / "point_addendum/references" / f"{name}_{label}_M{receiver}_{source_hash}.npz"
        if old.exists():
            with np.load(old) as archive:
                series = archive["reference"]
                if not np.array_equal(archive["sources"], xi):
                    raise AssertionError("Archived source ordering mismatch")
        else:
            series = c4.reference_array(ns, name, xi, 1024, receiver)
        np.savez_compressed(file, sources=xi, receivers=target, corrector=C, free=free, series=series)
    with np.load(file) as archive:
        if not np.array_equal(archive["sources"], xi) or not np.array_equal(archive["receivers"], target):
            raise AssertionError("Reference source/receiver ordering mismatch")
        return target, {key: archive[key] for key in ("corrector", "free", "series")}


def predict_points(path, ns, spec, xi, target):
    name, method = spec["domain"], spec["method"]
    if method == "L":
        model = c3.model_data(path, spec, ns)
        if spec.get("backend") == c4.POINT_BATCHED:
            return c4.kernels.point_predict(c4.kernels.point_plan(ns, model, target), xi).numpy()
        return c2.lgnn_points(ns, model, target, xi).numpy()
    if method in ("M", "M+I"):
        plan = point.mfs_plan(ns, name, int(spec["N_s"]), float(spec["eta"]), M=int(spec["evaluation_grid_M"]))
        return c2.mfs_predict(plan, xi, name, mirrors=method == "M+I").numpy()
    if method in ("B2c", "B2d"):
        sw.interpolation_plan = interpolation.interpolation_plan
        system = sw.build_system(point.geometry(ns, name), int(spec["M"]))
        value = sw.predict(system, xi, target, route="delta" if method == "B2d" else "corrector")
        return np.asarray(value[0] if method == "B2d" else value)
    if method == "GFNO":
        root = CP4 / "G9" if spec.get("backend") == "G9-no-target" else CP3
        file = root / "point_addendum/models" / f"geofno_pointsource_{name}_M64.pt"
        data = torch.load(CP3 / "point_addendum/references" / f"geofno_point_labels_{name}_M64.pt", map_location="cpu", weights_only=False)
        if not np.array_equal(np.asarray(data["target"]), target):
            raise AssertionError("Geo-FNO physical receivers differ from requested grid")
        namespace = c2.fp32_namespace(ns, path)
        entry = gf.load_entry(namespace, torch.load(file, map_location="cpu", weights_only=False), ns["DEVICE"])
        return gf.infer_corrector(entry, data, gf.encode_source(target, xi)).numpy().astype(np.float64) + sw.free_field(target, xi)
    raise ValueError(method)


def theta_scores(Cpred, reference, xi, target, delta=False):
    C, free = reference["corrector"], reference["free"]
    error = Cpred - C
    G = C + free
    far = np.linalg.norm(target[None] - xi[:, None], axis=-1) > 11.72
    near = ~far
    cden = np.linalg.norm(C, axis=1)
    gden = np.linalg.norm(np.where(far, G, 0), axis=1)
    if np.any(cden <= 0) or np.any(gden <= 0):
        raise FloatingPointError("Requested relative norm is undefined")
    nden = np.linalg.norm(np.where(near, G, 0), axis=1)
    return dict(err_corrector_theta=np.linalg.norm(error, axis=1) / cden,
                err_masked_theta=np.linalg.norm(np.where(far, error, 0), axis=1) / gden,
                err_abs_theta=np.max(np.abs(np.where(far, error, 0) if delta else error), axis=1),
                err_nearfield_theta=np.divide(np.linalg.norm(np.where(near, error, 0), axis=1), nden, out=np.full(len(xi), np.nan), where=nden > 0),
                err_ref_series=np.linalg.norm(reference["series"] - G, axis=1) / cden)


def rescore_case(path, spec):
    c4.require_idle()
    ns = scope(path)
    rows = original_rows(path, spec)
    xi = rows[["xi_x", "xi_y"]].to_numpy(dtype=np.float64)
    receiver = int(spec["evaluation_grid_M"])
    target, reference = theta_reference(path, ns, spec["domain"], xi, receiver, spec["source_set"])
    field = path / "fields" / f"{identifier(spec)}.npz"
    if field.exists():
        with np.load(field) as saved:
            if not np.array_equal(saved["sources"], xi) or not np.array_equal(saved["receivers"], target):
                raise AssertionError("Saved field ordering mismatch")
            Cpred = saved["corrector"]
    else:
        Cpred = predict_points(path, ns, spec, xi, target) - reference["free"]
        np.savez_compressed(field, sources=xi, receivers=target, corrector=Cpred,
                            config_json=json.dumps(spec, sort_keys=True), precision="float64")
    for key, values in theta_scores(Cpred, reference, xi, target, spec["method"] == "B2d").items():
        rows[key] = values
    rows["protocol"] = PROTOCOL
    rows["source_set"] = spec["source_set"]
    rows["prediction_file"] = str(field.relative_to(path))
    rows["error_reference"] = "theta"
    rows["theta_corrector_definition"] = "full-field discrepancy normalized by theta corrector norm; B2d old undefined score retained"
    rows["nearfield_defined_theta"] = rows.err_nearfield_theta.notna()
    rows.to_csv(path / "chunks" / f"theta_{identifier(spec)}.csv", index=False)
    return dict(spec=spec, status="ok", rows=len(rows), prediction_file=str(field.relative_to(path)))


def run_case(path, mode, spec):
    if (path / "STOP_AFTER_CHECKPOINT").exists():
        raise CheckpointPause("Paused between completed cases; no timing or prediction case was interrupted")
    destination = path / "chunks" / f"{mode}_{identifier(spec)}.json"
    if destination.exists() and read(destination).get("status") == "ok":
        return read(destination)
    log = path / "logs" / f"{mode}_{identifier(spec)}.log"
    if log.exists():
        history = path / "logs" / "attempts"
        history.mkdir(exist_ok=True)
        attempt = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        shutil.copy2(log, history / f"{log.stem}_{attempt}.log")
        if destination.exists():
            shutil.copy2(destination, history / f"{destination.stem}_{attempt}.json")
    print(f"[CP5/{mode}] {spec}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), mode, "--directory", str(path), "--spec", json.dumps(spec), "--destination", str(destination)],
                                 cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if process.returncode:
        failure = dict(spec=spec, status="failed", log=str(log.relative_to(path)), error=log.read_text(encoding="utf-8", errors="replace")[-5000:])
        write(destination, failure)
        failures = [dict(read(f).get("spec", {}), **{k:v for k,v in read(f).items() if k != "spec"})
                    for f in (path / "chunks").glob("*.json") if read(f).get("status") == "failed"]
        pd.DataFrame(failures).to_csv(path / "failures.csv", index=False)
        raise RuntimeError(f"Case failed; retained in {destination}; see {log}")
    result = read(destination)
    if result.get("status") == "paused":
        raise CheckpointPause("Worker paused with its checkpoint preserved")
    return result


def distributed_case(path, spec):
    c4.require_idle()
    ns = scope(path)
    spec = dict(spec)
    if spec["method"] == "B1" and "eta" not in spec:
        spec["eta"] = c4.tune_b1(path, ns, spec)
    cold_spec = dict(spec, stage="G1")
    cold = c4.cold_repeats(path, cold_spec)
    domain = ns["DOMAINS"][spec["domain"]]
    data = c4.load_fields(path, ns, domain.name, int(spec["M"]))
    f = torch.as_tensor(data["f"], dtype=torch.float64)
    if spec["method"] == "B1":
        plan = c4.make_b1(ns, domain.name, spec["M"], spec["N_s"], spec["eta"])
        call = lambda: ns["g47_mfs_predict"](f, plan, domain).cpu()
    else:
        plan = ns["g47_b2_build"](c2.mfs_geometry(domain), spec["M"])
        call = lambda: ns["g47_b2_predict"](f, plan)
    pred = call().numpy()
    error = c3.scalar_errors(pred, data["u"], data["mask"].astype(bool))
    measure = c4.timing(path, identifier(spec), call, 50, spec["method"] == "B1")
    row = c4.common_row(spec, measure, cold)
    row.update(protocol=PROTOCOL, E_mean=float(error.mean()), E_median=float(np.median(error)), E_max=float(error.max()),
               eta_locked_on_tune=spec.get("eta"), receiver_count=int(data["mask"].sum()),
               backend="WP2-FFT-MFS-unchanged" if spec["method"] == "B1" else "WP2-SW-LU-unchanged",
               T_50_s=cold["A_s"] + 50 * measure["b_s"], pool_sources=spec["stage"], error_reference="series")
    if "previous_E_mean" in spec:
        row["E_mean_change"] = row["E_mean"] - spec["previous_E_mean"]
    pd.DataFrame(dict(query_index=np.arange(50), rel_l2_error=error, protocol=PROTOCOL)).to_csv(path / "chunks" / f"{identifier(spec)}_errors.csv", index=False)
    return row


def extra_mi_case(path, spec):
    ns = scope(path)
    name, receiver = "square", 64
    tune = ns["g47_random_sources"](ns["DOMAINS"][name], 200, 20260927)
    tune_target, reference = theta_reference(path, ns, name, tune, receiver, "tune200")
    lock = path / "chunks" / f"MI_Ns{spec['N_s']}_lock.json"
    if not lock.exists():
        trials = []
        for eta in (.5, 1., 2., 4.):
            plan = point.mfs_plan(ns, name, spec["N_s"], eta, M=receiver)
            pred = c2.mfs_predict(plan, tune, name, mirrors=True).numpy()
            # Preserve the previous tuning criterion/reference. Theta is only a test rescore.
            err = np.linalg.norm(pred-reference["series"], axis=1)/np.linalg.norm(reference["series"]-reference["free"], axis=1)
            trials.append(dict(eta=eta, median_series_corrector=float(np.median(err))))
            del plan, pred
            c2.release()
        eta = min(trials, key=lambda x: (x["median_series_corrector"], x["eta"]))["eta"]
        write(lock, dict(eta=eta, trials=trials, source_seed=20260927, source_count=200, test_opened=False))
    spec = dict(spec, eta=read(lock)["eta"], domain=name, method="M+I", M=receiver, evaluation_grid_M=receiver)
    cold = c4.cold_repeats(path, dict(spec, stage="G3"))
    xi = pd.read_csv(path / "sources/square_test.csv")[["xi_x", "xi_y"]].to_numpy()
    target, reference = theta_reference(path, ns, name, xi, receiver, "test")
    plan = point.mfs_plan(ns, name, spec["N_s"], spec["eta"], M=receiver)
    call = lambda: c2.mfs_predict(plan, xi, name, mirrors=True)
    pred = call().numpy()
    rows = pd.DataFrame(point.metric_records(ns, name, xi, target, reference["series"], reference["free"], pred, **{k:v for k,v in spec.items() if k != "domain"}))
    Cpred = pred-reference["free"]
    for key, values in theta_scores(Cpred, reference, xi, target).items():
        rows[key] = values
    rows["protocol"], rows["source_set"], rows["error_reference"] = PROTOCOL, "test", "theta"
    field = path / "fields" / f"extra_MI_Ns{spec['N_s']}.npz"
    np.savez_compressed(field, corrector=Cpred, sources=xi, receivers=target, config_json=json.dumps(spec))
    rows["prediction_file"] = str(field.relative_to(path))
    rows.to_csv(path / "chunks" / f"theta_extra_MI_Ns{spec['N_s']}.csv", index=False)
    measure = c4.timing(path, f"extra_MI_Ns{spec['N_s']}", call, 1000, True)
    row = c4.common_row(spec, measure, cold)
    row.update(protocol=PROTOCOL, eta_locked_on_tune=spec["eta"], corrector_median=float(rows.err_corrector_theta.median()),
               corrector_p95=float(rows.err_corrector_theta.quantile(.95)), error_reference="theta")
    return row


def collate_theta(path):
    files = sorted((path / "chunks").glob("theta_*.csv"))
    if not files:
        return
    frame = pd.concat([pd.read_csv(file, low_memory=False) for file in files], ignore_index=True)
    test = frame[frame.source_set == "test"]
    for method, rows in test.groupby("method"):
        suffix = "MI" if method == "M+I" else method
        rows.to_csv(path / f"wp1b_pointload_{suffix}_theta.csv", index=False)
    frame[frame.source_set == "corners"].to_csv(path / "wp1b_corner_sources_theta.csv", index=False)
    keys = ["domain", "method", "q", "K", "N_s", "eta", "M", "evaluation_grid_M", "backend", "edge_on_box_face"]
    test = test.copy()
    test["band"] = pd.cut(test.distance_to_boundary, (0, 2, 5, 15, 60, 250), right=True).astype(str)
    summary = []
    for key, rows in test.groupby(keys + ["band"], dropna=False):
        rec = dict(zip(keys + ["band"], key), count=len(rows), protocol=PROTOCOL)
        for metric in ("err_corrector", "err_masked", "err_abs", "err_nearfield", "err_ref_series"):
            for suffix in ("", "_theta") if metric != "err_ref_series" else ("",):
                column = metric + suffix
                values = pd.to_numeric(rows[column], errors="coerce")
                rec.update({f"median_{column}": values.median(), f"p95_{column}": values.quantile(.95), f"max_{column}": values.max(), f"defined_count_{column}": values.notna().sum()})
        summary.append(rec)
    pd.DataFrame(summary).to_csv(path / "wp1b_bands_theta.csv", index=False)


def settling(path):
    check = path / "theta_check.json"
    if not check.exists():
        subprocess.run([sys.executable, str(path / "code/reference/check_square_green.py")], check=True, cwd=ROOT)
        shutil.copy2(path / "code/reference/check_square_green.json", check)
    specs = point_specs(path)
    pd.DataFrame(specs).to_csv(path / "config/point_rescore_inventory.csv", index=False)
    set_status(path, "E5a", "partial", f"Rescoring {len(specs)} immutable accepted configurations; three additional M+I configurations follow")
    for spec in specs:
        run_case(path, "rescore", spec)
        collate_theta(path)
    extra = [run_case(path, "extra-mi", dict(stage="E5a", N_s=count)) for count in (128, 256, 512)]
    pd.DataFrame(extra).to_csv(path / "wp1b_timings_theta.csv", index=False)
    collate_theta(path)
    set_status(path, "E5a", "delivered", f"{len(specs)} accepted configurations rescored, fields saved; three new M+I rows tuned independently and timed")
    specs_b = [dict(stage="E5b", method=method, domain="square", M=M, N_s=count)
               for M in (256, 512) for method, counts in (("B1", (32, 64, 128, 256)), ("B2", (0,))) for count in counts]
    locked = pd.read_csv(path / "inputs/cp3/B1_locked_configurations.csv")
    specs_c = [dict(stage="E5c", method="B1", domain=r.domain, M=int(r.M), N_s=int(r.N_s), eta=float(r.eta), previous_E_mean=float(r.E_mean)) for r in locked.itertuples(index=False)]
    accepted = pd.read_csv(path / "inputs/cp3/wp2c.csv")
    for name in ("circle", "triangle"):
        for M in (128, 256, 512):
            previous = accepted[(accepted.domain == name) & (accepted.M == M) & (accepted.method == "B2")]
            spec = dict(stage="E5c", method="B2", domain=name, M=M, N_s=0)
            if len(previous):
                spec["previous_E_mean"] = float(previous.iloc[0].E_mean)
            specs_c.append(spec)
    rows = []
    for item, cases in (("E5b", specs_b), ("E5c", specs_c)):
        set_status(path, item, "partial", "Cold-process retiming in progress")
        for spec in cases:
            rows.append(run_case(path, "distributed", spec))
            pd.DataFrame(rows).to_csv(path / "wp2e.csv", index=False)
        set_status(path, item, "delivered", f"{len(cases)} configurations, three cold repeats and twenty warm batches each")
    from paper1_cp5_matching import match_all
    match_all(path)
    set_status(path, "E5d", "delivered", "Complete-pool accuracy-constrained selections, all dominators and N=1000 minima retained")
    manifest(path)


def run(path=None, stages=("E5", "E3")):
    path = prepare(path)
    lock = path / "worker.lock"
    record = dict(pid=os.getpid(), create_time=psutil.Process().create_time(), started=stamp(), stages=list(stages))
    if lock.exists():
        previous = read(lock)
        try:
            process = psutil.Process(previous["pid"])
            if process.pid != os.getpid() and abs(process.create_time()-previous["create_time"]) < 1:
                raise RuntimeError(f"Checkpoint 5 already running: {process.pid}")
        except psutil.NoSuchProcess:
            pass
    write(lock, record)
    write(path / "progress.json",dict(status="running",stages=list(stages),updated=stamp()))
    try:
        c4.require_idle()
        if "E5" in stages:
            settling(path)
        if "E3" in stages:
            if not all(read(path / "status" / f"{item}.json")["status"] == "delivered" for item in ("E5a", "E5b", "E5c", "E5d")):
                raise RuntimeError("E5 must finish before the E3 gate")
            from paper1_cp5_sun import train_gate
            train_gate(path)
        for item in ("E1", "E2"):
            if item in stages:
                if not (path / "e3_sun/gate_complete.json").exists():
                    raise RuntimeError("Complete the E3 gate before E1/E2, following the teacher's order")
                from paper1_cp5_neural import experiments
                experiments(path, item)
        if "E32" in stages:
            from paper1_cp5_sun_evaluation import evaluate
            run_case(path, "sun-eval", dict(stage="E3.2", implementation="direct-corrector-v1"))
        if "E4" in stages:
            from prepare_paper1_cp5_complete_repository import prepare_all
            prepare_all(path)
        from finalize_paper1_cp5_completion import finalize
        finalize(path)
        write(path / "progress.json",dict(status="queue_finished",stages=list(stages),updated=stamp(),
                                          completion=read(path / "completion.json")))
    except CheckpointPause as error:
        print(str(error), flush=True)
        write(path / "progress.json", dict(status="paused_at_checkpoint", updated=stamp()))
    except Exception as error:
        write(path / "run_failure.json", dict(error=repr(error), traceback=traceback.format_exc(), updated=stamp()))
        raise
    finally:
        write(lock, dict(record, exited=True, updated=stamp()))
        status(path)
        manifest(path)
    return path


def launch(path=None, stages=("E5", "E3")):
    path = prepare(path)
    file = path / "launcher.json"
    if file.exists():
        old = read(file)
        try:
            process = psutil.Process(old["pid"])
            if abs(process.create_time()-old["create_time"]) < 1 and process.is_running():
                print("Existing worker retained:", old)
                return old
        except psutil.NoSuchProcess:
            pass
    log = path / "logs" / f"coordinator_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "run", "--directory", str(path), "--stages", *stages],
                                  cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                  creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    record = dict(pid=process.pid, create_time=psutil.Process(process.pid).create_time(), log=str(log), started=stamp(), stages=list(stages))
    write(file, record)
    print(json.dumps(record, indent=2), flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "run", "launch", "status", "rescore", "distributed", "extra-mi", "neural", "sun-eval"))
    parser.add_argument("--directory")
    parser.add_argument("--stages", nargs="+", default=["E5", "E3"])
    parser.add_argument("--spec")
    parser.add_argument("--destination")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.directory)
    elif args.mode == "status":
        print(status(args.directory).to_string(index=False))
    elif args.mode == "launch":
        launch(args.directory, args.stages)
    elif args.mode == "run":
        run(args.directory, args.stages)
    else:
        if args.mode == "neural":
            from paper1_cp5_neural import worker
            function = worker
        elif args.mode == "sun-eval":
            from paper1_cp5_sun_evaluation import evaluate
            function = evaluate
        else:
            function = {"rescore": rescore_case, "distributed": distributed_case, "extra-mi": extra_mi_case}[args.mode]
        try:
            write(args.destination, function(directory(args.directory), json.loads(args.spec)))
        except CheckpointPause:
            write(args.destination, dict(status="paused", checkpoint_preserved=True))
