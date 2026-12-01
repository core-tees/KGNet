"""Checkpoint-3 E4--E7: immutable accepted data plus resumable point tests."""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "8"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime

import numpy as np
import pandas as pd
import psutil
import torch

import constant_experiments as cp
import distributed_experiments as c3
import shortley_weller_point as sw

def markdown_table(frame):
    values=[]
    for _,row in frame.iterrows():
        line=[]
        for val in row:
            if isinstance(val,(float,np.floating)):
                line.append("" if np.isnan(val) else f"{val:.6g}")
            else:
                line.append(str(val))
        values.append("| "+" | ".join(line)+" |")
    return "| "+" | ".join(frame.columns)+" |\n| "+" | ".join(["---"]*len(frame.columns))+" |\n"+"\n".join(values)


ROOT = Path(__file__).resolve().parent
REQUIREMENTS = ROOT / "inputs" / "protocol"
PROTOCOL = "checkpoint3-point-addendum-20261006-v1"
MASK_RADIUS = 11.72
BRACKET_PAIR = (10, 2)


def now():
    return datetime.now().isoformat(timespec="seconds")


def output(directory=None):
    if directory is not None:
        return Path(directory).resolve()
    if (ROOT / "config.json").is_file() and (ROOT / "runtime_cells.json").is_file():
        return ROOT
    return Path(c3.read(c3.LATEST)["directory"]).resolve()


def addon(directory):
    return Path(directory) / "point_addendum"


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cp.write_json(path, value)


def initialize(directory=None):
    directory = output(directory)
    root = addon(directory)
    for name in ("chunks", "cold", "timings", "sources", "references", "logs", "models", "geofno_resume", "requirements", "figures"):
        (root / name).mkdir(parents=True, exist_ok=True)
    comparisons = []
    requirement_source = REQUIREMENTS if REQUIREMENTS.is_dir() else root / "requirements"
    for source in requirement_source.iterdir():
        if not source.is_file():
            continue
        destination = root / "requirements" / source.name
        if destination.exists() and cp.digest(destination) != cp.digest(source):
            raise RuntimeError(f"A deposited requirement changed: {source.name}")
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        old = directory / "inputs/requirements" / source.name
        comparisons.append(dict(file=source.name, old_exists=old.exists(),
                                 unchanged=old.exists() and cp.digest(old) == cp.digest(source),
                                 sha256=cp.digest(source)))
    pd.DataFrame(comparisons).to_csv(root / "requirement_comparison.csv", index=False)
    for name in ("wp1b_bands.csv", "wp1b_timings.csv", "wp1b_pointload_L.csv", "wp1b_pointload_M.csv", "wp1b_pointload_MI.csv", "wp1b_geofno_fp32.csv"):
        destination = root / "accepted" / name
        destination.parent.mkdir(exist_ok=True)
        source = c3.CP2 / name
        if not destination.exists():
            shutil.copy2(source, destination)
        if source.exists() and cp.digest(destination) != cp.digest(source):
            raise RuntimeError(f"Accepted CP2 input changed: {name}")
    for name in ("shortley_weller_point.py", "point_experiments.py", "geofno_point.py", "test_shortley_weller_point.py"):
        if (ROOT / name).is_file():
            if (ROOT / name).resolve() != (directory / name).resolve():
                shutil.copy2(ROOT / name, directory / name)
    cfg = dict(protocol=PROTOCOL, created=now(), domains=["circle", "square", "triangle"],
               test_sources="unchanged WP1 1000 sources/domain, seed 20260926",
               receiver_M=128, mask_radius=MASK_RADIUS, cpu_threads=8, precision="float64",
               B2_grid=[128, 256], B2_delta_grid=128, B2_factor="Shortley-Weller; COLAMD sparse LU",
               B2_delta="four-centre bilinear mass spreading, active centres renormalised; fallback recorded",
               warmups=3, repeats=20, offline_cold_repeats=3, sample_batch=1000,
               bracket_q=10, bracket_K=2, bracket_reference_grids=[512, 1024],
               bracket_reference_note="2048 only if a demonstrated RAM budget permits; 1024 is explicitly allowed",
               bracket_source_seed=20261007, bracket_tune_seed=20261008,
               corner_d_over_h=[0.5, 1, 2, 5, 15], corner_h=500 / 128,
               GeoFNO=dict(M=64, train=1000, val=200, train_seed=20261005, val_seed=20261006,
                           precision="float32", labels="SW corrector M64", sigma_cells=1,
                           epochs=500, min_epochs=50, patience_checks=12, validate_every=5,
                           stopping_target=9.5e-3, tf32=False, amp=False,
                           archived_distributed_GeoFNO="unchanged; not retrained"))
    if not (root / "config.json").exists():
        write(root / "config.json", cfg)
    update_status(directory)
    return directory


def update_status(directory):
    path = Path(directory) / "delivery_status.csv"
    table = pd.read_csv(path)
    table.loc[table.item == "Geo-FNO", "item"] = "Geo-FNO (accepted distributed)"
    for stage in ("E4a", "E4b", "E5", "E6", "E7"):
        status_file = addon(directory) / f"status_{stage}.json"
        record = c3.read(status_file) if status_file.exists() else dict(status="pending", reason="New point-source addendum")
        row = dict(item=stage, status="delivered" if record["status"] == "complete" else record["status"],
                   reason=record.get("reason", record.get("error", "")))
        table = table[table.item != stage]
        table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table.to_csv(path, index=False)


def geometry(ns, name):
    key = "engine_bracket" if name == "bracket" else name
    return sw.Geometry.from_domain(ns["DOMAINS"][key])


def target_points(ns, name, M=128):
    points, mask, _ = sw.grid(geometry(ns, name), M)
    return points[mask.ravel()]


def sources(directory, ns, name, label="test", count=1000, seed=None):
    path = addon(directory) / "sources" / f"{name}_{label}.csv"
    if path.exists():
        return pd.read_csv(path)[["xi_x", "xi_y"]].to_numpy()
    if seed is None:
        values = cp.test_sources(c3.CP2, name)
    else:
        key = "engine_bracket" if name == "bracket" else name
        values = ns["g47_random_sources"](ns["DOMAINS"][key], count, seed)
    pd.DataFrame(dict(source_index=np.arange(len(values)), xi_x=values[:, 0], xi_y=values[:, 1])).to_csv(path, index=False)
    return values


def exact_reference(directory, ns, name, physical_sources, M=128, label="test"):
    key = hashlib.sha256(np.asarray(physical_sources, dtype=np.float64).tobytes()).hexdigest()[:16]
    path = addon(directory) / "references" / f"{name}_{label}_M{M}_{key}.npz"
    if path.exists():
        with np.load(path) as data:
            if not np.array_equal(data["sources"], physical_sources):
                raise RuntimeError("Reference cache source mismatch")
            return data["reference"], data["free"]
    domain = ns["DOMAINS"][name]
    target, mask = cp.point_grid(ns, domain, M)
    print(f"[CP3/addendum reference] {name} M={M}, queries={len(physical_sources)}", flush=True)
    if name == "circle":
        reference = np.stack([ns["g47_reference_green"](domain, target, s) for s in physical_sources])
    else:
        values = cp.square_reference_grid(ns, domain, physical_sources, M=M, terms=1024)
        if name == "triangle":
            values -= cp.square_reference_grid(ns, domain, 500 - physical_sources[:, ::-1], M=M, terms=1024)
        reference = values[:, mask]
    free = sw.free_field(target, physical_sources)
    np.savez(path, sources=physical_sources, reference=reference, free=free)
    return reference, free


def edge_metadata(geom, points):
    points = np.asarray(points)
    if geom.name == "circle":
        return geom.radius - np.linalg.norm(points - geom.center, axis=1), np.zeros(len(points), dtype=bool)
    vertices = geom.polygon()
    edge = np.roll(vertices, -1, axis=0) - vertices
    diff = points[:, None] - vertices[None]
    t = np.clip(np.sum(diff * edge[None], axis=-1) / np.sum(edge ** 2, axis=1), 0, 1)
    distances = np.linalg.norm(diff - t[..., None] * edge[None], axis=-1)
    nearest = np.argmin(distances, axis=1)
    box = np.zeros(len(vertices), dtype=bool)
    for axis in (0, 1):
        for position in (geom.bbox_min[axis], geom.bbox_max[axis]):
            box |= np.isclose(vertices[:, axis], position) & np.isclose(np.roll(vertices, -1, axis=0)[:, axis], position)
    return distances[np.arange(len(points)), nearest], box[nearest]


def metric_records(ns, name, physical_sources, target, reference, free, predicted,
                   delta=False, resolution=None, **metadata):
    predicted = np.asarray(predicted, dtype=np.float64)
    difference = predicted - reference
    radius = np.linalg.norm(target[None] - physical_sources[:, None], axis=-1)
    masked = radius > MASK_RADIUS
    den = np.linalg.norm(np.where(masked, reference, 0), axis=1)
    cor_den = np.linalg.norm(reference - free, axis=1)
    if np.any(den <= 0) or np.any(cor_den <= 0):
        raise FloatingPointError("A requested Green/corrector relative norm is undefined")
    e_mask = np.linalg.norm(np.where(masked, difference, 0), axis=1) / den
    e_cor = np.linalg.norm(difference, axis=1) / cor_den
    e_abs = np.max(np.abs(np.where(masked, difference, 0) if delta else difference), axis=1)
    near = ~masked
    near_num = np.linalg.norm(np.where(near, difference, 0), axis=1)
    near_den = np.linalg.norm(np.where(near, reference, 0), axis=1)
    e_near = np.divide(near_num, near_den, out=np.full(len(den), np.nan), where=near_den > 0)
    dist, box = edge_metadata(geometry(ns, name), physical_sources)
    records = []
    for i, s in enumerate(physical_sources):
        row = dict(domain=name, source_index=i, xi_x=s[0], xi_y=s[1],
                   distance_to_boundary=dist[i], nearest_edge_box=bool(box[i]), edge_on_box_face=bool(box[i]),
                   near_flag=bool(dist[i] < 15), err_masked=e_mask[i], err_abs=e_abs[i],
                   err_corrector=np.nan if delta else e_cor[i], err_nearfield=e_near[i],
                   mask_radius=MASK_RADIUS, receiver_count=len(target), **metadata)
        if resolution is not None:
            for metric, value in (("err_corrector", e_cor[i]), ("err_masked", e_mask[i]), ("err_abs", e_abs[i])):
                limit = resolution[metric][i]
                row[f"{metric}_reference_resolution"] = limit
                row[f"{metric}_discrepancy"] = value if metric != "err_corrector" or not delta else np.nan
                if row[metric] <= limit:
                    row[metric] = "below reference resolution"
        records.append(row)
    return records


def cold_sw(directory, ns, name, M):
    root = addon(directory)
    geometry_path = root / "sources" / f"geometry_{name}.json"
    write(geometry_path, geometry(ns, name).serial())
    records = []
    for repeat in range(3):
        path = root / "cold" / f"B2_{name}_M{M}_r{repeat}.json"
        if not path.exists():
            with path.with_suffix(".log").open("w", encoding="utf-8") as log:
                subprocess.run([sys.executable, str(ROOT / "shortley_weller_point.py"),
                                "--geometry", str(geometry_path), "--M", str(M), "--destination", str(path)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        records.append(c3.read(path))
    return dict(A_s=float(np.median([r["offline_s"] for r in records])),
                A_q1_s=float(np.percentile([r["offline_s"] for r in records], 25)),
                A_q3_s=float(np.percentile([r["offline_s"] for r in records], 75)),
                assembly_s=float(np.median([r["assembly_time_s"] for r in records])),
                factor_s=float(np.median([r["factor_time_s"] for r in records])),
                persistent_mib=records[0]["storage_bytes"] / 2 ** 20,
                offline_peak_rss_gib=max(r["peak_rss_gib"] for r in records),
                offline_repeats=3, offline_origin="independent cold Python processes")


def batch_timing(directory, tag, function, count, device="cpu"):
    for _ in range(3):
        value = function()
        del value
    if device == "cuda":
        cp.sync()
        torch.cuda.reset_peak_memory_stats()
    times = []
    with sw.PeakRSS() as memory:
        for _ in range(20):
            if device == "cuda":
                cp.sync()
            start = time.perf_counter()
            value = function()
            if isinstance(value, torch.Tensor) and value.device.type != "cpu":
                raise RuntimeError("Timing callable must return host fields")
            if device == "cuda":
                cp.sync()
            times.append((time.perf_counter() - start) / count)
            del value
    np.save(addon(directory) / "timings" / f"{tag}.npy", times)
    return dict(b_s=float(np.median(times)), b_q1_s=float(np.percentile(times, 25)),
                b_q3_s=float(np.percentile(times, 75)), b_mean_s=float(np.mean(times)),
                repeats=20, warmups=3, queries=count, device=device, cpu_threads=8,
                peak_rss_gib=memory.peak_bytes / 2 ** 30,
                peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else np.nan,
                timing_scope="host-to-host batch wall time / query count")


def save_case(directory, tag, records, timing=None):
    root = addon(directory)
    pd.DataFrame(records).to_csv(root / "chunks" / f"{tag}.csv", index=False)
    if timing is not None:
        write(root / "chunks" / f"{tag}_timing.json", timing)
    write(root / "chunks" / f"{tag}_complete.json", dict(status="complete", rows=len(records), completed=now()))
    refresh_tables(directory)


def case_done(directory, tag):
    return (addon(directory) / "chunks" / f"{tag}_complete.json").exists()


def bands_for(frame):
    keys = ["domain", "method", "q", "K", "N_s", "eta", "M", "edge_on_box_face"]
    frame = frame.copy()
    for key in keys:
        if key not in frame:
            frame[key] = np.nan
    labels = pd.cut(frame.distance_to_boundary, [0, 2, 5, 15, 60, 250], include_lowest=True).astype(str)
    frame["band"] = labels
    extra = frame.copy()
    extra["band"] = np.where(extra.distance_to_boundary <= 15, "near<=15", "far>15")
    frame = pd.concat([frame, extra], ignore_index=True)
    rows = []
    for group, data in frame.groupby(keys + ["band"], dropna=False, observed=True):
        row = dict(zip(keys + ["band"], group))
        row.update(n=len(data), indicative=len(data) < 20)
        for metric in ("err_corrector", "err_masked", "err_abs", "err_nearfield"):
            if metric not in data:
                continue
            raw_key = f"{metric}_discrepancy"
            values = pd.to_numeric(data[raw_key] if raw_key in data and data[raw_key].notna().any() else data[metric], errors="coerce")
            valid = values.notna()
            if not valid.any():
                continue
            floor_key = f"{metric}_reference_resolution"
            floors = pd.to_numeric(data[floor_key], errors="coerce") if floor_key in data else None
            for prefix, percentile in (("median", 50), ("p95", 95), ("maximum", 100)):
                number = float(np.percentile(values[valid], percentile))
                floor = float(np.percentile(floors[valid], percentile)) if floors is not None else 0
                row[f"{prefix}_{metric}"] = "below reference resolution" if number <= floor and floor > 0 else number
            row[f"below_resolution_{metric}"] = int((data[metric].astype(str) == "below reference resolution").sum())
        rows.append(row)
    return pd.DataFrame(rows)


def refresh_tables(directory):
    root = addon(directory)
    point_files = sorted(p for p in (root / "chunks").glob("*.csv") if p.name.startswith(("E4_", "E5_point_", "E5_same_", "E7_point_")))
    new = pd.concat([pd.read_csv(p) for p in point_files], ignore_index=True) if point_files else pd.DataFrame()
    old = pd.read_csv(root / "accepted/wp1b_bands.csv")
    old["M"] = 128
    if len(new):
        new["method"] = new.method.replace({"MI": "M+I"})
        bands = pd.concat([old, bands_for(new)], ignore_index=True)
        for method in new.method.unique():
            suffix = "MI" if method == "M+I" else method
            accepted_path = root / "accepted" / f"wp1b_pointload_{suffix}.csv"
            pieces = [new[new.method == method]]
            if accepted_path.exists():
                accepted = pd.read_csv(accepted_path)
                accepted["M"] = 128
                accepted["evaluation_grid_M"] = 128
                pieces.insert(0, accepted)
            pd.concat(pieces, ignore_index=True).to_csv(Path(directory) / f"wp1b_pointload_{suffix}.csv", index=False)
    else:
        bands = old
    bands.to_csv(Path(directory) / "wp1b_bands.csv", index=False)
    bands.to_csv(Path(directory) / "F3_plot.csv", index=False)
    timing = pd.read_csv(root / "accepted/wp1b_timings.csv")
    timing["M"] = 128
    extra = [c3.read(p) for p in sorted((root / "chunks").glob("*_timing.json"))]
    if extra:
        timing = pd.concat([timing, pd.DataFrame(extra)], ignore_index=True)
    timing.to_csv(Path(directory) / "wp1b_timings.csv", index=False)
    corner_files = sorted((root / "chunks").glob("corner_*.csv"))
    if corner_files:
        corner = pd.concat([pd.read_csv(p) for p in corner_files], ignore_index=True)
        corner["method"] = corner.method.replace({"MI": "M+I"})
        corner.to_csv(Path(directory) / "wp1b_corner_sources.csv", index=False)
    update_status(directory)


def run_e4(directory):
    ns = cp.load_scope(directory)
    for name in ("circle", "square", "triangle"):
        xi = sources(directory, ns, name)
        target = target_points(ns, name)
        reference, free = exact_reference(directory, ns, name, xi)
        for M in (128, 256):
            routes = ("B2c", "B2d") if M == 128 else ("B2c",)
            if all(case_done(directory, f"E4_{method}_{name}_M{M}") for method in routes):
                continue
            print(f"[E4] {name}, M={M}: reused SW LU, {len(xi)} physical sources", flush=True)
            cold = cold_sw(directory, ns, name, M)
            system = sw.build_system(geometry(ns, name), M)
            plan = sw.interpolation_plan(system, target)
            for method in routes:
                tag = f"E4_{method}_{name}_M{M}"
                if case_done(directory, tag):
                    continue
                is_delta = method == "B2d"
                if is_delta:
                    def apply():
                        return sw.predict(system, xi, target, route="delta")[0]
                    predicted, delta_metadata = sw.predict(system, xi, target, route="delta")
                else:
                    def apply():
                        return sw.predict(system, xi, target)
                    predicted = apply()
                rows = metric_records(ns, name, xi, target, reference, free, predicted,
                                      delta=is_delta, method=method, M=M, evaluation_grid_M=128)
                if is_delta:
                    for i, row in enumerate(rows):
                        row.update({k: v[i].item() for k, v in delta_metadata.items()})
                measured = batch_timing(directory, tag, apply, len(xi))
                measured.update(method=method, domain=name, M=M, evaluation_grid_M=128, **cold,
                                interpolation="identity" if plan["identity"] else plan["note"])
                save_case(directory, tag, rows, measured)
                print(f"[E4] {name} {method} M={M}: median masked={np.median([r['err_masked'] for r in rows]):.4e}, online={measured['b_s']*1e3:.3f} ms", flush=True)
                del predicted
            del system, reference, free
            gc.collect()
            # Restore references for the optional second grid after releasing all solves.
            reference, free = exact_reference(directory, ns, name, xi)
    note = """# B2 point-source protocol

B2c uses the unchanged Shortley-Weller stencil of WP2 and a reused COLAMD sparse LU. The assembly here is vectorised but checked against the archived row-wise matrix. Boundary data are evaluated at the actual first axial intersections with the disk or polygon, not at exterior grid nodes. A physically collapsed row is a Dirichlet identity with its prescribed datum.

B2d uses bilinear mass spreading to the four surrounding cell centres. Weights on inactive/Dirichlet-identity rows are discarded and the surviving weights are renormalised to unit integrated mass. If no centre survives, the nearest active non-Dirichlet centre is used. Each physical source remains unchanged in the reference; retained centres, fallback, centroid displacement and mass are recorded per query. There is no corrector error for this route. Its maximum absolute discrepancy is restricted to the same fixed physical mask as its relative error; the unmasked near-source band is reported separately.

All comparisons use the same original 1000 WP1 physical sources and the M128 active cell-centre receivers. The fixed mask radius is 11.72 physical units, not a changing number of grid cells. M256 correctors are interpolated to these same receivers by bilinear interpolation with physical SW-cut extrapolated ghost values. Tiny-cut ghost extrapolation uses its boundary value only; no source snapping is applied to B2c. Offline setup is the median of three independent Python workers; online timings contain RHS assembly, sparse back-substitution, interpolation where needed, analytic singularity add-back for B2c, and returned host fields. CPU thread setting: eight. Three warm-ups and twenty full batches of 1000 queries are measured.
"""
    (Path(directory) / "wp1b_B2_pointsource_note.md").write_text(note, encoding="utf-8")
    for stage in ("E4a", "E4b"):
        write(addon(directory) / f"status_{stage}.json", dict(status="complete", completed=now(), reason="Three domains; B2c M128/M256 and B2d M128; fixed receivers and mask; cold setup and 20 batch timings"))
    refresh_tables(directory)


def corner_sources(directory, ns, name):
    geom = geometry(ns, name)
    vertices = geom.polygon()
    edges = np.roll(vertices, -1, axis=0) - vertices
    orientation = np.sign(np.sum(sw.cross(vertices, np.roll(vertices, -1, axis=0))))
    normals = orientation * np.column_stack((-edges[:, 1], edges[:, 0])) / np.linalg.norm(edges, axis=1)[:, None]
    points, records = [], []
    for i, vertex in enumerate(vertices):
        before = edges[i - 1] / np.linalg.norm(edges[i - 1])
        after = edges[i] / np.linalg.norm(edges[i])
        turn = math.atan2(orientation * sw.cross(before, after), np.dot(before, after))
        angle = math.pi - turn
        bisector = normals[i - 1] + normals[i]
        if np.linalg.norm(bisector) < 1e-12:
            bisector = normals[i]
        bisector /= np.linalg.norm(bisector)
        # The average inward normals points into the wide interior angle too.
        if not geom.inside((vertex + 1e-5 * bisector)[None])[0]:
            bisector *= -1
        for d in (0.5, 1, 2, 5, 15):
            point = vertex + d * (500 / 128) * bisector
            valid = bool(geom.inside(point[None])[0])
            adjacent = []
            for edge_id in ((i - 1) % len(vertices), i):
                a, b = vertices[edge_id], vertices[(edge_id + 1) % len(vertices)]
                on_box = any(np.isclose(a[k], v) and np.isclose(b[k], v)
                             for k in (0, 1) for v in (geom.bbox_min[k], geom.bbox_max[k]))
                adjacent.append(bool(on_box))
            row = dict(domain=name, vertex=i, vertex_x=vertex[0], vertex_y=vertex[1],
                       angle_rad=angle, angle_over_pi=angle / math.pi, reentrant=angle > math.pi,
                       d_over_h=d, h=500 / 128, xi_x=point[0], xi_y=point[1],
                       adjacent_edge1_on_box=adjacent[0], adjacent_edge2_on_box=adjacent[1],
                       physical_source_valid=valid)
            records.append(row)
            points.append(point)
    pd.DataFrame(records).to_csv(addon(directory) / "sources" / f"{name}_corners.csv", index=False)
    return np.array(points), records


def load_lgnn(directory, ns, name, q, K):
    if name != "bracket":
        return c3.model_data(directory, dict(domain=name, q=q, K=K), ns)
    path = addon(directory) / "models" / f"bracket_q{q}_K{K}.pt"
    domain = ns["DOMAINS"]["engine_bracket"]
    if not path.exists():
        cold_gpu(directory, dict(method="L", domain=name, q=q, K=K, M=128))
    values = torch.load(path, map_location="cpu", weights_only=False)
    return ns["LGNNModel2D"](domain, q, K, values["alpha"], use_a0=True, alpha_mode="cellwise")


def cold_point_worker(directory, spec, destination):
    ns = cp.load_scope(directory)
    torch.cuda.reset_peak_memory_stats()
    cp.sync()
    begin = time.perf_counter()
    if spec["method"] == "L":
        q, K = int(spec["q"]), int(spec["K"])
        domain = ns["DOMAINS"]["engine_bracket"]
        trained = ns["train_lgnn_cellwise_gpu"](domain, q=q, K=K, n_sources=1024,
            n_boundary=2000, seed=ns["SEED"], sources_per_cell=max(16, math.ceil(1024 / q ** 2)),
            val_sources_per_cell=0, rcond=ns["GPU_BLOCK_RCOND"])
        cp.sync()
        elapsed = time.perf_counter() - begin
        model = trained["model"]
        model_metadata = dict(q=q, K=K, fit_s=elapsed, boundary_points=2000,
            training_sources=int(trained["actual_Ns"]),
            occupied_source_cells=int(trained["occupied_source_cells"]),
            sources_per_occupied_cell=max(16, math.ceil(1024 / q ** 2)),
            solver="GPU bounding-box MFS-SVD/Arnoldi", seed=ns["SEED"], precision="float64",
            provenance="New reusable fit; q10 K2 from current _section43_field_pair; not a fixed-source fit",
            alpha_mode="cellwise", peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
        path = addon(directory) / "models" / f"bracket_q{q}_K{K}.pt"
        if not path.exists():
            torch.save(dict(alpha=model.alpha.detach().cpu(), metadata=model_metadata), path)
            write(addon(directory) / "bracket_model.json", model_metadata)
        storage = model.alpha.numel() * model.alpha.element_size() + target_points(ns, "bracket").nbytes
        record = dict(fit_s=elapsed, persistent_mib=storage / 2 ** 20)
    else:
        plan = mfs_plan(ns, spec["domain"], int(spec["N_s"]), float(spec["eta"]), M=int(spec["M"]))
        cp.sync()
        elapsed = time.perf_counter() - begin
        record = dict(factor_s=plan["factor"]["factor_time_s"], basis_s=elapsed - plan["factor"]["factor_time_s"],
                      persistent_mib=sum(ns["g47_storage_bytes"](plan).values()) / 2 ** 20,
                      rank=plan["factor"]["rank"], cond_A=plan["factor"]["cond_A"])
    write(destination, dict(**record, **spec, A_s=elapsed, pid=os.getpid(),
                            peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                            cpu_threads=8, dtype="float64"))


def cold_gpu(directory, spec):
    tag = "_".join(f"{k}{v}" for k, v in spec.items())
    rows = []
    for repeat in range(3):
        destination = addon(directory) / "cold" / f"{tag}_r{repeat}.json"
        if not destination.exists():
            with destination.with_suffix(".log").open("w", encoding="utf-8") as log:
                subprocess.run([sys.executable, str(ROOT / "point_experiments.py"),
                    "--directory", str(directory), "--cold-point-spec", json.dumps(spec),
                    "--destination", str(destination)], stdout=log, stderr=subprocess.STDOUT, check=True)
        rows.append(c3.read(destination))
    return dict(A_s=float(np.median([r["A_s"] for r in rows])),
                A_q1_s=float(np.percentile([r["A_s"] for r in rows], 25)),
                A_q3_s=float(np.percentile([r["A_s"] for r in rows], 75)),
                persistent_mib=rows[0]["persistent_mib"], offline_repeats=3,
                offline_origin="three independent cold GPU point-plan workers")


def mfs_plan(ns, name, N_s, eta, M=128):
    domain = ns["DOMAINS"]["engine_bracket" if name == "bracket" else name]
    factor = ns["g47_mfs_factor"](cp.mfs_geometry(domain), N_s, eta)
    target = torch.as_tensor(target_points(ns, name, M), device=ns["DEVICE"], dtype=torch.float64)
    exterior = torch.as_tensor(factor["exterior"], device=target.device, dtype=torch.float64)
    basis = torch.cat((cp.phi(target, exterior), torch.ones((len(target), 1), device=target.device)), dim=1)
    return dict(factor=factor, target=target, exterior=exterior, basis=basis,
                boundary=torch.as_tensor(factor["boundary"], device=target.device, dtype=torch.float64))


def attach_corner_metadata(rows, metadata):
    for row, original in zip(rows, metadata):
        row.update(original)
    return rows


def bracket_reference(directory, ns, physical_sources, target):
    root = addon(directory)
    key = hashlib.sha256(np.asarray(physical_sources, dtype=np.float64).tobytes()).hexdigest()[:16]
    cache = root / "references" / f"bracket_corrector_reference_{key}.npz"
    if cache.exists():
        with np.load(cache) as data:
            return data["fine"], data["coarse"], data["free"]
    geom = geometry(ns, "bracket")
    fields = []
    for M in (512, 1024):
        print(f"[E7/reference] bracket M={M}: {len(physical_sources)} sources, SW smooth corrector", flush=True)
        available = psutil.virtual_memory().available / 2 ** 30
        if available < 1.2:
            raise MemoryError(f"Insufficient RAM for the allowed M1024 reference: {available:.2f} GiB available")
        with sw.PeakRSS() as memory:
            system = sw.build_system(geom, M)
            start = time.perf_counter()
            predicted = sw.predict(system, physical_sources, target, chunk=2)
            elapsed = time.perf_counter() - start
        fields.append(predicted)
        write(root / "references" / f"bracket_M{M}_memory_{key}.json",
              dict(M=M, sources=len(physical_sources), available_before_gib=available,
                   peak_rss_gib=memory.peak_bytes / 2 ** 30, persistent_mib=system["storage_bytes"] / 2 ** 20,
                   factor_time_s=system["factor_time_s"], solve_and_sample_s=elapsed,
                   receivers=len(target), fine_unknowns=len(system["active"])))
        del system
        gc.collect()
    free = sw.free_field(target, physical_sources)
    np.savez_compressed(cache, sources=physical_sources, fine=fields[1], coarse=fields[0], free=free)
    return fields[1], fields[0], free


def reference_resolution(reference, coarse, free, target, xi, delta=False):
    difference = reference - coarse
    masked = np.linalg.norm(target[None] - xi[:, None], axis=-1) > MASK_RADIUS
    return dict(err_corrector=np.linalg.norm(difference, axis=1) / np.linalg.norm(reference - free, axis=1),
                err_masked=np.linalg.norm(np.where(masked, difference, 0), axis=1) /
                           np.linalg.norm(np.where(masked, reference, 0), axis=1),
                err_abs=np.max(np.abs(np.where(masked, difference, 0) if delta else difference), axis=1))


def run_e7(directory):
    ns = cp.load_scope(directory)
    geom = geometry(ns, "bracket")
    target = target_points(ns, "bracket")
    test = sources(directory, ns, "bracket", count=200, seed=20261007)
    tune = sources(directory, ns, "bracket", label="tune", count=200, seed=20261008)
    corner_all, information_all = corner_sources(directory, ns, "bracket")
    valid = np.array([v["physical_source_valid"] for v in information_all])
    corners = corner_all[valid]
    information = [v for v in information_all if v["physical_source_valid"]]
    combined = np.concatenate((test, tune, corners))
    fine, coarse, free_all = bracket_reference(directory, ns, combined, target)
    reference, ref_tune, ref_corners = np.split(fine, [len(test), len(test) + len(tune)])
    free, free_tune, free_corners = np.split(free_all, [len(test), len(test) + len(tune)])
    res = reference_resolution(reference, coarse[:len(test)], free, target, test)
    res_corners = reference_resolution(ref_corners, coarse[len(test) + len(tune):], free_corners, target, corners)
    res_delta = reference_resolution(reference, coarse[:len(test)], free, target, test, delta=True)
    res_corner_delta = reference_resolution(ref_corners, coarse[len(test) + len(tune):], free_corners, target, corners, delta=True)
    resolution_rows = []
    for group, xi, floor in (("test", test, res), ("corners", corners, res_corners)):
        for i, s in enumerate(xi):
            resolution_rows.append(dict(set=group, source_index=i, xi_x=s[0], xi_y=s[1],
                                       **{k: v[i] for k, v in floor.items()},
                                       nominal_second_order_Richardson_corrector=floor["err_corrector"][i] / 3))
    pd.DataFrame(resolution_rows).to_csv(addon(directory) / "bracket_reference_resolution.csv", index=False)
    q, K = BRACKET_PAIR
    tag = f"E7_point_bracket_Lq{q}_K{K}_M128"
    corner_tag = f"corner_bracket_Lq{q}_K{K}_M128"
    if not case_done(directory, tag) or not case_done(directory, corner_tag):
        model = load_lgnn(directory, ns, "bracket", q, K)
        if not case_done(directory, tag):
            def apply():
                return cp.lgnn_points(ns, model, target, test)
            pred = apply().numpy()
            rows = metric_records(ns, "bracket", test, target, reference, free, pred,
                                  resolution=res, method="L", q=q, K=K, M=128)
            timing = batch_timing(directory, tag, apply, len(test), device="cuda")
            timing.update(method="L", domain="bracket", q=q, K=K, M=128,
                          **cold_gpu(directory, dict(method="L", domain="bracket", q=q, K=K, M=128)))
            save_case(directory, tag, rows, timing)
        if not case_done(directory, corner_tag):
            pred = cp.lgnn_points(ns, model, target, corners).numpy()
            rows = metric_records(ns, "bracket", corners, target, ref_corners, free_corners, pred,
                                  resolution=res_corners, method="L", q=q, K=K, M=128)
            save_case(directory, corner_tag, attach_corner_metadata(rows, information))
        del model
        cp.release()
    tuning_rows = []
    for N_s in (128, 512, 1024):
        best_eta = None
        best_error = np.inf
        for eta in (0.5, 1, 2, 4):
            path = addon(directory) / "chunks" / f"E7_tune_Ns{N_s}_eta{eta}.json"
            if path.exists():
                trial = c3.read(path)
            else:
                try:
                    plan = mfs_plan(ns, "bracket", N_s, eta)
                    pred = cp.mfs_predict(plan, tune, "bracket").numpy()
                    error = np.linalg.norm(pred - ref_tune, axis=1) / np.linalg.norm(ref_tune - free_tune, axis=1)
                    trial = dict(domain="bracket", N_s=N_s, eta=eta, status="valid",
                                 median_err_corrector=float(np.median(error)), rank=plan["factor"]["rank"],
                                 cond_A=plan["factor"]["cond_A"], Nb=len(plan["boundary"]))
                    del plan, pred
                    cp.release()
                except ValueError as error:
                    trial = dict(domain="bracket", N_s=N_s, eta=eta, status="invalid_exterior_geometry", error=str(error))
                write(path, trial)
            tuning_rows.append(trial)
            if trial["status"] == "valid" and trial["median_err_corrector"] < best_error:
                best_eta, best_error = eta, trial["median_err_corrector"]
        if best_eta is None:
            raise RuntimeError(f"No valid outward-normal MFS geometry for bracket N_s={N_s}")
        tag = f"E7_point_bracket_M_Ns{N_s}_M128"
        corner_tag = f"corner_bracket_M_Ns{N_s}_M128"
        if case_done(directory, tag) and case_done(directory, corner_tag):
            continue
        print(f"[E7] bracket MFS N_s={N_s}, eta={best_eta} selected on independent 200-source tuning set", flush=True)
        cold = cold_gpu(directory, dict(method="M", domain="bracket", N_s=N_s, eta=best_eta, M=128))
        plan = mfs_plan(ns, "bracket", N_s, best_eta)
        if not case_done(directory, tag):
            def apply():
                return cp.mfs_predict(plan, test, "bracket")
            pred = apply().numpy()
            rows = metric_records(ns, "bracket", test, target, reference, free, pred, resolution=res,
                                  method="M", N_s=N_s, eta=best_eta, M=128,
                                  rank=plan["factor"]["rank"], cond_A=plan["factor"]["cond_A"])
            timing = batch_timing(directory, tag, apply, len(test), device="cuda")
            timing.update(method="M", domain="bracket", N_s=N_s, eta=best_eta, M=128,
                          **cold,
                          rank=plan["factor"]["rank"], cond_A=plan["factor"]["cond_A"])
            save_case(directory, tag, rows, timing)
        if not case_done(directory, corner_tag):
            pred = cp.mfs_predict(plan, corners, "bracket").numpy()
            rows = metric_records(ns, "bracket", corners, target, ref_corners, free_corners, pred,
                                  resolution=res_corners, method="M", N_s=N_s, eta=best_eta, M=128,
                                  rank=plan["factor"]["rank"], cond_A=plan["factor"]["cond_A"])
            save_case(directory, corner_tag, attach_corner_metadata(rows, information))
        del plan
        cp.release()
    pd.DataFrame(tuning_rows).to_csv(addon(directory) / "bracket_MFS_tuning.csv", index=False)
    cold = cold_sw(directory, ns, "bracket", 128)
    system = sw.build_system(geom, 128)
    for method in ("B2c", "B2d"):
        tag = f"E7_point_bracket_{method}_M128"
        corner_tag = f"corner_bracket_{method}_M128"
        delta = method == "B2d"
        if not case_done(directory, tag):
            def apply():
                result = sw.predict(system, test, target, route="delta" if delta else "corrector")
                return result[0] if delta else result
            predicted = apply()
            rows = metric_records(ns, "bracket", test, target, reference, free, predicted, delta=delta,
                                  resolution=res_delta if delta else res, method=method, M=128)
            if delta:
                _, _, delta_meta = sw.delta_rhs(system, test)
                for i, row in enumerate(rows):
                    row.update({k: v[i].item() for k, v in delta_meta.items()})
            timing = batch_timing(directory, tag, apply, len(test))
            timing.update(method=method, domain="bracket", M=128, **cold)
            save_case(directory, tag, rows, timing)
        if not case_done(directory, corner_tag):
            predicted = sw.predict(system, corners, target, route="delta" if delta else "corrector")
            if delta:
                predicted = predicted[0]
            rows = metric_records(ns, "bracket", corners, target, ref_corners, free_corners, predicted,
                                  delta=delta, resolution=res_corner_delta if delta else res_corners,
                                  method=method, M=128)
            if delta:
                for row in rows:
                    row["err_abs"] = np.nan
            save_case(directory, corner_tag, attach_corner_metadata(rows, information))
    note = f"""# Engine bracket point-source reference

The existing bracket geometry (26 vertices, no holes) and its selected q=10, K=2 pair are used. A new cross-source reusable cellwise LGNN is fitted with the original GPU MFS-SVD/Arnoldi solver, because the selected old field was a fixed-source fit. Metadata and fit cost are deposited in point_addendum/bracket_model.json.

The reference is the singularity-subtracted Shortley-Weller harmonic corrector, evaluated at the same M128 physical receivers, plus the exact free-space logarithm. Finest grids: M512 and M1024. The available host RAM is about 4--5 GiB on a 16-GiB machine before the experiment, so the explicitly permitted M1024 alternative is used instead of risking an M2048 LU factorisation. Per-process peaks and factor storage are recorded. Correctors are bilinearly interpolated with axial cut-boundary extrapolated ghosts; the analytic singularity is never interpolated.

The full difference between the two finest references is used as the empirical resolution estimate. A nominal second-order Richardson estimate (difference / 3) is also deposited, but not used to promise a rigorous bound: re-entrant corners can reduce the order. Method discrepancies below the empirical resolution are printed as 'below reference resolution'; unsuppressed discrepancies are retained only in explicit diagnostic columns. This is a resolution estimate, not a certified error bound.

Test: 200 independent WP1-rule sources, seed 20261007. Tuning: 200 distinct sources, seed 20261008. Eta candidates are 0.5, 1, 2, 4; the median corrector discrepancy on the tuning set selects eta separately for each of 128, 512, 1024 MFS sources. Exterior-normal geometries entering the actual bracket are recorded as invalid, not silently accepted. Condition numbers and retained ranks are recorded. No bracket edge coincides with a bounding-box face, so M+I is not applicable and is omitted rather than inventing mirrors.

The requested vertex bisectors at d/h = 0.5, 1, 2, 5, 15 are generated for all 26 vertices, with actual interior angles. {int(np.sum(~valid))} requested positions leave the physical bracket due to its finite-width features; these are retained as invalid in the source-configuration CSV and not treated as interior Green queries. The {int(np.sum(valid))} valid stress positions are evaluated separately from the 200 random sources. No source is moved to make an experiment pass.
"""
    (Path(directory) / "wp1b_bracket_reference_note.md").write_text(note, encoding="utf-8")
    write(addon(directory) / "status_E7.json", dict(status="complete", completed=now(),
          reason="Reusable q10 K2; independent tuning; M1024/M512 SW reference; empirical resolution; random and corner comparisons"))
    refresh_tables(directory)
    plot_figures(directory)


def run_e6(directory):
    ns = cp.load_scope(directory)
    for name in ("square", "triangle"):
        xi, information = corner_sources(directory, ns, name)
        target = target_points(ns, name)
        reference, free = exact_reference(directory, ns, name, xi, label="corners")
        for q, K in cp.PAIRS[name]:
            tag = f"corner_{name}_Lq{q}_K{K}_M128"
            if not case_done(directory, tag):
                model = load_lgnn(directory, ns, name, q, K)
                pred = cp.lgnn_points(ns, model, target, xi).numpy()
                rows = metric_records(ns, name, xi, target, reference, free, pred, method="L", q=q, K=K, M=128)
                save_case(directory, tag, attach_corner_metadata(rows, information))
                del model, pred
                cp.release()
        for method, counts in (("M", (128, 512, 1024)), ("MI", (64, 512))):
            for N_s in counts:
                tag = f"corner_{name}_{method}_Ns{N_s}_M128"
                if case_done(directory, tag):
                    continue
                plan = mfs_plan(ns, name, N_s, 4)
                pred = cp.mfs_predict(plan, xi, name, mirrors=method == "MI").numpy()
                rows = metric_records(ns, name, xi, target, reference, free, pred,
                                      method=method, N_s=N_s, eta=4, M=128,
                                      rank=plan["factor"]["rank"], cond_A=plan["factor"]["cond_A"])
                save_case(directory, tag, attach_corner_metadata(rows, information))
                del plan, pred
                cp.release()
        system = sw.build_system(geometry(ns, name), 128)
        for method in ("B2c", "B2d"):
            tag = f"corner_{name}_{method}_M128"
            if case_done(directory, tag):
                continue
            if method == "B2d":
                pred, _ = sw.predict(system, xi, target, route="delta")
            else:
                pred = sw.predict(system, xi, target)
            rows = metric_records(ns, name, xi, target, reference, free, pred,
                                  delta=method == "B2d", method=method, M=128)
            if method == "B2d":
                for row in rows:
                    row["err_abs"] = np.nan
            save_case(directory, tag, attach_corner_metadata(rows, information))
        del system
    write(addon(directory) / "status_E6.json", dict(status="complete", completed=now(),
          reason="Required square/triangle corner sets complete; GFNO corners appended after E5. Optional heptagon omitted: no accepted reusable model."))
    refresh_tables(directory)
    plot_figures(directory)


def plot_figures(directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    bands = pd.read_csv(Path(directory) / "wp1b_bands.csv")
    grids = [M for M in (128, 64) if (bands.M == M).any()]
    domains = [n for n in ("circle", "square", "triangle", "bracket") if (bands.domain == n).any()]
    fig, axes = plt.subplots(len(grids), len(domains), figsize=(4.0 * len(domains), 3.5 * len(grids)), squeeze=False)
    colours = {"L": "#146c94", "M128": "#27855c", "M512": "#b3413e", "MI": "#8b60a5", "B2c": "#d38c23", "GFNO": "#222222"}
    markers = {"L": "o", "M128": "s", "M512": "D", "MI": "v", "B2c": "^", "GFNO": "x"}
    upper = [2, 5, 15, 60, 250]
    labels = ["(0,2]", "(2,5]", "(5,15]", "(15,60]", "(60,250]"]
    for a, M in enumerate(grids):
        for b, domain in enumerate(domains):
            axis = axes[a, b]
            subset = bands[(bands.domain == domain) & (bands.M == M)]
            if not len(subset):
                axis.set_axis_off()
                axis.text(.5, .5, "M=64 comparison not requested", ha="center", va="center", transform=axis.transAxes, color="0.4")
                continue
            for method, N_s, key in (("L", None, "L"), ("M", 128, "M128"), ("M", 512, "M512"),
                                    ("M+I", 64, "MI"), ("B2c", None, "B2c"), ("GFNO", None, "GFNO")):
                part = subset[subset.method == method]
                if method == "L":
                    part = part[part.q == (10 if domain == "bracket" else 16)]
                if N_s is not None:
                    part = part[part.N_s == N_s]
                # A separate trace for each box-face stratum; do not pool medians.
                for box, group in part.groupby("edge_on_box_face", dropna=False):
                    values = [pd.to_numeric(group.loc[group.band.str.endswith(f", {float(high)}]"), "median_err_corrector"], errors="coerce").median()
                              for high in upper]
                    if np.any(np.isfinite(values)):
                        label = f"{method}" + (f", Ns={N_s}" if N_s else "") + f", box={bool(box)}"
                        axis.plot(range(5), values, marker=markers[key], color=colours[key],
                                  linestyle="--" if not box and domain == "triangle" else "-", label=label)
            axis.set_yscale("log")
            axis.set_xticks(range(5), labels, rotation=35, ha="right")
            axis.set_title(f"{domain}, M={M}")
            axis.set_ylabel("Median corrector discrepancy")
            axis.grid(axis="y", alpha=0.2)
    handles = [Line2D([], [], marker=markers[key], color=colours[key], label=label)
               for key, label in (("L", "L, q=16 (bracket: q=10)"), ("M128", "M, Ns=128"),
                                  ("M512", "M, Ns=512"), ("MI", "M+I, Ns=64"),
                                  ("B2c", "B2c"), ("GFNO", "Geo-FNO, M=64"))]
    handles += [Line2D([], [], color="0.4", ls="-", label="Triangle: leg"),
                Line2D([], [], color="0.4", ls="--", label="Triangle: hypotenuse")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .91))
    for extension in ("png", "pdf"):
        fig.savefig(addon(directory) / "figures" / f"F3_addendum.{extension}", dpi=1000, bbox_inches="tight")
    plt.close(fig)
    corner_path = Path(directory) / "wp1b_corner_sources.csv"
    if not corner_path.exists():
        return
    frame = pd.read_csv(corner_path)
    domains = list(frame.domain.unique())
    fig, axes = plt.subplots(1, len(domains), figsize=(5 * len(domains), 4), squeeze=False)
    for axis, name in zip(axes[0], domains):
        data = frame[(frame.domain == name) & (frame.method != "B2d")]
        group_keys = ["method", "q", "K", "N_s", "M"]
        for key in group_keys:
            if key not in data:
                data[key] = np.nan
        vertex_markers = ["o", "s", "^", "D", "v", "<", ">", "p", "h", "H", "8", "P", "X"]
        for key, group in data.groupby(group_keys, dropna=False):
            method, q, K, N_s, M = key
            if method == "L" and q not in (16, 10):
                continue
            if method in ("M", "MI", "M+I") and N_s != 512:
                continue
            group = group.copy()
            group["numeric_error"] = pd.to_numeric(group.err_corrector, errors="coerce")
            summary = group.groupby("d_over_h").numeric_error.median()
            colour = colours.get("M512" if method == "M" else "MI" if method == "M+I" else method, "black")
            axis.plot(summary.index, summary.to_numpy(), color=colour, lw=1.8, label=f"{method}, M={M:g}")
            for vertex, samples in group.groupby("vertex"):
                marker = vertex_markers[int(vertex) % len(vertex_markers)]
                facecolour = colour if vertex < len(vertex_markers) else "none"
                axis.scatter(samples.d_over_h, samples.numeric_error, marker=marker,
                             s=14, edgecolors=colour, facecolors=facecolour, alpha=.4, linewidths=.7)
        axis.set(xscale="log", yscale="log", xlabel="Source distance / h", ylabel="Corrector discrepancy", title=name)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(addon(directory) / "figures" / f"corner_sources.{extension}", dpi=1000, bbox_inches="tight")
    plt.close(fig)


def run_stage(directory, stage, function):
    path = addon(directory) / f"status_{stage}.json"
    if path.exists() and c3.read(path)["status"] == "complete":
        print(f"[{stage}] completed results retained", flush=True)
        return
    write(path, dict(status="running", started=now(), reason="Checkpoint-3 point-source addendum"))
    update_status(directory)
    try:
        function(directory)
        if not path.exists() or c3.read(path)["status"] != "complete":
            write(path, dict(status="complete", completed=now(), reason="Requested numerical stage complete"))
    except Exception as error:
        write(path, dict(status="failed", failed=now(), error=str(error), traceback=traceback.format_exc()))
        update_status(directory)
        raise


def run_all(directory=None, stages=("E4", "E6", "E7", "E5")):
    directory = initialize(directory)
    from geofno_point import run_e5
    dispatch = dict(E4=run_e4, E6=run_e6, E7=run_e7, E5=run_e5)
    for stage in stages:
        write(addon(directory) / "progress.json", dict(status="running", stage=stage, updated=now(), pid=os.getpid()))
        run_stage(directory, stage, dispatch[stage])
        write_report(directory)
    refresh_tables(directory)
    plot_figures(directory)
    write_report(directory)
    c3.manifest(directory)
    write(addon(directory) / "progress.json", dict(status="complete", updated=now(), pid=os.getpid()))
    return directory


def write_report(directory):
    # Later stages append their tables; this remains an honest interim report.
    status = pd.read_csv(Path(directory) / "delivery_status.csv")
    comparisons = pd.read_csv(addon(directory) / "requirement_comparison.csv")
    report = ["# Checkpoint 3: point-source addendum", "", f"Updated: {now()}", "",
              "## Scope", "", "These point-load experiments complement the distributed-load benchmarks.", "",
              markdown_table(status), "", "## Requirement Integrity", "", markdown_table(comparisons), "",
              "## Nonzero Dirichlet", "",
              "The decomposition is u=v+w, with -Delta v=f, v|Gamma=0, and -Delta w=0, w|Gamma=g. The earlier approximately 0.39 full-field discrepancy was traced to near-boundary differentiation/quadrature, not removed by relabelling it. The archived numerical harmonic-lifting route and the boundary-only circle product-integration verification are distinguished from directly differentiating the learned Green kernel. See DIRICHLET_CORRECTION_EN.md, DIRICHLET_DIAGNOSIS_EN.md, and dirichlet_repair/boundary_repair_summary.csv for the unchanged detailed comparisons. No exact lifting is claimed as evidence of learned-kernel derivative accuracy.", "",
              "## Point-Source Protocol", "",
              "The original 1000 continuous WP1 source positions are unchanged. B2c uses an analytic singularity plus a SW harmonic corrector. B2d uses a disclosed bilinear grid delta and does not receive a corrector score. Receivers are the original M128 active cell centres, and the exclusion radius is fixed at 11.72 physical units. Geo-FNO and its same-grid companions are reported at M64 separately. All new timings are host-to-host; online values are medians of twenty batch averages after three warm-ups. B2 setup is independently rebuilt in three cold processes, and retained storage and peak resident memory are measured.", "",
              "B2d is table-only in the revised F3; Geo-FNO appears only in its M64 panels. Corner sources are a separate stress set, never pooled with the random-source bands. Bracket discrepancies below its measured reference-resolution estimate are censored, not printed as resolved errors.", ""]
    timing = Path(directory) / "wp1b_timings.csv"
    if timing.exists():
        data = pd.read_csv(timing)
        show = [c for c in ("domain", "method", "M", "q", "K", "N_s", "A_s", "b_s", "b_q1_s", "b_q3_s", "persistent_mib", "peak_rss_gib") if c in data]
        report += ["## Measured Timing Rows", "", markdown_table(data[show]), ""]
    (Path(directory) / "CHECKPOINT3_ADDENDUM_EN.md").write_text("\n".join(report), encoding="utf-8")


def launch(directory=None, stages=("E4", "E6", "E7", "E5")):
    directory = initialize(directory)
    launcher = addon(directory) / "launcher.json"
    if launcher.exists():
        old = c3.read(launcher)
        if psutil.pid_exists(old["pid"]):
            process = psutil.Process(old["pid"])
            if abs(process.create_time() - old["create_time"]) < 1:
                raise RuntimeError(f"An addendum worker is already running, PID {old['pid']}")
    logfile = addon(directory) / "logs" / f"coordinator_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    with logfile.open("w", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "-u", str(ROOT / "point_experiments.py"),
            "--directory", str(directory), "--stages", *stages], cwd=str(ROOT),
            stdout=log, stderr=subprocess.STDOUT,
            creationflags=(subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS) if os.name == "nt" else 0)
    record = dict(pid=process.pid, create_time=psutil.Process(process.pid).create_time(),
                  log=str(logfile), started=now(), stages=list(stages))
    write(launcher, record)
    write_report(directory)
    print(json.dumps(record, indent=2), flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory")
    parser.add_argument("--stages", nargs="+", default=["E4", "E6", "E7", "E5"])
    parser.add_argument("--cold-point-spec")
    parser.add_argument("--destination")
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    if args.cold_point_spec:
        cold_point_worker(output(args.directory), json.loads(args.cold_point_spec), args.destination)
    elif args.launch:
        launch(args.directory, tuple(args.stages))
    else:
        run_all(args.directory, tuple(args.stages))
