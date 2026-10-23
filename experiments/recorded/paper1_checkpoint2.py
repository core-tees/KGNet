"""Paper 1 checkpoint-2 calculations. No original experiment is overwritten."""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "8"
os.environ.setdefault("MPLBACKEND", "Agg")
import ast
import contextlib
import copy
import gc
import hashlib
import io
import inspect
import json
import math
import platform
from pathlib import Path
import subprocess
import sys
import time
import traceback
import types
from datetime import datetime

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DEFAULT_CP1 = Path("D:/博士/research/Green_function/code/gate/results/final/20260926_004606_456718")
PROTOCOL = "review-v4-paper1-20261002"
PAIRS = {"circle": ((4, 3), (16, 3)), "square": ((1, 3), (16, 3)),
         "triangle": ((4, 5), (16, 5))}
_SCOPE = None


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    default=lambda x: x.item() if isinstance(x, np.generic) else str(x)),
                          encoding="utf-8")


def new_run(notebook=None, cp1=None, directory=None, definitions=None):
    notebook = Path(notebook or ROOT / "Section4_20260817.ipynb").resolve()
    cp1 = Path(cp1 or DEFAULT_CP1).resolve()
    directory = Path(directory or ROOT / "paper1_checkpoint2_results" / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "config.json"
    if config_path.exists():
        return directory
    embedded = definitions is not None
    if definitions is None:
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        markers = ("import os\n", "def print_df(", "@dataclass\nclass Domain2D:",
                   "_LATTICE_META_CACHE = {}", "# =========================\n# Torch-first implementations",
                   '"""Thresholded LGNN/AMG', '"""Section 4.7.1:', '"""Section 4.7.2:')
        definitions = []
        for marker in markers:
            matches = ["".join(c.get("source", [])) for c in cells
                       if c.get("cell_type") == "code" and "".join(c.get("source", [])).startswith(marker)]
            if len(matches) != 1:
                raise ValueError(f"Expected one definition cell beginning {marker!r}; found {len(matches)}")
            definitions.append(matches[0])
    if len(definitions) != 8:
        raise ValueError("The frozen numerical runtime must contain eight definition cells")
    write_json(directory / "runtime_cells.json", definitions)
    # This is an explicit, readable source snapshot, not an encoded executable bundle.
    (directory / "paper1_checkpoint2.py").write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")
    write_json(config_path, dict(protocol=PROTOCOL, cp1=str(cp1), notebook=str(notebook),
        notebook_sha256=digest(notebook) if notebook.is_file() and not embedded else None,
        runtime_origin="embedded frozen notebook metadata" if embedded else "source notebook",
        runtime_sha256=digest(directory / "runtime_cells.json"),
        dtype="float64", cpu_threads=8, offline_repeats=3, warmup_batches=3,
        timed_batches=20, distributed_queries=50, point_queries=1000, point_tune=200,
        mask_radius=11.72, point_grid=128, memory_limit_gib=7,
        fft_backend="all-images-merged-v1", self_scheme="square",
        note="CP1 retained unchanged. LGNN coefficients reconstructed from seeded CP1 settings; audited against saved errors."))
    for name in ("models", "cold", "timings", "references", "figures", "chunks"):
        (directory / name).mkdir(exist_ok=True)
    print(f"[CP2] output: {directory}", flush=True)
    return directory


def load_scope(directory):
    global _SCOPE
    directory = Path(directory)
    if _SCOPE is not None and _SCOPE.get("CP2_DIRECTORY") == str(directory):
        return _SCOPE
    module = types.ModuleType("cp2_runtime")
    sys.modules[module.__name__] = module
    ns = module.__dict__
    ns.update(RUN_SECTION45=False, CP2_DIRECTORY=str(directory))
    sources = json.loads((directory / "runtime_cells.json").read_text(encoding="utf-8"))
    with contextlib.redirect_stdout(io.StringIO()):
        for i, source in enumerate(sources):
            tree = ast.parse(source)
            # Load definitions/configuration, never execute prior experiment entry points.
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id.startswith("RUN_SECTION") for t in node.targets):
                    node.value = ast.Constant(False)
            exec(compile(ast.fix_missing_locations(tree), f"cp2_runtime_cell_{i}", "exec"), ns)
    torch.set_num_threads(8)
    torch.set_default_dtype(torch.float64)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ns.update(G47_OUT=directory, G47_RUN_ID=directory.name, G47_N_TEST=50,
              BOUNDARY_POINTS=2000, SECTION44_BASE_SOURCES=1024,
              SECTION44_MIN_SOURCES_PER_CELL=16)
    if ns["DEVICE"].type != "cuda":
        raise RuntimeError("The requested same-device benchmark requires CUDA; CPU timings are not substituted.")
    _SCOPE = ns
    return ns


def config(directory):
    return json.loads((Path(directory) / "config.json").read_text(encoding="utf-8"))


def sync():
    torch.cuda.synchronize()


def release():
    gc.collect()
    torch.cuda.empty_cache()


def save_table(directory, name, records, keys=None):
    path = Path(directory) / name
    df = pd.DataFrame(records)
    if keys and path.exists():
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
        df = df.drop_duplicates(keys, keep="last")
    df.to_csv(path, index=False)
    print(f"[CP2] {name}: {len(df)} rows", flush=True)
    return df


def model_path(directory, name, q, K):
    return Path(directory) / "models" / f"{name}_q{q}_K{K}.pt"


def load_model(directory, name, q, K):
    ns = load_scope(directory)
    path = model_path(directory, name, q, K)
    if not path.exists():
        cold_repeats(directory, {"method": "LGNN", "domain": name, "q": q, "K": K, "M": 64})
    data = torch.load(path, map_location="cpu", weights_only=False)
    model = ns["LGNNModel2D"](ns["DOMAINS"][name], q, K, data["alpha"],
                             use_a0=True, alpha_mode="cellwise")
    model.solver_backend = data["metadata"]["solver_backend"]
    return model


def point_grid(ns, domain, M=128):
    _, _, points, mask, _ = ns["cell_centered_grid"](domain, M)
    return points[np.asarray(mask).ravel()], np.asarray(mask).astype(bool)


def phi(target, source):
    difference = target[..., None, :] - source[..., None, :, :]
    return (-1.0 / (2 * math.pi)) * torch.log(torch.linalg.vector_norm(difference, dim=-1).clamp_min(1e-14))


def mfs_plan(ns, domain, Ns, eta):
    mfs_domain = mfs_geometry(domain)
    factor = ns["g47_mfs_factor"](mfs_domain, int(Ns), float(eta))
    points, _ = point_grid(ns, domain)
    target = torch.as_tensor(points, device=ns["DEVICE"], dtype=torch.float64)
    exterior = torch.as_tensor(factor["exterior"], device=ns["DEVICE"], dtype=torch.float64)
    basis = torch.cat((phi(target, exterior), torch.ones((len(target), 1), device=target.device)), dim=1)
    return dict(factor=factor, target=target, exterior=exterior, basis=basis,
                boundary=torch.as_tensor(factor["boundary"], device=target.device))


def mfs_geometry(domain):
    mfs_domain = domain
    if domain.name == "square" and domain.vertices is None:
        mfs_domain = copy.copy(domain)
        x0, y0 = domain.bbox_min
        x1, y1 = domain.bbox_max
        mfs_domain.vertices = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return mfs_domain


def image_sources(source, name):
    if name == "triangle":
        signs = source.new_tensor([[-1, 1], [1, -1], [-1, -1]])
        return source[:, None] * signs[None], source.new_tensor([-1, -1, 1])
    blocks, weights = [], []
    for y in (-1, 0, 1):
        for x in (-1, 0, 1):
            if not (x or y):
                continue
            a = source.clone()
            for axis, index in enumerate((x, y)):
                if index:
                    a[:, axis] = (-source[:, axis]) if index == -1 else (1000 - source[:, axis])
            blocks.append(a)
            weights.append((-1) ** (int(x != 0) + int(y != 0)))
    return torch.stack(blocks, dim=1), source.new_tensor(weights)


def particular_points(target, source, name, mirrors=False):
    values = phi(target[None], source[:, None]).squeeze(-1)
    if mirrors and name != "circle":
        images, signs = image_sources(source, name)
        values = values + (phi(target[None], images) * signs).sum(-1)
    return values


@torch.inference_mode()
def mfs_predict(plan, sources, name, mirrors=False, batch=32):
    results = []
    for start in range(0, len(sources), batch):
        source = torch.as_tensor(sources[start:start + batch], device=plan["target"].device, dtype=torch.float64)
        boundary = particular_points(plan["boundary"], source, name, mirrors)
        coefficients = -boundary @ plan["factor"]["P"].T
        result = particular_points(plan["target"], source, name, mirrors) + coefficients @ plan["basis"].T
        results.append(result.cpu())
    return torch.cat(results)


@torch.inference_mode()
def lgnn_points(ns, model, targets, sources, batch=8):
    domain = model.domain
    target = torch.as_tensor(domain.normalize(np.asarray(targets)), device=ns["DEVICE"], dtype=torch.float64)
    lattice = ns["lattice_metadata_qK"](model.q, model.K, device=ns["DEVICE"], domain=domain)["m"]
    lengths = target.new_tensor(domain.L)
    results = []
    for start in range(0, len(sources), batch):
        src = torch.as_tensor(domain.normalize(np.asarray(sources[start:start + batch])), device=target.device, dtype=torch.float64)
        y = model.q * src
        r = y.floor().long().clamp(0, model.q - 1)
        theta = y - r
        even = (lattice[None] - r[:, None]).remainder(2) == 0
        images = torch.where(even, lattice[None] + theta[:, None], lattice[None] + 1 - theta[:, None])
        images = images / model.q
        alpha = model._image_alpha_cell[r[:, 1], r[:, 0]]
        parts = []
        for i in range(0, len(target), 2048):
            t = target[i:i + 2048]
            free_r = torch.linalg.vector_norm((t[None] - src[:, None]) * lengths, dim=-1)
            value = ns["phi_laplace_torch"](free_r) + model.a0
            image_r = torch.linalg.vector_norm((t[None, :, None] - images[:, None]) * lengths, dim=-1)
            basis = ns["phi_laplace_torch"](image_r)
            # Retain the original GEMV reduction for large, cancelling coefficients.
            value = value + torch.stack([basis[j] @ alpha[j] for j in range(len(src))])
            parts.append(value)
        results.append(torch.cat(parts, dim=1).cpu())
    return torch.cat(results)


def cold_worker(directory, specification, destination):
    ns = load_scope(directory)
    domain = ns["DOMAINS"][specification["domain"]]
    release()
    # CUDA context/import setup is excluded, matching the CP1 convention.
    torch.empty(1, device=ns["DEVICE"])
    sync()
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    if specification["method"] == "LGNN":
        trained = ns["_section45_train_manual_model"](domain.name, specification)
        sync()
        fit = time.perf_counter() - begin
        plan = ns["build_merged_image_fft_plan"](trained["model"], domain, specification["M"],
                    dtype=torch.float64, device=ns["DEVICE"], self_scheme="square")
        sync()
        before_first_apply = time.perf_counter() - begin
        dummy = torch.zeros((50, specification["M"], specification["M"]), dtype=torch.float64)
        ns["apply_merged_image_fft_batch"](trained["model"], domain, dummy, plan).cpu()
        sync()
        elapsed = time.perf_counter() - begin
        path = model_path(directory, domain.name, specification["q"], specification["K"])
        if not path.exists():
            torch.save({"alpha": trained["model"].alpha.detach().cpu(),
                        "provenance": "seeded reconstruction, not recovered CP1 weights",
                        "metadata": {k: v for k, v in trained.items() if isinstance(v, (str, int, float, bool))}}, path)
        phases = dict(fit_s=fit, plan_s=elapsed - fit,
                      kernel_storage_s=before_first_apply - fit,
                      fft_first_use_s=elapsed - before_first_apply)
    elif specification["method"] == "B1":
        factor = ns["g47_mfs_factor"](mfs_geometry(domain), specification["Ns"], specification["eta"])
        plan = ns["g47_mfs_grid_plan"](domain, specification["M"], specification["Ns"], specification["eta"], factor)
        dummy = torch.zeros((50, specification["M"], specification["M"]), dtype=torch.float64)
        ns["g47_mfs_predict"](dummy, plan, domain).cpu()
        sync()
        elapsed = time.perf_counter() - begin
        phases = plan["offline_phases"]
    else:
        plan = mfs_plan(ns, domain, specification["Ns"], specification["eta"])
        sync()
        elapsed = time.perf_counter() - begin
        phases = dict(factor_s=plan["factor"]["factor_time_s"],
                      basis_s=elapsed - plan["factor"]["factor_time_s"])
    storage = ns["g47_storage_bytes"](plan)
    if specification["method"] == "LGNN":
        phases.update(image_chunk=plan["image_chunk"], mapping_cached=plan["mapping_cached"],
                      fft_pad=plan["pad"], max_sample_batch=plan["max_sample_batch"])
    write_json(destination, dict(**specification, measurement_version=2, offline_s=elapsed, **phases,
            persistent_mib=sum(storage.values()) / 2**20,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            pid=os.getpid(), cpu_threads=torch.get_num_threads()))


def cold_repeats(directory, specification):
    directory = Path(directory)
    tag = "_".join(f"{k}{v}" for k, v in specification.items())
    rows = []
    for repeat in range(3):
        path = directory / "cold" / f"{tag}_v2_r{repeat}.json"
        if not path.exists():
            release()
            logfile = path.with_suffix(".log")
            with logfile.open("w", encoding="utf-8") as log:
                subprocess.run([sys.executable, str(ROOT / "paper1_checkpoint2.py"),
                    "worker", "--directory", str(directory), "--spec", json.dumps(specification),
                    "--destination", str(path)], stdout=log, stderr=subprocess.STDOUT, check=True)
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    return rows


def timing(directory, tag, function, count):
    for _ in range(3):
        value = function()
        del value
    sync()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(20):
        sync()
        start = time.perf_counter()
        value = function()  # function returns CPU fields: transfers are included.
        sync()
        times.append((time.perf_counter() - start) / count)
        del value
    np.save(Path(directory) / "timings" / f"{tag}.npy", times)
    return dict(b_s=float(np.median(times)), b_q1_s=float(np.percentile(times, 25)),
                b_q3_s=float(np.percentile(times, 75)), b_mean_s=float(np.mean(times)),
                repeats=20, warmups=3, queries=count,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)


def distributed_fields(directory, ns, name, M):
    record = json.loads((Path(config(directory)["cp1"]) / f"loads_{name}.json").read_text(encoding="utf-8"))
    parameters = {k: np.asarray(v) for k, v in record["parameters"].items()}
    fields = ns["_evaluate_mms_family"](ns["DOMAINS"][name], M, parameters, output_dtype=np.float64)
    return fields


def distributed_case(directory, name, q, K, M, task):
    path = Path(directory) / "chunks" / f"{task}_{name}_q{q}_K{K}_M{M}_v2.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    print(f"[{task}] {name}, q={q}, K={K}, M={M}", flush=True)
    ns = load_scope(directory)
    cold = cold_repeats(directory, dict(method="LGNN", domain=name, q=q, K=K, M=M))
    model = load_model(directory, name, q, K)
    domain = ns["DOMAINS"][name]
    fields = distributed_fields(directory, ns, name, M)
    source = torch.as_tensor(fields["f"], device="cpu", dtype=torch.float64)
    mask = np.asarray(fields["mask"], dtype=bool)
    exact = np.asarray(fields["u"])
    plan = ns["build_merged_image_fft_plan"](model, domain, M, dtype=torch.float64,
                                            device=ns["DEVICE"], self_scheme="square")
    def apply():
        prediction = ns["apply_merged_image_fft_batch"](model, domain, source, plan)
        return (prediction * plan["domain_mask"]).cpu()
    prediction = apply().numpy()
    errors = np.linalg.norm((prediction - exact)[:, mask], axis=1) / np.linalg.norm(exact[:, mask], axis=1)
    np.save(Path(directory) / "chunks" / f"{path.stem}_errors.npy", errors)
    measured = timing(directory, path.stem, apply, 50)
    row = dict(task=task, method="LGNN", domain=name, q=q, K=K, M=M,
        measurement_version=2, subbatch_size=int(plan["max_sample_batch"]),
        image_chunk=int(plan["image_chunk"]), mapping_cached=bool(plan["mapping_cached"]),
        fft_pad=int(plan["pad"]),
        E_mean=float(errors.mean()), E_median=float(np.median(errors)), E_max=float(errors.max()),
        A_s=float(np.median([r["offline_s"] for r in cold])),
        fit_s=float(np.median([r["fit_s"] for r in cold])),
        plan_s=float(np.median([r["plan_s"] for r in cold])),
        persistent_mib=cold[0]["persistent_mib"],
        backend="all-images-merged-v1", notes="subbatched_v4; host-to-host; square self cell", **measured)
    row["memory_status"] = "within_7GiB" if row["peak_gib"] < 7 else "over_budget"
    write_json(path, row)
    del plan, model, source, fields, prediction
    release()
    return row


def run_a6(directory):
    rows = [distributed_case(directory, name, q, K, 64, "A6")
            for name, pairs in PAIRS.items() for q, K in pairs if not (name == "square" and q == 16)]
    return save_table(directory, "wp2b.csv", rows, ["domain", "q", "K", "M"])


def run_a2(directory):
    rows = []
    for name, K in (("circle", 3), ("triangle", 5)):
        for M in (256, 512):
            try:
                rows.append(distributed_case(directory, name, 16, K, M, "A2"))
            except Exception:
                failure = dict(task="A2", domain=name, q=16, K=K, M=M,
                               status="failed", traceback=traceback.format_exc())
                write_json(Path(directory) / "chunks" / f"A2_{name}_M{M}_failure.json", failure)
                rows.append(failure)
                release()
    result = save_table(directory, "wp2b.csv", rows, ["domain", "q", "K", "M"])
    if "status" in result and result["status"].eq("failed").any():
        raise RuntimeError("At least one A2 configuration failed; the failure rows and tracebacks are preserved")
    return result


@torch.inference_mode()
def square_reference_grid(ns, domain, sources, M=128, terms=1024):
    device = ns["DEVICE"]
    axis = (torch.arange(M, device=device, dtype=torch.float64) + .5) * 500 / M
    wave = torch.arange(1, terms + 1, device=device, dtype=torch.float64) * math.pi / 500
    sine = torch.sin(wave[:, None] * axis[None])
    outputs = []
    for start in range(0, len(sources), 16):
        s = torch.as_tensor(sources[start:start + 16], device=device, dtype=torch.float64)
        def separated(source_eigen, source_transverse):
            low = torch.minimum(axis[None], source_transverse[:, None])
            high = torch.maximum(axis[None], source_transverse[:, None])
            ratio = (.5 * torch.exp(-wave[None, :, None] * (high - low)[:, None])
                     * (-torch.expm1(-2 * wave[None, :, None] * low[:, None]))
                     * (-torch.expm1(-2 * wave[None, :, None] * (500 - high)[:, None]))
                     / (-torch.expm1(-2 * wave[None, :, None] * 500)))
            factors = (2 / 500) * torch.sin(source_eigen[:, None] * wave[None]) / wave[None]
            return (ratio * factors[:, :, None]).transpose(1, 2) @ sine
        gx = separated(s[:, 0], s[:, 1])
        gy = separated(s[:, 1], s[:, 0]).transpose(1, 2)
        use_x = (axis[None, :, None] - s[:, 1, None, None]).abs() >= (axis[None, None, :] - s[:, 0, None, None]).abs()
        outputs.append(torch.where(use_x, gx, gy).cpu())
    return torch.cat(outputs).numpy()


def reference_fields(directory, ns, name, sources, label):
    domain = ns["DOMAINS"][name]
    target, mask = point_grid(ns, domain)
    path = Path(directory) / "references" / f"{name}_{label}.npz"
    if path.exists():
        data = np.load(path)
        if not np.array_equal(data["sources"], sources):
            raise RuntimeError("Cached reference belongs to different physical sources")
        return data["reference"], data["free"]
    print(f"[reference] {name}: {len(sources)} {label} sources, fixed 128^2 receivers", flush=True)
    if name == "circle":
        reference = np.stack([ns["g47_reference_green"](domain, target, source) for source in sources])
    else:
        values = square_reference_grid(ns, domain, sources)
        if name == "triangle":
            values -= square_reference_grid(ns, domain, 500 - sources[:, ::-1])
        reference = values[:, mask]
    free = np.stack([-np.log(np.maximum(np.linalg.norm(target - s, axis=1), 1e-30)) / (2 * math.pi)
                     for s in sources])
    ids = np.arange(0, len(target), max(1, len(target) // 137))
    oracle = ns["g47_reference_green"](domain, target[ids], sources[0])
    gap = float(np.max(np.abs(reference[0, ids] - oracle)))
    if gap > 2e-12:
        raise AssertionError(f"Vectorized reference differs from CP1 series: {gap}")
    np.savez(path, sources=sources, reference=reference, free=free, oracle_max_gap=gap)
    return reference, free


def test_sources(directory, name):
    old = pd.read_csv(Path(config(directory)["cp1"]) / "wp1_pointload.csv")
    selected = old[old.domain == name].drop_duplicates("source_index").sort_values("source_index")
    if len(selected) != 1000:
        raise ValueError("CP1 source list does not contain exactly 1000 queries")
    return selected[["xi_x", "xi_y"]].to_numpy()


def nearest_box_edge(domain, sources):
    if domain.name == "square":
        return np.ones(len(sources), dtype=bool)
    if domain.name == "circle":
        return np.zeros(len(sources), dtype=bool)
    # Right triangle: physical distances to x=0, y=0 and the diagonal.
    distances = np.column_stack((sources[:, 0], sources[:, 1],
                                 (500 - sources.sum(axis=1)) / math.sqrt(2)))
    return np.argmin(distances, axis=1) < 2


def error_records(ns, name, sources, target, reference, free, predicted, **metadata):
    predicted = np.asarray(predicted)
    difference = predicted - reference
    selected = np.linalg.norm(target[None] - sources[:, None], axis=2) > 11.72
    numerator = np.linalg.norm(np.where(selected, difference, 0), axis=1)
    denominator = np.linalg.norm(np.where(selected, reference, 0), axis=1)
    corrector = np.linalg.norm(reference - free, axis=1)
    if np.any(denominator == 0) or np.any(corrector == 0):
        raise FloatingPointError("Zero Green/corrector norm; report rather than hide undefined errors")
    domain = ns["DOMAINS"][name]
    distances = ns["g47_boundary_distance"](domain, sources)
    box = nearest_box_edge(domain, sources)
    return [dict(domain=name, source_index=i, xi_x=s[0], xi_y=s[1],
                 err_masked=numerator[i] / denominator[i],
                 err_corrector=np.linalg.norm(difference[i]) / corrector[i],
                 err_abs=np.max(np.abs(difference[i])), distance_to_boundary=distances[i],
                 nearest_edge_box=bool(box[i]), near_flag=bool(distances[i] < 15), **metadata)
            for i, s in enumerate(sources)]


def summarize_bands(frame, keys, metrics, distance="distance_to_boundary"):
    frame = frame.copy()
    frame["distance_band"] = pd.cut(frame[distance], [0, 2, 5, 15, 60, 250],
                                    include_lowest=True).astype(str)
    near_far = frame.copy()
    near_far["distance_band"] = np.where(near_far[distance] <= 15, "near<=15", "far>15")
    frame = pd.concat([frame, near_far], ignore_index=True)
    rows = []
    for group, data in frame.groupby(keys + ["distance_band"], dropna=False, observed=True):
        common = dict(zip(keys + ["distance_band"], group))
        for metric in metrics:
            values = data[metric].dropna().to_numpy()
            if len(values):
                rows.append(dict(**common, metric=metric, n=len(values), indicative=len(values) < 20,
                    median=np.median(values), p95=np.percentile(values, 95), maximum=np.max(values)))
    return rows


def run_a1(directory):
    ns = load_scope(directory)
    root = Path(directory)
    tuning, conditioning, timing_rows = [], [], []
    output = {"M": [], "MI": []}
    for name in ("circle", "square", "triangle"):
        domain = ns["DOMAINS"][name]
        target, _ = point_grid(ns, domain)
        test = test_sources(directory, name)
        tune = ns["g47_random_sources"](domain, 200, 20260927)
        ref_t, free_t = reference_fields(directory, ns, name, tune, "tune200")
        ref, free = reference_fields(directory, ns, name, test, "test1000")
        methods = ("M",) if name == "circle" else ("M", "MI")
        for Ns in (32, 64, 128, 256, 512, 1024):
            trials = []
            for eta in (.5, 1., 2., 4.):
                path = root / "chunks" / f"A1_tune_{name}_Ns{Ns}_eta{eta}.json"
                if path.exists():
                    record = json.loads(path.read_text(encoding="utf-8"))
                else:
                    plan = mfs_plan(ns, domain, Ns, eta)
                    record = dict(domain=name, Ns=Ns, eta=eta, rank=plan["factor"]["rank"],
                                  cond_A=plan["factor"]["cond_A"], Nb=len(plan["boundary"]))
                    for method in methods:
                        pred = mfs_predict(plan, tune, name, method == "MI").numpy()
                        record[method] = float(np.median(np.linalg.norm(pred - ref_t, axis=1) /
                                                        np.linalg.norm(ref_t - free_t, axis=1)))
                    write_json(path, record)
                    del plan, pred
                    release()
                trials.append(record)
                conditioning.append({k: v for k, v in record.items() if k not in ("M", "MI")})
                for method in methods:
                    tuning.append(dict(domain=name, Ns=Ns, eta=eta, method=method,
                                       median_err_corrector=record[method], samples=200))
            for method in methods:
                selected = min(trials, key=lambda row: row[method])["eta"]
                for eta in sorted(set((selected, 4.))):
                    tag = f"A1_{method}_{name}_Ns{Ns}_eta{eta}"
                    path = root / "chunks" / f"{tag}.csv"
                    if path.exists():
                        rows = pd.read_csv(path).to_dict("records")
                    else:
                        plan = mfs_plan(ns, domain, Ns, eta)
                        pred = mfs_predict(plan, test, name, method == "MI").numpy()
                        rows = error_records(ns, name, test, target, ref, free, pred,
                                  method=method, Ns=Ns, eta=eta, tuned=eta == selected, fixed_eta4=eta == 4.)
                        pd.DataFrame(rows).to_csv(path, index=False)
                        del pred, plan
                        release()
                    output[method].extend(rows)
                    if Ns in (128, 512) and eta == selected:
                        timing_path = root / "chunks" / f"{tag}_timing.json"
                        if timing_path.exists():
                            measured = json.loads(timing_path.read_text(encoding="utf-8"))
                        else:
                            cold = cold_repeats(directory, dict(method="M", domain=name, Ns=Ns, eta=eta))
                            plan = mfs_plan(ns, domain, Ns, eta)
                            measured = dict(method=method, domain=name, Ns=Ns, eta=eta,
                                A_s=np.median([c["offline_s"] for c in cold]),
                                persistent_mib=cold[0]["persistent_mib"],
                                **timing(directory, tag, lambda: mfs_predict(plan, test, name, method == "MI"), 1000))
                            write_json(timing_path, measured)
                            del plan
                            release()
                        timing_rows.append(measured)
            print(f"[A1] {name}, Ns={Ns}: all eta and 1000-source tests complete", flush=True)
        # The archived errors remain the primary L rows; new evaluations also audit reconstruction.
        for q0, K0 in PAIRS[name]:
            audit_path = root / "chunks" / f"A1_LGNN_{name}_q{q0}_K{K0}_reconstruction.csv"
            if not audit_path.exists():
                model0 = load_model(directory, name, q0, K0)
                predicted0 = lgnn_points(ns, model0, target, test).numpy()
                audit0 = error_records(ns, name, test, target, ref, free, predicted0,
                                       method="LGNN", q=q0, K=K0)
                pd.DataFrame(audit0).to_csv(audit_path, index=False)
                del model0, predicted0
                release()
        q, K = PAIRS[name][-1]
        tag = f"A1_LGNN_{name}_q{q}_K{K}"
        time_path = root / "chunks" / f"{tag}_timing.json"
        if not time_path.exists():
            model = load_model(directory, name, q, K)
            oracle = ns["npack"](model.green_eval(target, test[0]))
            prediction = lgnn_points(ns, model, target, test)
            gap = float(np.max(np.abs(prediction[0].numpy() - oracle)))
            if gap > 2e-8:
                raise AssertionError(f"LGNN vectorized evaluation mismatch {gap}")
            measured = dict(method="LGNN", domain=name, q=q, K=K, oracle_gap=gap,
                            **timing(directory, tag, lambda: lgnn_points(ns, model, target, test), 1000))
            cold = cold_repeats(directory, dict(method="LGNN", domain=name, q=q, K=K, M=64))
            # Point inference does not use a convolution plan. The separately
            # recorded fit phase is its model offline cost.
            measured["A_fit_s"] = float(np.median([c["fit_s"] for c in cold]))
            measured["persistent_mib"] = (model.alpha.numel()*8 + target.nbytes) / 2**20
            audit = error_records(ns, name, test, target, ref, free, prediction.numpy(), method="LGNN", q=q, K=K)
            pd.DataFrame(audit).to_csv(root / "chunks" / f"{tag}_reconstruction.csv", index=False)
            old = pd.read_csv(Path(config(directory)["cp1"]) / "wp1_pointload.csv")
            old = old[(old.domain == name) & (old.q == q) & (old.K == K)].sort_values("source_index")
            measured["cp1_max_error_metric_gap"] = float(np.max(np.abs(old.err_corrector.to_numpy() - pd.DataFrame(audit).err_corrector.to_numpy())))
            write_json(time_path, measured)
            del model, prediction
            release()
        timing_rows.append(json.loads(time_path.read_text(encoding="utf-8")))
    frames = []
    for method, rows in output.items():
        frames.append(save_table(directory, f"wp1b_pointload_{method}.csv", rows))
        save_table(directory, f"tuning_{method}.csv", [r for r in tuning if r["method"] == method])
    old = pd.read_csv(Path(config(directory)["cp1"]) / "wp1_pointload.csv")
    old["method"] = "LGNN"
    audits = pd.concat([pd.read_csv(path) for path in root.glob("chunks/A1_LGNN_*_reconstruction.csv")], ignore_index=True)
    old = old.merge(audits[["domain", "q", "K", "source_index", "err_abs"]],
                    on=["domain", "q", "K", "source_index"], how="left", validate="one_to_one")
    for name in PAIRS:
        indices = old.domain == name
        old.loc[indices, "nearest_edge_box"] = nearest_box_edge(ns["DOMAINS"][name], old.loc[indices, ["xi_x", "xi_y"]].to_numpy())
    # Relative metrics stay from CP1; only the missing absolute errors are added
    # from the explicitly marked coefficient reconstruction above.
    frames.append(old)
    combined = pd.concat(frames, ignore_index=True)
    old.to_csv(root / "wp1b_pointload_L.csv", index=False)
    rows = summarize_bands(combined, ["method", "domain", "q", "K", "Ns", "eta", "nearest_edge_box"],
                           ["err_masked", "err_corrector", "err_abs"])
    save_table(directory, "wp1b_bands.csv", rows)
    save_table(directory, "wp1b_M_conditioning.csv", conditioning)
    return save_table(directory, "wp1b_timings.csv", timing_rows)


def run_a3(directory):
    ns = load_scope(directory)
    domain = ns["DOMAINS"]["circle"]
    old = pd.read_csv(Path(config(directory)["cp1"]) / "wp2.csv")
    eligible = old[(old.domain == "circle") & old.method.isin(("B1", "B1 FFT+MFS"))
                   & (old.M == 128) & (old.N_s == 128)]
    if "eta_locked_on_tune" in eligible:
        etas = eligible.eta_locked_on_tune.dropna().unique()
    else:
        selected = eligible.headline_eligible.astype(str).str.lower().eq("true")
        etas = eligible.loc[selected, "eta"].unique()
    if len(etas) != 1:
        raise RuntimeError("Cannot identify the CP1 locked circle eta for A3")
    eta = float(etas[0])
    write_json(Path(directory) / "A3_boundary_lift_locked_config.json",
               dict(domain="circle", Ns=128, M=128, eta=eta, origin="CP1 wp2.csv eta_locked_on_tune",
                    input_sha256=digest(Path(config(directory)["cp1"]) / "wp2.csv")))
    factor = ns["g47_mfs_factor"](domain, 128, eta)
    target, mask = point_grid(ns, domain)
    def g(points):
        x, y = points[:, 0], points[:, 1]
        return x*x - y*y + .3*x*y + 5
    device = ns["DEVICE"]
    boundary_values = torch.as_tensor(g(factor["boundary"]), device=device)
    coefficients = factor["P"] @ boundary_values
    t = torch.as_tensor(target, device=device)
    z = torch.as_tensor(factor["exterior"], device=device)
    lift = (phi(t, z) @ coefficients[:-1] + coefficients[-1]).cpu().numpy()
    exact_lift = g(target)
    Ew = np.linalg.norm(lift - exact_lift) / np.linalg.norm(exact_lift)
    fields = distributed_fields(directory, ns, "circle", 128)
    source = torch.as_tensor(fields["f"], dtype=torch.float64)
    exact_v = np.asarray(fields["u"])[:, mask]
    rows = []
    for q in (4, 16):
        model = load_model(directory, "circle", q, 3)
        plan = ns["build_merged_image_fft_plan"](model, domain, 128, dtype=torch.float64,
                  device=device, self_scheme="square")
        v = ns["apply_merged_image_fft_batch"](model, domain, source, plan).cpu().numpy()[:, mask]
        total = v + lift
        exact = exact_v + exact_lift
        for i in range(50):
            rows.append(dict(domain="circle", q=q, K=3, M=128, query=i,
                method="LGNN_zero_boundary_plus_MFS_lift", Ns=128, eta=eta,
                E=np.linalg.norm(total[i] - exact[i]) / np.linalg.norm(exact[i]),
                E_v=np.linalg.norm(v[i] - exact_v[i]) / np.linalg.norm(exact_v[i]), E_w=Ew))
        del plan, model
        release()
    # The failed historical representation is explicitly retained, not superseded by lifting.
    historical = pd.read_csv(Path(config(directory)["cp1"]) / "wp1_dirichlet.csv")
    historical.to_csv(Path(directory) / "wp1_dirichlet_CP1_unchanged.csv", index=False)
    return save_table(directory, "wp1b_dirichlet.csv", rows)


@torch.inference_mode()
def lgnn_paired(ns, model, targets, sources):
    # These are structural diagnostics, not a timed solver. Use the exact CP1
    # one-receiver path so roundoff changes cannot masquerade as reciprocity loss.
    return np.array([float(model.green_eval(np.asarray(x)[None], xi).item())
                     for x, xi in zip(targets, sources)], dtype=np.float64)


def corrector_scale(directory, ns, name, sources, label):
    reference, free = reference_fields(directory, ns, name, sources, label)
    scale = np.max(np.abs(reference - free), axis=1)
    if np.any(scale == 0):
        raise FloatingPointError("Undefined zero corrector scale")
    return scale


def run_a4(directory):
    ns = load_scope(directory)
    root = Path(directory)
    cp1 = Path(config(directory)["cp1"])
    reciprocity_rows, jump_rows = [], []
    for name, pairs in PAIRS.items():
        domain = ns["DOMAINS"][name]
        for q, K in pairs:
            tag = f"A4_{name}_q{q}_K{K}"
            model = load_model(directory, name, q, K)
            saved = np.load(cp1 / f"wp1_pairs_{name}_q{q}.npz")
            x, xi = saved["x"], saved["xi"]
            forward = lgnn_paired(ns, model, x, xi)
            backward = lgnn_paired(ns, model, xi, x)
            scale = corrector_scale(directory, ns, name, xi, f"pairs_q{q}_2000")
            raw = pd.DataFrame(dict(x=x[:, 0], y=x[:, 1], xi_x=xi[:, 0], xi_y=xi[:, 1],
                forward=forward, backward=backward, absolute=np.abs(forward-backward),
                original_relative=np.abs(forward-backward) / np.maximum(np.abs(forward), 1e-14),
                corrector_relative=np.abs(forward-backward) / scale,
                distance_to_boundary=np.minimum(ns["g47_boundary_distance"](domain, x), ns["g47_boundary_distance"](domain, xi))))
            raw["domain"], raw["q"], raw["K"] = name, q, K
            raw.to_csv(root / "chunks" / f"{tag}_reciprocity_raw.csv", index=False)
            reciprocity_rows.extend(summarize_bands(raw, ["domain", "q", "K"],
                                     ["absolute", "original_relative", "corrector_relative"]))
            if q > 1:
                saved = np.load(cp1 / f"wp1_faces_{name}_q{q}.npz")
                faces, receivers = saved["faces"], saved["receivers"]
                eps = float(saved["epsilon"])
                source = faces[:, :2]
                left = lgnn_points(ns, model, receivers, source - eps * faces[:, 2:]).numpy()
                right = lgnn_points(ns, model, receivers, source + eps * faces[:, 2:]).numpy()
                scales = corrector_scale(directory, ns, name, source, f"faces_q{q}_200")
                keep = np.linalg.norm(receivers[None] - source[:, None], axis=2) > 11.72
                absolute = np.abs(right-left)
                ds = ns["g47_boundary_distance"](domain, source)
                dr = ns["g47_boundary_distance"](domain, receivers)
                np.savez_compressed(root / "chunks" / f"{tag}_jump_values.npz",
                    left=left, right=right, mask=keep, sources=source, receivers=receivers,
                    corrector_scale=scales, epsilon=eps)
                raw = pd.DataFrame(dict(absolute=absolute[keep],
                    original_relative=(absolute / np.maximum(np.abs(left), 1e-14))[keep],
                    corrector_relative=(absolute / scales[:, None])[keep],
                    source_distance=np.broadcast_to(ds[:, None], keep.shape)[keep],
                    receiver_distance=np.broadcast_to(dr[None], keep.shape)[keep]))
                raw["domain"], raw["q"], raw["K"] = name, q, K
                for axis in ("source", "receiver"):
                    band = summarize_bands(raw, ["domain", "q", "K"],
                            ["absolute", "original_relative", "corrector_relative"], distance=f"{axis}_distance")
                    jump_rows.extend([dict(**row, stratification=axis) for row in band])
            del model
            release()
            print(f"[A4] {name}, q={q}: saved-coordinate diagnostics complete", flush=True)
    save_table(directory, "wp1b_reciprocity_bands.csv", reciprocity_rows)
    return save_table(directory, "wp1b_jump_bands.csv", jump_rows)


def fp32_namespace(ns, directory):
    bundle = ns["g47_bundle"]()
    official = {"__name__": "cp2_official_fp32"}
    exec(compile(bundle["official"], "cp2_official_fp32", "exec", dont_inherit=True), official)
    namespace = dict(ns)
    namespace.update(OfficialGeoFNO2d=official["FNO2d"], OfficialGeoIPHI=official["IPHI"],
                     geofno_count_params=official["count_params"])
    tree = ast.parse(bundle["section45"])
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and "geofno" in n.name]
    # Precision sensitivity only: no reduced grid, altered architecture or TF32 shortcut.
    for node in nodes:
        for child in ast.walk(node):
            if isinstance(child, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == "allow_tf32" for t in child.targets):
                child.value = ast.Constant(False)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), "cp2_geofno_fp32", "exec", dont_inherit=True), namespace)
    namespace.update(GEOFNO_NUMPY_DTYPE=np.float32, GEOFNO_EPOCHS=500,
        GEOFNO_ENABLE_CHECKPOINT=False, GEOFNO_RESUME_CHECKPOINT=False,
        GEOFNO_CHECKPOINT_DIR=Path(directory) / "new_geofno_fp32",
        GEOFNO_EARLY_STOP_TARGET=9.5e-3, GEOFNO_EARLY_STOP_MIN_EPOCHS=50,
        GEOFNO_EARLY_STOP_PATIENCE_CHECKS=12, GEOFNO_FULL_VALIDATION_SAMPLES=200)
    return namespace


def run_a5(directory):
    ns = load_scope(directory)
    root = Path(directory)
    cp1 = Path(config(directory)["cp1"])
    rows = []
    # CP1 excluded its training labels from .pt artifacts. Recreate the identical
    # seeded FD solves, save them, and verify normalization against the CP1 record.
    for name in ("circle", "square", "triangle"):
        path = root / "chunks" / f"A5_{name}.json"
        if path.exists():
            rows.append(json.loads(path.read_text(encoding="utf-8")))
            continue
        domain = ns["DOMAINS"][name]
        for suffix in ("", "_tune"):
            origin = cp1 / f"loads_{name}{suffix}.json"
            if origin.exists():
                (root / origin.name).write_bytes(origin.read_bytes())
        label_path = root / "references" / f"geofno_FD_labels_{name}.pt"
        old = torch.load(cp1 / f"geofno_{name}_early_stop_M64_cold0.pt", map_location="cpu", weights_only=False)
        if label_path.exists():
            data64 = torch.load(label_path, map_location="cpu", weights_only=False)
        else:
            ns64 = ns["g47_geofno_namespace"]("early_stop")
            data64 = ns["g47_geofno_fd_dataset"](domain, 64, ns64)
            for key in ("f_mean", "f_std", "u_mean", "u_std"):
                if not np.isclose(data64[key], old["dataset"][key], rtol=2e-10, atol=1e-12):
                    raise AssertionError(f"Reconstructed FD labels changed CP1 {name} {key}")
            torch.save(data64, label_path)
        data = {k: v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v
                for k, v in data64.items() if not k.startswith("_coords_device")}
        namespace = fp32_namespace(ns, directory)
        torch.set_default_dtype(torch.float32)
        try:
            entry = namespace["train_official_geofno"](data, seed=20260924)
            entry["_g47_namespace"] = namespace
            source = data["f_test"]
            reference = data64["u_test"].double().numpy()
            def apply():
                return ns["g47_geofno_apply"](entry, data, source).cpu()
            pred = apply().double().numpy()
            errors32 = np.linalg.norm(pred-reference, axis=1) / np.linalg.norm(reference, axis=1)
            measured = timing(directory, f"A5_{name}_fp32", apply, 50)
            state_model = {k: v.detach().cpu() for k, v in entry["model"].state_dict().items()}
            state_iphi = {k: v.detach().cpu() for k, v in entry["iphi"].state_dict().items()}
            torch.save(dict(model=state_model, iphi=state_iphi), root / "models" / f"geofno_{name}_fp32.pt")
            entry["history"].to_csv(root / f"wp1b_geofno_{name}_fp32_history.csv", index=False)
            torch.set_default_dtype(torch.float64)
            namespace64 = ns["g47_geofno_namespace"]("early_stop")
            for key in list(namespace64):
                if key.startswith("_GEOFNO_") and isinstance(namespace64[key], dict):
                    namespace64[key] = {}
            model64 = namespace64["OfficialGeoFNO2d"](ns["GEOFNO_MODES"], ns["GEOFNO_MODES"], ns["GEOFNO_WIDTH"],
                       in_channels=3, out_channels=1, s1=64, s2=64).to(ns["DEVICE"]).double().eval()
            iphi64 = namespace64["OfficialGeoIPHI"](width=ns["GEOFNO_WIDTH"]).to(ns["DEVICE"]).double().eval()
            model64.load_state_dict(state_model)
            iphi64.load_state_dict(state_iphi)
            # Official IPHI stores these as plain attributes, not state buffers.
            # Cast the trained model's constants, rather than regenerating them.
            for key in ("center", "B"):
                setattr(iphi64, key, getattr(entry["iphi"], key).to(dtype=torch.float64))
            entry64 = dict(model=model64, iphi=iphi64, _g47_namespace=namespace64,
                           micro_batch_size=entry["micro_batch_size"])
            p64 = ns["g47_geofno_apply"](entry64, data64, data64["f_test"]).cpu().numpy()
            errors64 = np.linalg.norm(p64-reference, axis=1) / np.linalg.norm(reference, axis=1)
            row = dict(domain=name, M=64, train_samples=1000, validation_samples=200,
                 training_repeats=1, training_time_s=entry["optimization_time_s"],
                 data_generation_s=data64["generation_time_s"], epochs=entry["epochs_completed"],
                 micro_batch=entry["micro_batch_size"], stop_reason=entry["early_stop_reason"],
                 E_fp32_mean=errors32.mean(), E_fp32_max=errors32.max(),
                 E_cast_fp64_mean=errors64.mean(), E_cast_fp64_max=errors64.max(),
                 tf32=False, labels="seeded CP1 FD reconstruction, normalization audited", **measured)
            np.savez(root / "chunks" / f"A5_{name}_errors.npz", fp32=errors32, cast_fp64=errors64)
            write_json(path, row)
            rows.append(row)
        finally:
            torch.set_default_dtype(torch.float64)
        del entry, entry64, namespace, namespace64, model64, iphi64, data, data64, old
        release()
    return save_table(directory, "wp1b_geofno_fp32.csv", rows)


def audit_a5_cast(directory):
    """Retest saved fp32 weights in fp64; do not retrain or change training costs."""
    ns = load_scope(directory)
    root = Path(directory)
    audit_directory = root / "implementation_audit" / "A5_before_explicit_constant_cast"
    audit_directory.mkdir(parents=True, exist_ok=True)
    for name in PAIRS:
        path = root / "chunks" / f"A5_{name}.json"
        if not path.exists():
            raise RuntimeError(f"Complete A5 {name} before auditing its precision cast")
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("cast_protocol") == "weights_and_plain_IPHI_constants_cast_without_retraining" and row.get("inference_protocol") == "CP1_matched_subbatch":
            continue
        for source in (path, root / "chunks" / f"A5_{name}_errors.npz"):
            destination = audit_directory / source.name
            if not destination.exists():
                destination.write_bytes(source.read_bytes())
        data = torch.load(root / "references" / f"geofno_FD_labels_{name}.pt", map_location="cpu", weights_only=False)
        state = torch.load(root / "models" / f"geofno_{name}_fp32.pt", map_location="cpu", weights_only=False)
        fp32_dtypes = sorted({str(v.dtype) for network in state.values() for v in network.values()})
        if any(v.is_floating_point() and v.dtype != torch.float32 or
               v.is_complex() and v.dtype != torch.complex64
               for network in state.values() for v in network.values()):
            raise AssertionError(f"The saved fp32 model contains other floating-point precisions: {fp32_dtypes}")
        torch.set_default_dtype(torch.float32)
        fp32 = fp32_namespace(ns, directory)
        model32 = fp32["OfficialGeoFNO2d"](ns["GEOFNO_MODES"], ns["GEOFNO_MODES"], ns["GEOFNO_WIDTH"],
                  in_channels=3, out_channels=1, s1=64, s2=64).to(ns["DEVICE"]).float().eval()
        iphi32 = fp32["OfficialGeoIPHI"](width=ns["GEOFNO_WIDTH"]).to(ns["DEVICE"]).float().eval()
        model32.load_state_dict(state["model"])
        iphi32.load_state_dict(state["iphi"])
        constants = {key: getattr(iphi32, key).double() for key in ("center", "B")}
        old_geo = pd.read_csv(Path(config(root)["cp1"]) / "wp1_geofno.csv")
        previous_geo = old_geo[(old_geo.domain == name) & (old_geo["mode"] == "early_stop") & (old_geo.M == 64)]
        if len(previous_geo) != 1:
            raise RuntimeError(f"Cannot match the original inference subbatch for {name}")
        inference_subbatch = int(previous_geo.iloc[0].subbatch_size)
        data32 = {k: v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v
                  for k, v in data.items() if not k.startswith("_coords_device")}
        entry32 = dict(model=model32, iphi=iphi32, _g47_namespace=fp32,
                       micro_batch_size=row["micro_batch"], inference_micro_batch_size=inference_subbatch)
        def apply32():
            return ns["g47_geofno_apply"](entry32, data32, data32["f_test"]).cpu()
        reference = data["u_test"].double().numpy()
        pred32 = apply32().double().numpy()
        errors32 = np.linalg.norm(pred32-reference, axis=1) / np.linalg.norm(reference, axis=1)
        measured32 = timing(root, f"A5_{name}_fp32_CP1_subbatch", apply32, 50)
        storage32 = ns["g47_geofno_storage"](entry32, data32)
        for key, value in fp32.items():
            if key.startswith("_GEOFNO_") and isinstance(value, dict):
                value.clear()
        del entry32, model32, iphi32, data32, fp32
        release()
        torch.set_default_dtype(torch.float64)
        namespace = ns["g47_geofno_namespace"]("early_stop")
        for key, value in list(namespace.items()):
            if key.startswith("_GEOFNO_") and isinstance(value, dict):
                namespace[key] = {}
        model = namespace["OfficialGeoFNO2d"](ns["GEOFNO_MODES"], ns["GEOFNO_MODES"], ns["GEOFNO_WIDTH"],
                   in_channels=3, out_channels=1, s1=64, s2=64).to(ns["DEVICE"]).double().eval()
        iphi = namespace["OfficialGeoIPHI"](width=ns["GEOFNO_WIDTH"]).to(ns["DEVICE"]).double().eval()
        model.load_state_dict(state["model"])
        iphi.load_state_dict(state["iphi"])
        for key, value in constants.items():
            setattr(iphi, key, value)
        actual_dtypes = sorted({str(p.dtype) for p in model.parameters()} | {str(p.dtype) for p in iphi.parameters()})
        if any(p.dtype != (torch.complex128 if p.is_complex() else torch.float64)
               for network in (model, iphi) for p in network.parameters()):
            raise AssertionError(f"The cast model is not entirely fp64/complex128: {actual_dtypes}")
        entry = dict(model=model, iphi=iphi, _g47_namespace=namespace, micro_batch_size=row["micro_batch"],
                     inference_micro_batch_size=inference_subbatch)
        with torch.inference_mode():
            pred = ns["g47_geofno_apply"](entry, data, data["f_test"]).cpu().numpy()
        errors = np.linalg.norm(pred-reference, axis=1) / np.linalg.norm(reference, axis=1)
        def apply64():
            return ns["g47_geofno_apply"](entry, data, data["f_test"]).cpu()
        measured64 = timing(root, f"A5_{name}_cast_fp64_CP1_subbatch", apply64, 50)
        storage64 = ns["g47_geofno_storage"](entry, data)
        np.savez(root / "chunks" / f"A5_{name}_errors.npz", fp32=errors32, cast_fp64=errors)
        row.update(E_fp32_mean=float(errors32.mean()), E_fp32_max=float(errors32.max()),
                   E_cast_fp64_mean=float(errors.mean()), E_cast_fp64_max=float(errors.max()),
                   cast_protocol="weights_and_plain_IPHI_constants_cast_without_retraining",
                   cast_parameter_dtypes=";".join(actual_dtypes),
                   fp32_parameter_dtypes=";".join(fp32_dtypes),
                   inference_subbatch=inference_subbatch, inference_protocol="CP1_matched_subbatch",
                   persistent_mib=sum(storage32.values()) / 2**20,
                   persistent_cast_fp64_mib=sum(storage64.values()) / 2**20,
                   peak_cast_fp64_gib=measured64["peak_gib"],
                   b_cast_fp64_s=measured64["b_s"], b_cast_fp64_q1_s=measured64["b_q1_s"],
                   b_cast_fp64_q3_s=measured64["b_q3_s"], **measured32)
        write_json(path, row)
        print(f"[A5 cast audit] {name}: fp32={row['E_fp32_mean']:.6e}; cast={errors.mean():.6e}", flush=True)
        del entry, model, iphi, data, state, namespace, constants
        release()
    rows = [json.loads((root / "chunks" / f"A5_{name}.json").read_text(encoding="utf-8")) for name in PAIRS]
    return save_table(root, "wp1b_geofno_fp32.csv", rows)


def preflight(directory):
    ns = load_scope(directory)
    cfg = config(directory)
    files = [Path(cfg["cp1"]) / f"loads_{d}.json" for d in PAIRS]
    files.append(Path(cfg["cp1"]) / "wp1_pointload.csv")
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    metadata = dict(torch=torch.__version__, numpy=np.__version__,
                    gpu=torch.cuda.get_device_name(), threads=torch.get_num_threads(),
                    total_gib=torch.cuda.get_device_properties(0).total_memory / 2**30,
                    python=sys.version, operating_system=platform.platform(),
                    cuda_runtime=torch.version.cuda,
                    inputs={str(p): digest(p) for p in files},
                    solver={k: v for k, v in ns.items() if k.startswith("BOX_MFS_") and isinstance(v, (int, float, str, bool))})
    if os.name == "nt":
        processor = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                   capture_output=True, text=True, encoding="utf-8", errors="replace")
        metadata["cpu_model"] = processor.stdout.strip()
    write_json(Path(directory) / "environment.json", metadata)
    print(json.dumps(metadata, indent=2), flush=True)
    return metadata


def run_task(directory, task, force=False):
    directory = Path(directory)
    path = directory / f"status_{task}.json"
    if path.exists() and not force:
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("status") == "complete" and old.get("measurement_version") == 2:
            print(f"[{task}] completed checkpoint reused: {directory}", flush=True)
            return old
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("status") == "failed":
            write_json(directory / "chunks" / f"{task}_failed_attempt_{datetime.now().strftime('%H%M%S')}.json", old)
    start = time.perf_counter()
    try:
        result = globals()["run_" + task.lower()](directory)
        record = dict(task=task, status="complete", wall_s=time.perf_counter()-start)
        if isinstance(result, pd.DataFrame):
            print(result.to_string(index=False, max_rows=20), flush=True)
    except Exception:
        record = dict(task=task, status="failed", wall_s=time.perf_counter()-start,
                      traceback=traceback.format_exc())
        print(record["traceback"], flush=True)
    record.update(measurement_version=2, source_sha256=digest(ROOT / "paper1_checkpoint2.py"))
    write_json(path, record)
    return record


def wide_bands(records):
    frame = pd.DataFrame(records)
    keys = [k for k in frame.columns if k not in ("metric", "median", "p95", "maximum")]
    result = []
    for group, data in frame.groupby(keys, dropna=False, observed=True):
        row = dict(zip(keys, group))
        for _, metric in data.iterrows():
            for statistic in ("median", "p95", "maximum"):
                row[f"{statistic}_{metric.metric}"] = metric[statistic]
        result.append(row)
    return pd.DataFrame(result)


def add_point_metadata(ns, frame):
    frame = frame.copy()
    for name, ids in frame.groupby("domain").groups.items():
        sources = frame.loc[ids, ["xi_x", "xi_y"]].to_numpy()
        frame.loc[ids, "edge_on_box_face"] = nearest_box_edge(ns["DOMAINS"][name], sources)
        if name == "circle":
            labels = np.full(len(sources), "circle")
        elif name == "square":
            distances = np.column_stack((sources[:, 0], sources[:, 1], 500-sources[:, 0], 500-sources[:, 1]))
            labels = np.array(["left", "bottom", "right", "top"])[np.argmin(distances, axis=1)]
        else:
            distances = np.column_stack((sources[:, 0], sources[:, 1], (500-sources.sum(1))/math.sqrt(2)))
            labels = np.array(["leg_x", "leg_y", "hypotenuse"])[np.argmin(distances, axis=1)]
        frame.loc[ids, "nearest_edge"] = labels
    frame["band"] = pd.cut(frame.distance_to_boundary, [0, 2, 5, 15, 60, 250], include_lowest=True).astype(str)
    frame["mask_radius"] = 11.72
    frame["reference"] = frame.domain.map({"circle": "closed_disk", "square": "WP1_1024_separated_modes",
                                          "triangle": "WP1_1024_square_minus_hypotenuse_mirror"})
    if "Ns" in frame:
        frame["N_s"] = frame.Ns
    frame["method"] = frame.method.replace({"LGNN": "L", "MI": "M+I"})
    return frame


def finalize_protocol(directory):
    """Complete the requested table schemas and archive provenance, without changing data."""
    ns = load_scope(directory)
    root = Path(directory)
    cp1 = Path(config(directory)["cp1"])
    old = pd.read_csv(cp1 / "wp1_pointload.csv")
    old["method"] = "LGNN"
    audits = []
    for name, pairs in PAIRS.items():
        sources = test_sources(directory, name)
        target, _ = point_grid(ns, ns["DOMAINS"][name])
        reference, free = reference_fields(directory, ns, name, sources, "test1000")
        for q, K in pairs:
            path = root / "chunks" / f"A1_LGNN_{name}_q{q}_K{K}_reconstruction.csv"
            if not path.exists():
                model = load_model(directory, name, q, K)
                out = lgnn_points(ns, model, target, sources).numpy()
                rows = error_records(ns, name, sources, target, reference, free, out,
                                     method="LGNN", q=q, K=K)
                pd.DataFrame(rows).to_csv(path, index=False)
                del model, out
                release()
            audit = pd.read_csv(path)
            cp1_rows = old[(old.domain == name) & (old.q == q) & (old.K == K)].sort_values("source_index")
            audit["cp1_err_corrector"] = cp1_rows.err_corrector.to_numpy()
            audit["cp1_err_masked"] = cp1_rows.err_masked.to_numpy()
            audits.append(audit)
    audit = pd.concat(audits, ignore_index=True)
    audit.to_csv(root / "wp1b_LGNN_reconstruction_audit.csv", index=False)
    original = old.merge(audit[["domain", "q", "K", "source_index", "err_abs"]],
                         on=["domain", "q", "K", "source_index"], validate="one_to_one")
    original = add_point_metadata(ns, original)
    original.to_csv(root / "wp1b_pointload_L.csv", index=False)
    frames = [original]
    for method in ("M", "MI"):
        path = root / f"wp1b_pointload_{method}.csv"
        frame = add_point_metadata(ns, pd.read_csv(path))
        frame.to_csv(path, index=False)
        frames.append(frame)
        tune = pd.read_csv(root / f"tuning_{method}.csv")
        tune["N_s"] = tune.Ns
        tune["selected"] = False
        for _, rows in tune.groupby(["domain", "Ns"]):
            tune.loc[rows.median_err_corrector.idxmin(), "selected"] = True
        tune.to_csv(root / f"tuning_{method}.csv", index=False)
    combined = pd.concat(frames, ignore_index=True)
    for field in ("q", "K", "N_s", "eta"):
        if field not in combined:
            combined[field] = np.nan
    records = summarize_bands(combined, ["domain", "method", "q", "K", "N_s", "eta", "edge_on_box_face"],
                               ["err_corrector", "err_masked", "err_abs"])
    save_table(root, "wp1b_bands_long.csv", records)
    bands = wide_bands(records).rename(columns={"distance_band": "band"})
    bands.to_csv(root / "wp1b_bands.csv", index=False)
    # Offline A for M is the B1 cost requested in the brief, including its
    # reusable grid objects. Point-only factor/basis costs stay separately visible.
    b1 = pd.read_csv(cp1 / "wp2.csv")
    offline = []
    configs = combined[combined.method != "L"][["domain", "N_s", "eta"]].drop_duplicates()
    for _, row in configs.iterrows():
        name, Ns, eta = row.domain, int(row.N_s), float(row.eta)
        existing = b1[(b1.domain == name) & b1.method.isin(("B1", "B1 FFT+MFS")) & (b1.M == 128)
                       & (b1.N_s == Ns) & (b1.eta == eta)]
        if len(existing) == 1:
            A, origin = float(existing.iloc[0].A_s), "CP1_B1_M128_cold_median"
        else:
            cold = cold_repeats(root, dict(method="B1", domain=name, M=128, Ns=Ns, eta=eta))
            A = float(np.median([c["offline_s"] for c in cold]))
            origin = "CP2_B1_M128_three_cold_processes"
        offline.append(dict(domain=name, N_s=Ns, eta=eta, A_s=A, offline_origin=origin))
    save_table(root, "wp1b_M_offline.csv", offline)
    timings = pd.read_csv(root / "wp1b_timings.csv")
    timings["N_s"] = timings.Ns if "Ns" in timings else np.nan
    if "A_point_factor_basis_s" not in timings:
        timings["A_point_factor_basis_s"] = timings.get("A_s", np.nan)
    timings = timings.drop(columns=["A_s", "offline_origin"], errors="ignore").merge(pd.DataFrame(offline),
                       on=["domain", "N_s", "eta"], how="left", validate="many_to_one")
    timings["method"] = timings.method.replace({"LGNN": "L", "MI": "M+I"})
    for index, row in timings[timings.method == "L"].iterrows():
        name, q, K = row.domain, int(row.q), int(row.K)
        cold = cold_repeats(root, dict(method="LGNN", domain=name, q=q, K=K, M=64))
        timings.loc[index, "A_s"] = float(np.median([c["fit_s"] for c in cold]))
        timings.loc[index, "offline_origin"] = "CP2_three_cold_fit_phases; point evaluation uses no FFT"
        model = load_model(root, name, q, K)
        target, _ = point_grid(ns, ns["DOMAINS"][name])
        timings.loc[index, "persistent_mib"] = (model.alpha.numel()*8 + target.nbytes) / 2**20
        del model
        release()
    timings.to_csv(root / "wp1b_timings.csv", index=False)
    # Structural values were not in CP1; retain the reused coordinates and new values.
    reciprocal, jumps = [], []
    for path in root.glob("chunks/A4_*_reciprocity_raw.csv"):
        frame = pd.read_csv(path)
        name = frame.domain.iloc[0]
        domain = ns["DOMAINS"][name]
        x = frame[["x", "y"]].to_numpy()
        xi = frame[["xi_x", "xi_y"]].to_numpy()
        use_x = ns["g47_boundary_distance"](domain, x) <= ns["g47_boundary_distance"](domain, xi)
        frame["edge_on_box_face"] = nearest_box_edge(domain, np.where(use_x[:, None], x, xi))
        reciprocal.extend(summarize_bands(frame, ["domain", "q", "K", "edge_on_box_face"],
                                         ["absolute", "original_relative", "corrector_relative"]))
    for path in root.glob("chunks/A4_*_jump_values.npz"):
        saved = np.load(path)
        parts = path.stem.split("_")
        name, q, K = parts[1], int(parts[2][1:]), int(parts[3][1:])
        domain = ns["DOMAINS"][name]
        left, right, keep = saved["left"], saved["right"], saved["mask"]
        absolute = np.abs(right-left)
        frame = pd.DataFrame(dict(absolute=absolute[keep],
            original_relative=(absolute / np.maximum(np.abs(left), 1e-14))[keep],
            corrector_relative=(absolute / saved["corrector_scale"][:, None])[keep]))
        frame["domain"], frame["q"], frame["K"] = name, q, K
        for axis, points, reshape in (("source", saved["sources"], (-1, 1)),
                                      ("receiver", saved["receivers"], (1, -1))):
            distances = ns["g47_boundary_distance"](domain, points).reshape(reshape)
            edges = nearest_box_edge(domain, points).reshape(reshape)
            frame["distance_to_boundary"] = np.broadcast_to(distances, keep.shape)[keep]
            frame["edge_on_box_face"] = np.broadcast_to(edges, keep.shape)[keep]
            rows = summarize_bands(frame, ["domain", "q", "K", "edge_on_box_face"],
                                   ["absolute", "original_relative", "corrector_relative"])
            jumps.extend([dict(**r, stratification=axis) for r in rows])
    if reciprocal:
        wide_bands(reciprocal).rename(columns={"distance_band": "band"}).to_csv(root / "wp1b_reciprocity_bands.csv", index=False)
    if jumps:
        wide_bands(jumps).rename(columns={"distance_band": "band"}).to_csv(root / "wp1b_jump_bands.csv", index=False)
    (root / "wp1b_structural_note.md").write_text(
        "CP1 pairs/faces arrays supplied positions, not Green values. Their physical positions, "
        "epsilon=1e-6 and exclusion radius 11.72 were reused exactly. Values were re-evaluated "
        "using explicitly reconstructed seeded LGNN coefficients. Corrector scale is max over "
        "the in-domain M=128 receivers of |G-Phi|. Reciprocity bins use the nearer point's edge; "
        "jump bins separately use the source and receiver edges. Raw values are retained in chunks/.\n", encoding="utf-8")
    dpath = root / "wp1b_dirichlet.csv"
    direct = pd.read_csv(dpath)
    if "query" in direct:
        direct.to_csv(root / "wp1b_dirichlet_per_query.csv", index=False)
        rows = []
        for (q, K), data in direct.groupby(["q", "K"]):
            rows.append(dict(domain="circle", M=128, q=q, K=K, n_loads=50, route="mfs_lift",
                error_mean=data.E.mean(), error_median=data.E.median(), error_max=data.E.max(),
                E_v=data.E_v.mean(), E_w=data.E_w.mean(), N_s=128, eta=data.eta.iloc[0]))
        historical = pd.read_csv(cp1 / "wp1_dirichlet.csv")
        historical["route"] = "green_representation"
        pd.concat([historical, pd.DataFrame(rows)], ignore_index=True).to_csv(dpath, index=False)
    wp2 = pd.read_csv(root / "wp2b.csv")
    wp2["device"], wp2["precision"], wp2["timed_loads"] = "GPU", "float64", 50
    wp2["b_median_s"], wp2["storage_MiB"] = wp2.b_s, wp2.persistent_mib
    wp2["gpu_peak_allocated_MiB"] = wp2.peak_gib * 1024
    wp2["A_repeats"] = 3
    defaults = inspect.signature(ns["build_merged_image_fft_plan"]).parameters
    cache_limit = int(defaults["mapping_cache_bytes"].default)
    image_chunk = int(defaults["image_chunk"].default)
    wp2["mapping_cache_limit_MiB"] = cache_limit / 2**20
    wp2["mapping_cached"] = False
    wp2["image_count"], wp2["image_chunk"] = 0, 0
    for index, row in wp2.iterrows():
        image_count = len(ns["exterior_m_list"](int(row.q), int(row.K), domain=ns["DOMAINS"][row.domain]))
        wp2.loc[index, "image_count"] = image_count
        wp2.loc[index, "mapping_cached"] = image_count * int(row.M)**2 * 16 <= cache_limit
        wp2.loc[index, "image_chunk"] = min(image_chunk, image_count)
    wp2["status"] = np.where(wp2.memory_status == "within_7GiB", "ok", "memory-paged")
    wp2.to_csv(root / "wp2b.csv", index=False)
    previous = pd.read_csv(cp1 / "wp1_timings.csv")
    previous = previous[(previous.method == "LGNN") & (previous.device == "GPU")]
    comparison = wp2.merge(previous[["domain", "q", "K", "M", "b_median_s", "A_s", "storage_MiB"]],
                            on=["domain", "q", "K", "M"], suffixes=("_merged", "_CP1"))
    comparison["measured_online_speed_ratio"] = comparison.b_median_s_CP1 / comparison.b_median_s_merged
    comparison["comparison_scope"] = "same hardware/protocol, different dates; CP1 retained; not simultaneous head-to-head"
    comparison.to_csv(root / "fft_backend_comparison.csv", index=False)
    gpath = root / "wp1b_geofno_fp32.csv"
    if gpath.exists():
        geo = pd.read_csv(gpath)
        geo["precision"], geo["mode"], geo["fresh_start_epoch"] = "float32", "early_stop", 1
        geo["latent_grid_M"], geo["physical_training_grid_M"] = geo.M, geo.M
        geo["error_mean"], geo["error_max"] = geo.E_fp32_mean, geo.E_fp32_max
        geo["b_median_s"] = geo.b_s
        geo.to_csv(gpath, index=False)
        old_geo = pd.read_csv(cp1 / "wp1_geofno.csv")
        old_geo = old_geo[(old_geo["mode"] == "early_stop") & (old_geo.M == 64)]
        comparison = geo.merge(old_geo[["domain", "M", "epochs", "training_time_s", "error_mean", "b_median_s"]],
                               on=["domain", "M"], suffixes=("_fp32", "_CP1_fp64"), validate="one_to_one")
        comparison["mean_epoch_time_fp32_s"] = comparison.training_time_s_fp32 / comparison.epochs_fp32
        comparison["mean_epoch_time_CP1_fp64_s"] = comparison.training_time_s_CP1_fp64 / comparison.epochs_CP1_fp64
        comparison["comparison_scope"] = "different training trajectories; online subbatch matched; same-weights fp64 cast also measured"
        comparison.to_csv(root / "geofno_precision_comparison.csv", index=False)
    cfg = config(root)
    (root / "config.yaml").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    write_json(root / "protocol.json", dict(**cfg, timing="host-to-host; three warmups; twenty batch repeats; synchronized",
                 point_timing="1000 sources per batch; target grid M=128", cuda_context="post-import cold process",
                 fft_definition="one rfft2 plus one irfft2; all image strengths assembled first"))
    preflight(root)
    for command, destination in (([sys.executable, "-m", "pip", "freeze"], "pip_freeze.txt"),
                                  (["nvidia-smi"], "nvidia_smi.txt")):
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        (root / destination).write_text(result.stdout + result.stderr, encoding="utf-8")
    statuses = []
    failures = []
    for task in ("A1", "A2", "A3", "A4", "A5", "A6"):
        path = root / f"status_{task}.json"
        value = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"status": "not_run"}
        statuses.append(dict(item=task, status="delivered" if value["status"] == "complete" else value["status"],
                             wall_s=value.get("wall_s"), reason=value.get("traceback", "")))
        if value["status"] == "failed":
            failures.append(dict(item=task, reason=value["traceback"]))
    failure_paths = set(root.glob("chunks/*failure*.json")) | set(root.glob("chunks/*failed_attempt*.json"))
    for path in sorted(failure_paths):
        failures.append(dict(item=path.stem, reason=path.read_text(encoding="utf-8")))
    pd.DataFrame(statuses).to_csv(root / "delivery_status.csv", index=False)
    pd.DataFrame(failures, columns=["item", "reason"]).to_csv(root / "failures.csv", index=False)
    excluded = [dict(file=str(path.relative_to(root)), bytes=path.stat().st_size,
                     reason="Geo-FNO weights excluded from the public lightweight data deposit; kept in local master")
                for path in root.glob("models/geofno_*.pt")]
    pd.DataFrame(excluded, columns=["file", "bytes", "reason"]).to_csv(root / "excluded_checkpoints.csv", index=False)
    (root / "paper1_checkpoint2.py").write_bytes((ROOT / "paper1_checkpoint2.py").read_bytes())
    (root / "README.md").write_text(
        "# Paper 1 checkpoint-2 calculation package\n\n"
        "Run Paper1_Checkpoint2_20261002.ipynb from the workspace containing "
        "Section4_20260817.ipynb. config.json identifies the read-only CP1 input directory. "
        "runtime_cells.json freezes the original numerical definitions. Completed tasks resume "
        "from status_A*.json and per-case chunks; use a new output directory for new experiments.\n\n"
        "A1: wp1b_pointload_L/M/MI.csv, tuning_M/MI.csv, wp1b_bands.csv, "
        "wp1b_M_conditioning.csv, wp1b_timings.csv. F3_point_source_bands reads these CSVs.\n\n"
        "A2/A6: wp2b.csv and individual errors in chunks/. "
        "A2_A6_cost_error reads wp2b.csv. A3: wp1b_dirichlet.csv and per-query table. "
        "A4: reciprocity/jump band CSVs and raw values in chunks/. "
        "A5: wp1b_geofno_fp32.csv and histories/errors.\n\n"
        "timings/*.npy retain every synchronized host-to-host repeat; cold/*.json "
        "retain independent post-import worker costs and PIDs. Online batch throughput "
        "is not single-query latency. Local .pt artifacts must not all be included in "
        "a lightweight public deposit; see excluded_checkpoints.csv.\n\n"
        "This package supplies A1--A6 calculations, not a completed manuscript, public "
        "repository/DOI, author declarations or all six manuscript figures. The original "
        "CP1 B1 verification failures are not reclassified as successes.\n",
        encoding="utf-8")
    refresh_manifest(root)
    return pd.DataFrame(statuses)


def refresh_manifest(directory):
    root = Path(directory)
    manifest = [dict(file=str(p.relative_to(root)), bytes=p.stat().st_size, sha256=digest(p))
                for p in root.rglob("*") if p.is_file() and p.name != "file_manifest.csv"]
    pd.DataFrame(manifest).to_csv(root / "file_manifest.csv", index=False)
    return pd.DataFrame(manifest)


def write_report(directory):
    root = Path(directory)
    lines = ["# Paper 1 Checkpoint 2 计算结果", "", "协议：review-v4-paper1-20261002。", "",
             "全部分布源采用 CP1 保存的同一批 50 个载荷；点源采用原 1000 个物理位置。"
             "计时为 3 次预热、20 批端到端重复，在线数字是批均每例成本，不是单例请求延迟。"
             "离线成本取 3 次独立冷进程测量的中位数，包括首次 FFT 计划初始化。", "",
             "## 分布源", "",
             "|任务|域|q|K|M|平均误差|最大误差|在线 ms/例|离线 s|持久 MiB|查询峰值 GiB|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    if (root / "wp2b.csv").exists():
        for _, row in pd.read_csv(root / "wp2b.csv").iterrows():
            lines.append(f"|{row.task}|{row.domain}|{int(row.q)}|{int(row.K)}|{int(row.M)}|"
                         f"{row.E_mean:.3e}|{row.E_max:.3e}|{row.b_s*1000:.3f}|{row.A_s:.3f}|"
                         f"{row.persistent_mib:.2f}|{row.peak_gib:.3f}|")
    lines += ["", "## 新旧 FFT", "",
              "新版先把真实源及全部移动镜像的源强合并到扩展网格，再做一次正变换和一次逆变换。"
              "没有减少镜像点或修改已训练权重。最小扩展 FFT 边长为 2M(1+K/q)，因此 q=1 时"
              "扩展网格较大，一次 FFT 不保证比原四种反射卷积更快。", "",
              "本实现的镜像映射缓存上限为 96 MiB。M=64 的映射被缓存，而本次 M=256/512"
              "高 q 配置按每块 8 个镜像重新生成映射；生成和源强 scatter 均计入在线时间。"
              "所以持久存储不必随 M 单调增加，减少持久存储也不代表在线更快。", "",
              "点源误差、互易性、跨单元连续性和秩诊断不依赖 FFT 执行方式；它们可保留原 WP1 数据。"
              "分布源在线时间、核准备、持久存储、显存峰值和累计成本曲线应使用新版的成套测量。"
              "新旧时间来自不同日期，速度比属于本工作站的实测，不是普遍加速定理。", ""]
    path = root / "fft_backend_comparison.csv"
    if path.exists():
        lines += ["|域|q|K|M|CP1 在线 ms|新版在线 ms|实测比值 CP1/新版|",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for _, row in pd.read_csv(path).iterrows():
            lines.append(f"|{row.domain}|{int(row.q)}|{int(row.K)}|{int(row.M)}|"
                         f"{row.b_median_s_CP1*1000:.3f}|{row.b_median_s_merged*1000:.3f}|"
                         f"{row.measured_online_speed_ratio:.2f}|")
    lines += ["", "## 点源对照与重建记录", "",
              "M 是固定外部源、列缩放和截断 SVD 的可复用 MFS Green 表示。M+I 先加入"
              "三角域的三个或方域的八个经典首层反射镜像，再求剩余边界修正。eta 在独立的"
              "200 个调参源上选择；每个 Ns 同时报告该 eta 和 eta=4。测试位置没有用于调参。", "",
              "CP1 未持久保存 LGNN 系数，本轮按其种子和采样规则重建并保存了系数。"
              "L 的两个相对误差仍取原 CSV；缺少的最大绝对误差由重建模型补算，差异记录在"
              "wp1b_LGNN_reconstruction_audit.csv。M 的文档指定离线 A 取 B1 离线对象的成本，"
              "点源专用分解/场基成本另外保留。", ""]
    for filename in ("wp1b_pointload_M.csv", "wp1b_pointload_MI.csv"):
        path = root / filename
        if path.exists():
            data = pd.read_csv(path)
            counts = data.groupby(["domain", "N_s", "eta"]).size()
            lines.append(f"{filename}：{len(data)} 行；每个配置的样本数范围为 {counts.min()}–{counts.max()}。")
    lines += ["", "|域|方法|配置|1000 源的 corrector 误差中位数|95% 分位数|最大值|",
              "|---|---|---|---:|---:|---:|"]
    for name in PAIRS:
        for filename, method in (("wp1b_pointload_L.csv", "L"), ("wp1b_pointload_M.csv", "M"),
                                 ("wp1b_pointload_MI.csv", "M+I")):
            path = root / filename
            if not path.exists():
                continue
            data = pd.read_csv(path)
            data = data[data.domain == name]
            data = data[data.q == 16] if method == "L" else data[(data.N_s == 512) & (data.eta == 4)]
            if data.empty:
                continue
            error = data.err_corrector.to_numpy()
            label = "q=16 (原 CP1 相对误差)" if method == "L" else "Ns=512, eta=4"
            lines.append(f"|{name}|{method}|{label}|{np.median(error):.3e}|"
                         f"{np.percentile(error, 95):.3e}|{error.max():.3e}|")
    path = root / "implementation_checks.json"
    if path.exists():
        lines += ["", "新旧 FFT 的实际训练系数等价性补测保存在 implementation_checks.json。"
                  "有限精度下的重排差异并不严格为零，不能把计算顺序调整宣称为逐位一致。"]
    lines += ["", "## 其他计算", "",
              "A3 将零边界 LGNN 解与 MFS 的调和 lifting 相加；总解误差、零边界部分误差及 lifting"
              "误差分别列出。原约 0.399 的 Green 边界积分结果保留，不借 lifting 的结果改写。", "",
              "A4 重用原 pairs/faces 的坐标，因原数组没有函数值而补算了场值。分层同时给出绝对量、"
              "原分母归一量和 corrector 尺度归一量；计数小于 20 的组标 indicative。", "",
              "A5 的旧 checkpoint 没有 1200 个训练标签，按原种子及 FD-AMG 配方重建并核对"
              "归一化统计。每域仅一次 fp32 训练，训练/latent/推断均为 64×64；保留原 early-stop"
              "规则。转 fp64 的测试不重新训练。训练权重可作为本地复现实物，正式轻量数据包应排除"
              "Geo-FNO .pt 并列在 excluded_checkpoints.csv。", "",
              "所有状态以 delivery_status.csv 和 failures.csv 为准；文件存在不等于验证通过。"
              "此前 B1 的独立边界验证失败记录仍保留在 CP1，本轮没有将其改成通过。"]
    for filename, columns in (("wp1b_dirichlet.csv", ("route", "q", "error_mean", "E_v", "E_w")),
                               ("wp1b_geofno_fp32.csv", ("domain", "epochs", "training_time_s", "E_fp32_mean", "E_cast_fp64_mean", "b_s"))):
        path = root / filename
        if path.exists():
            table = pd.read_csv(path)
            selected = [column for column in columns if column in table]
            lines += ["", f"### {filename}", "", "```text", table[selected].to_string(index=False), "```"]
    path = root / "geofno_precision_comparison.csv"
    if path.exists():
        table = pd.read_csv(path)
        columns = ["domain", "epochs_fp32", "epochs_CP1_fp64", "mean_epoch_time_fp32_s",
                   "mean_epoch_time_CP1_fp64_s", "error_mean_fp32", "error_mean_CP1_fp64", "b_s", "b_cast_fp64_s"]
        lines += ["", "### Geo-FNO 精度对照", "",
                  "fp32 与原 fp64 的训练轨迹及停止 epoch 不同，不能将总训练时间之比视作"
                  "单纯的每步精度加速倍数。表中同时提供每 epoch 平均成本，以及本轮相同"
                  "训练权重转 fp64、相同推断子批次下的在线时间；后者不重新训练。", "",
                  "```text", table[[c for c in columns if c in table]].to_string(index=False), "```"]
    (root / "计算结果说明.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root / "计算结果说明.md"


def summary(directory):
    root = Path(directory)
    statuses = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(root.glob("status_A*.json"))]
    status = pd.DataFrame(statuses)
    if not status.empty:
        print(status[["task", "status", "wall_s"]].to_string(index=False))
    for name in ("wp2b.csv", "wp1b_timings.csv", "wp1b_dirichlet.csv", "wp1b_geofno_fp32.csv"):
        path = root / name
        if path.exists():
            print(f"\n{name}\n{pd.read_csv(path).to_string(index=False, max_rows=12)}")
    return status


def plot_results(directory):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    root = Path(directory)
    files = []
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"],
                         "font.size": 9, "pdf.fonttype": 42, "mathtext.fontset": "stix"})
    path = root / "wp2b.csv"
    if path.exists():
        data = pd.read_csv(path)
        fig, ax = plt.subplots(figsize=(5.4, 3.4), layout="constrained")
        for name, rows in data.groupby("domain"):
            ax.scatter(rows.b_s * 1000, rows.E_mean, label=name, s=35)
            for _, row in rows.iterrows():
                align_right = int(row.M) == 512
                ax.annotate(f"q={int(row.q)}, M={int(row.M)}", (row.b_s*1000, row.E_mean),
                            xytext=(-4, -12) if align_right else (4, 3), textcoords="offset points",
                            ha="right" if align_right else "left",
                            va="top" if align_right else "bottom", fontsize=7)
        ax.set(xscale="log", yscale="log", xlabel="Host-to-host batch mean per query (ms)",
               ylabel="Mean relative $L_2$ error")
        ax.legend(frameon=False)
        ax.margins(y=.15)
        ax.grid(alpha=.2, which="both")
        for extension in ("pdf", "png"):
            dest = root / "figures" / f"A2_A6_cost_error.{extension}"
            fig.savefig(dest, dpi=1000, bbox_inches="tight")
            files.append(dest)
        plt.close(fig)
    path = root / "wp1b_bands.csv"
    if path.exists():
        bands = pd.read_csv(path)
        if "median_err_corrector" in bands:
            fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained")
            palette = {"L": "#0072B2", "M128": "#009E73", "M512": "#CC79A7", "M+I": "#D55E00"}
            ticks = ["(0,2]", "(2,5]", "(5,15]", "(15,60]", "(60,250]"]
            labels = list(bands.band.drop_duplicates())
            categories = []
            for lo, hi in ((0, 2), (2, 5), (5, 15), (15, 60), (60, 250)):
                matches = [label for label in labels if label.startswith("(") and
                           label.endswith(f", {float(hi)}]")]
                categories.append(matches[0] if matches else f"({float(lo)}, {float(hi)}]")
            for panel, (name, ax) in enumerate(zip(("circle", "square", "triangle"), axes)):
                selected = bands[bands.domain == name]
                tuning = pd.concat([pd.read_csv(root / "tuning_M.csv"), pd.read_csv(root / "tuning_MI.csv")])
                for method, Ns, key in (("L", None, "L"), ("M", 128, "M128"),
                                         ("M", 512, "M512"), ("M+I", 64, "M+I")):
                    group = selected[selected.method == method]
                    if method == "L":
                        group = group[group.q == 16]
                    else:
                        if name == "circle" and method == "M+I":
                            continue
                        choose = tuning[(tuning.domain == name) & (tuning.Ns == Ns)
                                        & (tuning.method == ("MI" if method == "M+I" else "M"))]
                        eta = choose.loc[choose.median_err_corrector.idxmin(), "eta"]
                        group = group[(group.N_s == Ns) & (group.eta == eta)]
                    for edge, rows in group.groupby("edge_on_box_face"):
                        rows = rows.set_index("band").reindex(categories)
                        suffix = (" legs" if edge else " hypotenuse") if name == "triangle" else ""
                        label = ("L q=16" if method == "L" else f"{method}, Ns={Ns}") + suffix
                        ax.plot(range(5), rows.median_err_corrector, color=palette[key],
                                marker="o" if method == "L" else "D", ms=4,
                                ls="--" if name == "triangle" and not edge else "-", label=label)
                ax.set_yscale("log")
                ax.set_xticks(range(5), ticks, rotation=45, ha="right", fontsize=10)
                ax.tick_params(axis="y", labelsize=10)
                ax.set_xlabel("Distance to boundary band", fontsize=12)
                ax.set_ylabel("Median corrector error", fontsize=12)
                ax.set_title(f"({chr(97+panel)}) {name.capitalize()}", fontsize=12)
                ax.grid(alpha=.2, which="both")
                if name == "triangle":
                    ax.legend(handles=[Line2D([], [], color="0.3", ls="-", label="Legs"),
                                       Line2D([], [], color="0.3", ls="--", label="Hypotenuse")],
                              frameon=False, fontsize=8, loc="upper right")
            handles = [Line2D([], [], color=palette[key], marker="o" if key == "L" else "D",
                              ms=4, label=label)
                       for key, label in (("L", "L, q=16"), ("M128", "M, Ns=128"),
                                          ("M512", "M, Ns=512"), ("M+I", "M+I, Ns=64"))]
            fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 1.08),
                       ncol=4, frameon=False, fontsize=9)
            for extension in ("pdf", "png"):
                dest = root / "figures" / f"F3_point_source_bands.{extension}"
                fig.savefig(dest, dpi=1000, bbox_inches="tight")
                files.append(dest)
            plt.close(fig)
    return files


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("init", "preflight", "A1", "A2", "A3", "A4", "A5", "A6", "all", "worker", "summary", "finalize"))
    parser.add_argument("--directory")
    parser.add_argument("--spec")
    parser.add_argument("--destination")
    args = parser.parse_args()
    directory = new_run(directory=args.directory)
    if args.action == "worker":
        cold_worker(directory, json.loads(args.spec), args.destination)
        return
    if args.action == "init":
        return
    if args.action == "preflight":
        preflight(directory)
        return
    if args.action == "summary":
        summary(directory)
        plot_results(directory)
        return
    if args.action == "finalize":
        print(finalize_protocol(directory).to_string(index=False))
        plot_results(directory)
        write_report(directory)
        refresh_manifest(directory)
        return
    tasks = ("A6", "A1", "A2", "A3", "A4", "A5") if args.action == "all" else (args.action,)
    for task in tasks:
        run_task(directory, task)






# Export this readable definition cell for independent cold workers.
if "__file__" not in globals():
    _notebook_path = ROOT / "Paper1_Checkpoint2_20261002.ipynb"
    _cells = json.loads(_notebook_path.read_text(encoding="utf-8"))["cells"]
    _definition = next(c for c in _cells if c.get("id") == "cp2-definitions")
    _driver = ROOT / "paper1_checkpoint2.py"
    _driver.write_text("".join(_definition["source"]) + '\nif __name__ == "__main__":\n    main()\n', encoding="utf-8")
    __file__ = str(_driver)
cp2 = types.SimpleNamespace(DEFAULT_CP1=DEFAULT_CP1, new_run=new_run, preflight=preflight,
                           run_task=run_task, summary=summary, plot_results=plot_results, finalize_protocol=finalize_protocol, write_report=write_report, refresh_manifest=refresh_manifest, audit_a5_cast=audit_a5_cast)

if __name__ == "__main__":
    main()
