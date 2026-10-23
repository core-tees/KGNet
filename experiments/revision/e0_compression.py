"""E0 only: frozen-model trace compression audit and controlled refits.

No accepted checkpoint, model, or reference file is modified. Later experiments
are deliberately not dispatched from this module.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "8"
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(WORKSPACE / "paper1_checkpoint6"))
import paper1_checkpoint2 as cp
from cp6_preflight import check_host, require_clear_host

PROTOCOL = "paper1-revision-E0-20261021-v1"
SPEC_ATTACHMENT = Path("C:/Users/Zexuan Xu/.codex/attachments/de87fe47-3fef-4d3a-96e7-99d7397ac573/已粘贴的文本.txt")
SPECS = (("circle", 16, 3), ("triangle", 16, 5), ("square", 1, 3))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def convert(v):
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, Path):
            return str(v)
        raise TypeError(type(v).__name__)
    def clean(v):
        if isinstance(v, dict):
            return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if isinstance(v, np.ndarray):
            return clean(v.tolist())
        if isinstance(v, np.generic):
            return clean(v.item())
        if isinstance(v, float) and not math.isfinite(v):
            return None
        return v
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(clean(value), indent=2, default=convert, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def progress(directory, stage, **values):
    write(Path(directory) / "progress.json", dict(stage=stage, pid=os.getpid(),
          recorded_utc=datetime.now(timezone.utc).isoformat(), **values))
    print(f"[E0] {stage}: {values}", flush=True)


def table(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.3g")


def prepare(directory=None):
    directory = Path(directory or HERE / "results" / datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    if (directory / "config.json").exists():
        return directory
    accepted = Path(read(WORKSPACE / "paper1_checkpoint4_latest.json")["directory"])
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("inputs/models", "inputs/loads", "inputs/sources", "spectra", "models", "cold", "scores", "references", "logs", "code", "diagnostics"):
        (directory / name).mkdir(parents=True, exist_ok=True)
    shutil.copy2(accepted / "runtime_cells.json", directory / "runtime_cells.json")
    if SPEC_ATTACHMENT.exists():
        shutil.copy2(SPEC_ATTACHMENT, directory / "inputs/experiment_design.md")
    for name, q, K in SPECS:
        shutil.copy2(accepted / "models" / f"{name}_q{q}_K{K}.pt", directory / "inputs/models")
        shutil.copy2(accepted / "inputs/cp1" / f"loads_{name}.json", directory / "inputs/loads")
        shutil.copy2(accepted / "sources" / f"{name}_test.csv", directory / "inputs/sources")
    config = dict(protocol=PROTOCOL, accepted_snapshot=str(accepted), specs=SPECS,
        boundary_points=2000, tau_svd=1e-12, rank_tolerance=1e-12,
        extra_rank_tolerance=1e-10, factors=[0.5, 1, 2], cold_repeats=3,
        distributed_grid=256, point_receiver_grid=128, near_distance=15.,
        physical_mask_radius=3 * 500 / 128, load_seed=20260924, source_seed=20260926,
        training_sources_per_cell="max(16,ceil(1024/q^2))",
        validation_sources_per_cell="max(4,ceil(256/q^2))",
        source_seed_policy="Unchanged frozen SEED and SEED+7919 validation sampling",
        basis_change="Only polynomial order changes; original projection/SVD/shared-a0 solve retained",
        rank_policy="Each of four matrices independently column-normalized; TSQR then SVD, never normal equations",
        old_figure_policy="Also report unnormalized single-source SVD rank at frozen RANK_TOL",
        A_scope="Post-import cold fit including validation plus merged FFT kernel/scatter preparation at M=256; no scoring/file I/O",
        b="Not a requested E0 endpoint; no invented online timing. Later E2 uses 3 warmups/20 batches.",
        stop_after_E0=True, accepted_files_immutable=True,
        predictions="Cold repeat 0 is scored, never a best-of-repeats selection",
        output="CSV 3 significant digits; summary JSON and NPZ retain full precision")
    write(directory / "config.json", config)
    hashes = {str(p.relative_to(directory)): digest(p) for p in (directory / "inputs").rglob("*") if p.is_file()}
    hashes["runtime_cells.json"] = digest(directory / "runtime_cells.json")
    write(directory / "frozen_inputs.json", hashes)
    write(HERE / "latest.json", {"directory": str(directory)})
    progress(directory, "prepared", status="not_started")
    return directory


def verify_inputs(directory):
    for rel, expected in read(Path(directory) / "frozen_inputs.json").items():
        if digest(Path(directory) / rel) != expected:
            raise RuntimeError(f"Frozen input was changed: {rel}")


def scope(directory):
    verify_inputs(directory)
    ns = cp.load_scope(directory)
    ns.update(S_STAR="box_mfs_svd_arnoldi", BOX_MFS_RCOND=1e-12, GPU_BLOCK_RCOND=1e-12,
              BOUNDARY_POINTS=2000, MULTI_SOURCE_MODE="stratified")
    return ns


def frozen_model(directory, ns, name, q, K):
    data = torch.load(Path(directory) / "inputs/models" / f"{name}_q{q}_K{K}.pt", map_location="cpu", weights_only=False)
    model = ns["LGNNModel2D"](ns["DOMAINS"][name], q, K, data["alpha"].to(ns["DEVICE"]),
                            use_a0=True, alpha_mode="cellwise")
    return model, data


def source_sets(ns, domain, q):
    tr, _ = domain.sample_sources_stratified(q, max(16, math.ceil(1024/q**2)), seed=ns["SEED"])
    ho, _ = domain.sample_sources_stratified(q, max(4, math.ceil(256/q**2)), seed=ns["SEED"]+7919)
    return np.asarray(tr), np.asarray(ho)


def boundary_distance(domain, points):
    p = np.asarray(points)
    if domain.name == "circle":
        centre = .5 * (domain.bbox_min + domain.bbox_max)
        return .5 * domain.L[0] - np.linalg.norm(p-centre, axis=1)
    x, y = (p-domain.bbox_min).T
    if domain.name == "triangle":
        return np.minimum.reduce([x, y, (domain.L[0]-x-y)/math.sqrt(2)])
    return np.minimum.reduce([x, y, domain.L[0]-x, domain.L[1]-y])


def selected_sources(ns, domain, q, training):
    cell = np.array([q//2, q//2])
    centre = domain.denormalize((cell[None]+.5)/q)[0]
    if not domain.inside(centre[None])[0]:
        grid = np.array([(x,y) for y in range(q) for x in range(q)])
        cc = domain.denormalize((grid+.5)/q)
        valid = domain.inside(cc)
        cc, grid = cc[valid], grid[valid]
        index = np.argmin(np.sum((cc-.5*(domain.bbox_min+domain.bbox_max))**2, axis=1))
        centre = cc[index]
    scaled = domain.normalize(training)*q
    theta = scaled-np.floor(scaled)
    face = np.min(np.minimum(theta, 1-theta), axis=1)
    return [("centre", centre), ("boundary", training[np.argmin(boundary_distance(domain, training))]),
            ("face", training[np.argmin(face)])]


def tsqr_update(current, block):
    reduced = torch.linalg.qr(block, mode="r").R
    if current is None:
        return reduced
    return torch.linalg.qr(torch.cat([current, reduced]), mode="r").R


def reduced_spectrum(R, normalized=True):
    if normalized:
        scales = torch.linalg.vector_norm(R, dim=0)
        R = R / scales.clamp_min(torch.finfo(R.dtype).tiny)
    return torch.linalg.svdvals(R).detach().cpu().numpy()


def numerical_rank(singular, tolerance):
    a = np.asarray(singular)
    return int(np.count_nonzero(a > tolerance*a[0])) if a.size and a[0] > 0 else 0


def classify(base_E, doubled_E, base_R, doubled_R, rho_y_max):
    if not all(np.isfinite(v) and v >= 0 for v in (base_E,doubled_E,base_R,doubled_R,rho_y_max)):
        return "incomplete"
    if doubled_E < base_E/2:
        return "compression_limited_stop"
    change_E = abs(doubled_E-base_E)/max(base_E, 1e-300)
    change_R = abs(doubled_R-base_R)/max(base_R, 1e-300)
    if change_E < .2 and change_R < .2 and rho_y_max < base_R:
        return "compression_not_accuracy_limiting"
    return "intermediate_sensitivity"


@torch.inference_mode()
def e0a(directory, ns):
    rows, details = [], []
    root = Path(directory)
    for name, q, K in SPECS:
        domain = ns["DOMAINS"][name]
        training, heldout = source_sets(ns, domain, q)
        boundary = domain.sample_boundary(2000)[0]
        model, stored = frozen_model(root, ns, name, q, K)
        n_img = ns["count_images_qK"](q, K, domain=domain)
        trace = ns["box_trace_arnoldi_basis"](domain, boundary, n_img)
        Q = trace["Q"]
        groups = ns["source_cell_indices"](domain, training, q)
        for source_label, src in selected_sources(ns, domain, q, training):
            cell = np.clip(np.floor(domain.normalize(src[None])[0]*q).astype(int), 0, q-1)
            tag = f"E0a_{name}_q{q}K{K}_{source_label}"
            progress(root, tag, status="running")
            B, y = ns["build_cell_basis_rhs_torch"](src[None], boundary, domain, q, K, cell)
            A = torch.cat([torch.ones_like(y), B], dim=1)
            projected = Q.T @ A
            rho_y = float((torch.linalg.vector_norm(y-Q@(Q.T@y))/torch.linalg.vector_norm(y)).cpu())
            rho_B = float((torch.linalg.vector_norm(B-Q@(Q.T@B), dim=0)/torch.linalg.vector_norm(B, dim=0)).max().cpu())
            spectra = dict(single_raw=reduced_spectrum(A), single_comp=reduced_spectrum(projected),
                           single_raw_unnormalized=reduced_spectrum(A, False))
            same = training[np.all(groups == cell, axis=1)]
            rawR, compR = None, None
            for block, rhs in ns["iter_cell_basis_rhs_blocks_torch"](same, boundary, domain, q, K, cell,
                    boundary_chunk=len(boundary), source_chunk=8):
                augmented = torch.cat([torch.ones_like(rhs), block], dim=1)
                projected_block, _, _ = ns["_box_project_source_rows"](augmented, rhs, Q, len(boundary))
                rawR = tsqr_update(rawR, augmented)
                compR = tsqr_update(compR, projected_block)
            spectra.update(cell_raw=reduced_spectrum(rawR), cell_comp=reduced_spectrum(compR))
            np.savez(root / "spectra" / f"{tag}.npz", source=src, cell=cell, **spectra)
            for matrix, singular in spectra.items():
                table(root / "spectra" / f"{tag}_{matrix}.csv",
                      [dict(index=i+1, singular_value=v, relative=v/singular[0]) for i,v in enumerate(singular)])
            row = dict(Domain=name, q=q, K=K, Source=source_label, x=src[0], y=src[1],
                cell_r1=cell[0], cell_r2=cell[1], n_Q=Q.shape[1], polynomial_order=trace["order"],
                basis_kind=trace["basis_kind"], N_qK_plus_1=n_img+1, cell_training_sources=len(same),
                rho_y=rho_y, rho_B=rho_B, rank_tolerance=1e-12,
                figure10_tolerance=ns["RANK_TOL"],
                figure10_unnormalized_rank=numerical_rank(spectra["single_raw_unnormalized"], ns["RANK_TOL"]))
            for matrix in ("single_raw", "single_comp", "cell_raw", "cell_comp"):
                row[f"r_{matrix}"] = numerical_rank(spectra[matrix], 1e-12)
                row[f"r_{matrix}_tol1e10"] = numerical_rank(spectra[matrix], 1e-10)
            rows.append(row)
            details.append(row.copy())
            table(root / "T0a.csv", rows)
            del A, B, y, projected, rawR, compR
        details.append(dict(Domain=name, frozen_metadata=stored["metadata"], n_Q=int(Q.shape[1]),
                            polynomial_order=int(trace["order"]), basis_kind=trace["basis_kind"],
                            training_count=len(training), heldout_count=len(heldout),
                            orthogonality_error=float(torch.linalg.matrix_norm(Q.T@Q-torch.eye(Q.shape[1],device=Q.device)).cpu())))
        del model
    write(root / "E0a_summary.json", dict(protocol=PROTOCOL, rows=rows, details=details,
          recorded_utc=datetime.now(timezone.utc).isoformat(), code_sha256=digest(HERE/"e0_compression.py"),
          hardware=read(root/"environment.json"), configuration=read(root/"config.json"),
          result="No refit performed in E0a; retained solver rank is not n_Q",
          old_figure_difference="Unnormalized raw matrix with frozen RANK_TOL; new spectra are normalized"))
    return rows


def install_basis(ns, domain, boundary, q, K, factor):
    n_img = ns["count_images_qK"](q, K, domain=domain)
    original = ns["box_trace_arnoldi_basis"]
    original_trace = original(domain, boundary, n_img)
    base_order = int(original_trace["order"])
    order = max(1, int(round(base_order * factor)))
    if domain.name == "square":
        raise ValueError("E0b changes basis order only for circle and triangle")
    # Baseline calls precisely the old builder; variants change only degree.
    Q = original_trace["Q"] if factor == 1 else ns["_box_arnoldi_complex_trace_basis"](domain, boundary, order)
    trace = dict(Q=Q, order=order, basis_kind=original_trace["basis_kind"])
    def fixed_basis(actual_domain, actual_boundary, n_columns):
        if actual_domain.name != domain.name or len(actual_boundary) != len(boundary):
            raise RuntimeError("An E0 refit tried to use another boundary")
        return trace
    ns["box_trace_arnoldi_basis"] = fixed_basis
    return trace, base_order


@torch.inference_mode()
def cold_worker(directory, name, q, K, factor, repeat, destination):
    ns = scope(directory)
    domain = ns["DOMAINS"][name]
    torch.empty(1, device=ns["DEVICE"])
    torch.cuda.synchronize()
    ns["_BOX_TRACE_BASIS_CACHE"].clear()
    # Construct the selected Q inside the cost interval, not before it.
    capture = []
    original_cell = ns["_box_cell_projected_solve"]
    def capture_cell(*args, **kwargs):
        value = original_cell(*args, **kwargs)
        cell = np.asarray(args[5], dtype=int)
        capture.append(dict(r1=int(cell[0]), r2=int(cell[1]), retained_rank=int(value[1])))
        if len(capture) % 25 == 0:
            progress(directory, "E0b_refit", status="running", domain=name, factor=factor, repeat=repeat, cells=len(capture))
        return value
    ns["_box_cell_projected_solve"] = capture_cell
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    boundary = domain.sample_boundary(2000)[0]
    trace, base_order = install_basis(ns, domain, boundary, q, K, factor)
    trained = ns["train_lgnn_cellwise_gpu"](domain, q=q, K=K, n_sources=1024, n_boundary=2000,
        seed=ns["SEED"], sources_per_cell=max(16,math.ceil(1024/q**2)),
        val_sources_per_cell=max(4,math.ceil(256/q**2)), rcond=1e-12)
    torch.cuda.synchronize()
    fit_s = time.perf_counter()-t0
    start = time.perf_counter()
    import paper1_cp4_kernels as kernels
    plan = kernels.cached_fft_plan(ns, trained["model"], domain, 256, sample_limit=8)
    torch.cuda.synchronize()
    plan_s = time.perf_counter()-start
    record = dict(protocol=PROTOCOL, domain=name, q=q, K=K, factor=factor, repeat=repeat,
        pid=os.getpid(), fit_s=fit_s, plan_s=plan_s, A_s=fit_s+plan_s,
        n_Q=int(trace["Q"].shape[1]), order=int(trace["order"]), baseline_order=base_order,
        ranks=capture, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        training_sources=trained["actual_Ns"], validation_sources=trained["actual_val_sources"],
        archived_source_sha256=digest(HERE / "e0_compression.py"),
        timing_scope=read(Path(directory)/"config.json")["A_scope"])
    model_path = Path(directory)/"models"/f"{name}_q{q}K{K}_factor{factor:g}_repeat{repeat}.pt"
    torch.save(dict(alpha=trained["alpha"].detach().cpu(), metadata=record), model_path)
    record["model_file"] = str(model_path)
    write(destination, record)


@torch.inference_mode()
def residuals(ns, model, sources, boundary, Q):
    cells = ns["source_cell_indices"](model.domain, sources, model.q)
    ids = cells[:,1]*model.q+cells[:,0]
    rows = []
    for bid in np.unique(ids):
        selected = np.flatnonzero(ids==bid)
        r = np.array([bid%model.q, bid//model.q])
        alpha = model.image_alpha_for_cell(*r).reshape(-1,1)
        for lo in range(0,len(selected),8):
            index = selected[lo:lo+8]
            B, y = ns["build_cell_basis_rhs_torch"](sources[index], boundary, model.domain,
                         model.q, model.K, r)
            res = model.a0 + B@alpha-y
            blocks = res.reshape(len(index),len(boundary))
            ys = y.reshape(len(index),len(boundary))
            raw2 = (blocks.square()).sum(1).cpu().numpy()
            rhs2 = ys.square().sum(1).cpu().numpy()
            comp2 = (blocks@Q).square().sum(1).cpu().numpy()
            comp_rhs2 = (ys@Q).square().sum(1).cpu().numpy()
            rho2 = (ys-(ys@Q)@Q.T).square().sum(1).cpu().numpy()
            for j, ix in enumerate(index):
                rows.append(dict(src_id=int(ix),x=float(sources[ix,0]),y=float(sources[ix,1]),
                    numerator2=float(raw2[j]),denominator2=float(rhs2[j]),
                    compressed_numerator2=float(comp2[j]),compressed_denominator2=float(comp_rhs2[j]),
                    residual=float(np.sqrt(raw2[j]/rhs2[j])),rho_y=float(np.sqrt(rho2[j]/rhs2[j]))))
    def pooled(numerator,denominator):
        return math.sqrt(sum(r[numerator] for r in rows)/sum(r[denominator] for r in rows))
    return rows, dict(raw=pooled("numerator2","denominator2"),
                     compressed=pooled("compressed_numerator2","compressed_denominator2"),
                     rho_y_max=max(r["rho_y"] for r in rows))


def point_reference(directory, ns, name, sources):
    root = Path(directory)
    path = root/"references"/f"{name}_point_M128.npz"
    target, mask = cp.point_grid(ns,ns["DOMAINS"][name],128)
    if not path.exists():
        if name == "circle":
            ref = np.stack([ns["g47_reference_green"](ns["DOMAINS"][name],target,s) for s in sources])
        else:
            values = cp.square_reference_grid(ns,ns["DOMAINS"][name],sources,M=128,terms=1024)
            if name == "triangle":
                values -= cp.square_reference_grid(ns,ns["DOMAINS"][name],500-sources[:,::-1],M=128,terms=1024)
            ref = values[:,mask]
        free = -np.log(np.linalg.norm(target[None]-sources[:,None],axis=-1))/(2*math.pi)
        np.savez_compressed(path,reference=ref,free=free,sources=sources,target=target)
    with np.load(path) as a:
        if not np.array_equal(a["sources"], sources) or not np.array_equal(a["target"],target):
            raise RuntimeError("Point reference cache mismatch")
        return target,a["reference"],a["free"]


@torch.inference_mode()
def score_model(directory, ns, model, factor_label, trace):
    import paper1_cp4_kernels as kernels
    root = Path(directory)
    domain, q, K = model.domain, model.q, model.K
    tag = f"{domain.name}_q{q}K{K}_{factor_label}"
    boundary = domain.sample_boundary(2000)[0]
    tr,ho = source_sets(ns,domain,q)
    trrows,trstat = residuals(ns,model,tr,boundary,trace["Q"])
    horows,hostat = residuals(ns,model,ho,boundary,trace["Q"])
    table(root/"scores"/f"E0b_{tag}_training.csv",trrows)
    table(root/"scores"/f"E0b_{tag}_heldout.csv",horows)
    record = read(root/"inputs/loads"/f"loads_{domain.name}.json")
    if int(record["seed"]) != 20260924 or int(record["count"]) != 50:
        raise RuntimeError("The archived load set is not the prescribed one")
    fields = ns["_evaluate_mms_family"](domain,256,{k:np.asarray(v) for k,v in record["parameters"].items()},output_dtype=np.float64)
    plan = kernels.cached_fft_plan(ns,model,domain,256,sample_limit=8)
    prediction = ns["apply_merged_image_fft_batch"](model,domain,fields["f"].to(ns["DEVICE"]),plan).cpu().numpy()
    mask = np.asarray(fields["mask"],bool)
    exact = fields["u"].numpy()
    err = np.linalg.norm((prediction-exact)[:,mask],axis=1)/np.linalg.norm(exact[:,mask],axis=1)
    table(root/"scores"/f"E0b_{tag}_loads.csv",[dict(load_id=i,rel_l2_error=e) for i,e in enumerate(err)])
    del prediction,plan,fields,exact
    cp.release()
    sources = pd.read_csv(root/"inputs/sources"/f"{domain.name}_test.csv")[["xi_x","xi_y"]].to_numpy()
    if len(sources) != 1000:
        raise RuntimeError("The archived point-source set must have 1000 positions")
    targets,ref,free = point_reference(root,ns,domain.name,sources)
    pointplan = kernels.point_plan(ns,model,targets,source_limit=4)
    predicted = kernels.point_predict(pointplan,sources).numpy()
    diff = predicted-ref
    ecorr = np.linalg.norm(diff,axis=1)/np.linalg.norm(ref-free,axis=1)
    far = np.linalg.norm(targets[None]-sources[:,None],axis=-1)>3*500/128
    emask = np.linalg.norm(np.where(far,diff,0),axis=1)/np.linalg.norm(np.where(far,ref,0),axis=1)
    distance = boundary_distance(domain,sources)
    pointrows = [dict(src_id=i,x=s[0],y=s[1],dist_bdry=distance[i],near=bool(distance[i]<15),
                     Ecorr=ecorr[i],Emask=emask[i]) for i,s in enumerate(sources)]
    table(root/"scores"/f"E0b_{tag}_points.csv",pointrows)
    np.savez_compressed(root/"scores"/f"E0b_{tag}_raw.npz",load_errors=err,
                        source_coordinates=sources,corrector_errors=ecorr,masked_errors=emask,
                        boundary_distance=distance,training_rows=np.array([list(r.values()) for r in trrows]),
                        heldout_rows=np.array([list(r.values()) for r in horows]))
    return dict(E=float(err.mean()),E_median=float(np.median(err)),E_max=float(err.max()),
        R_tr=trstat["raw"],R_tr_compressed=trstat["compressed"],R_ho=hostat["raw"],
        R_ho_compressed=hostat["compressed"],rho_y_ho_max=hostat["rho_y_max"],
        Corr_median_far=float(np.median(ecorr[distance>=15])),source_count=len(sources),load_count=len(err))


def run_e0(directory):
    root = Path(directory)
    require_clear_host(root, filename="host_preflight.json")
    verify_inputs(root)
    lock = root/"worker.lock"
    if lock.exists():
        import psutil
        old=read(lock)
        if psutil.pid_exists(old["pid"]):
            raise RuntimeError(f"E0 worker already exists: {old['pid']}")
    write(lock,dict(pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat()))
    try:
        ns=scope(root)
        write(root/"environment.json",dict(python=sys.version,numpy=np.__version__,torch=torch.__version__,
              gpu=torch.cuda.get_device_name(),dtype="float64",tf32=False,cpu_threads=8))
        if not (root/"E0a_summary.json").exists():
            e0a(root,ns)
        arows=read(root/"E0a_summary.json")["rows"]
        del ns
        cp._SCOPE=None
        cp.release()
        results=[]
        for name,q,K in SPECS[:2]:
            for factor in (.5,1.,2.):
                records=[]
                for repeat in range(3):
                    destination=root/"cold"/f"{name}_q{q}K{K}_factor{factor:g}_r{repeat}.json"
                    if not destination.exists():
                        if (root/"STOP_E0").exists():
                            progress(root,"paused",status="checkpoint_saved");return
                        require_clear_host(root,filename="host_preflight.json")
                        progress(root,"cold_refit",status="running",domain=name,factor=factor,repeat=repeat)
                        command=[sys.executable,"-X","utf8",str(HERE/"e0_compression.py"),"cold",
                            "--directory",str(root),"--domain",name,"--q",str(q),"--K",str(K),
                            "--factor",str(factor),"--repeat",str(repeat),"--destination",str(destination)]
                        with destination.with_suffix(".log").open("w",encoding="utf-8") as log:
                            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
                        try:
                            require_clear_host(root,filename="host_preflight.json")
                        except RuntimeError:
                            # Retain the rejected observation but do not reuse it as A.
                            rejected=root/"diagnostics"/(destination.stem+f"_interfered_{time.time_ns()}.json")
                            if destination.exists():
                                destination.replace(rejected)
                            raise
                    records.append(read(destination))
                scorepath=root/"scores"/f"{name}_factor{factor:g}_summary.json"
                if not scorepath.exists():
                    ns=scope(root)
                    domain=ns["DOMAINS"][name]
                    boundary=domain.sample_boundary(2000)[0]
                    trace,base_order=install_basis(ns,domain,boundary,q,K,factor)
                    data=torch.load(records[0]["model_file"],map_location="cpu",weights_only=False)
                    model=ns["LGNNModel2D"](domain,q,K,data["alpha"].to(ns["DEVICE"]),use_a0=True,alpha_mode="cellwise")
                    score=score_model(root,ns,model,f"factor{factor:g}",trace)
                    if factor==1:
                        frozen,_=frozen_model(root,ns,name,q,K)
                        score["relative_coefficient_difference_to_frozen"]=float((torch.linalg.vector_norm(model.alpha-frozen.alpha)/torch.linalg.vector_norm(frozen.alpha)).cpu())
                        score["frozen_model_score"]=score_model(root,ns,frozen,"frozen",trace)
                    write(scorepath,score)
                    del ns,model,trace
                    cp._SCOPE=None
                    cp.release()
                score=read(scorepath)
                ranks=[r["retained_rank"] for r in records[0]["ranks"]]
                result=dict(Domain=name,q=q,K=K,factor=factor,n_Q=records[0]["n_Q"],
                    polynomial_order=records[0]["order"],rank_retained_min=min(ranks),
                    rank_retained_med=float(np.median(ranks)),rank_retained_max=max(ranks),
                    A_s=float(np.median([r["A_s"] for r in records])),**score)
                results.append(result)
                table(root/"T0b.csv",[{k:v for k,v in r.items() if not isinstance(v,dict)} for r in results])
                write(root/"E0b_partial.json",results)
        decisions=[]
        for name,_,_ in SPECS[:2]:
            base=next(r for r in results if r["Domain"]==name and r["factor"]==1)
            double=next(r for r in results if r["Domain"]==name and r["factor"]==2)
            rho=max(r["rho_y"] for r in arows if r["Domain"]==name)
            decision=classify(base["E"],double["E"],base["R_ho"],double["R_ho"],rho)
            oldE=base["frozen_model_score"]["E"]
            reproduction=abs(base["E"]-oldE)/max(oldE,1e-300)
            if reproduction>.01:
                decision="baseline_reproduction_requires_review"
            decisions.append(dict(Domain=name,decision=decision,E_base=base["E"],E_double=double["E"],
                E_improvement_factor=base["E"]/double["E"],R_ho_base=base["R_ho"],R_ho_double=double["R_ho"],
                rho_y_max=rho,baseline_error_reproduction_relative_difference=reproduction))
        write(root/"E0_FINAL_SUMMARY.json",dict(protocol=PROTOCOL,rows=results,decisions=decisions,
              recorded_utc=datetime.now(timezone.utc).isoformat(),code_sha256=digest(HERE/"e0_compression.py"),
              hardware=read(root/"environment.json"),configuration=read(root/"config.json"),
              next_experiments_started=False,accepted_models_replaced=False,
              instruction="Send E0 separately; no E1/E3/E2/E4/E5 automatically started"))
        table(root/"E0_decisions.csv",decisions)
        note=["# E0 compression audit", "", "Only E0 was executed. Accepted models and earlier records were not changed.",
              "CSV display has three significant digits; NPZ/JSON retain full precision.",
              "The solver retained rank is measured on the projected image block, not the number of trace columns.",
              "The new E0 ranks use independently column-normalized matrices and threshold 1e-12.",
              "The historical heatmap uses the unnormalized raw matrix and threshold 1e-10.", ""]
        for r in decisions:
            note.append(f"- {r['Domain']}: {r['decision']}; E improvement factor = {r['E_improvement_factor']:.3g}.")
        (root/"E0_REPORT_EN.md").write_text("\n".join(note)+"\n",encoding="utf-8")
        for src in HERE.glob("*.py"):
            shutil.copy2(src,root/"code"/src.name)
        progress(root,"E0_complete",status="awaiting_user_review",decisions=decisions)
    except Exception as error:
        write(root/"failure.json",dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
        progress(root,"failed",status="stopped",error=str(error))
        raise
    finally:
        lock.unlink(missing_ok=True)


def launch(directory):
    root=Path(directory)
    require_clear_host(root,filename="host_preflight.json")
    launchfile=root/"launch.json"
    if launchfile.exists():
        import psutil
        old=read(launchfile)
        if psutil.pid_exists(old["pid"]):
            raise RuntimeError(f"An E0 process is already running: {old['pid']}")
    logpath=root/"logs/E0.log"
    with logpath.open("a",encoding="utf-8") as log:
        process=subprocess.Popen([sys.executable,"-u","-X","utf8",str(HERE/"e0_compression.py"),
                                  "run","--directory",str(root)],stdout=log,stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    write(launchfile,dict(pid=process.pid,log=str(logpath),directory=str(root)))
    return read(launchfile)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["prepare","check","audit","run","cold","launch","status"])
    p.add_argument("--directory")
    p.add_argument("--domain")
    p.add_argument("--q",type=int)
    p.add_argument("--K",type=int)
    p.add_argument("--factor",type=float)
    p.add_argument("--repeat",type=int)
    p.add_argument("--destination")
    a=p.parse_args()
    root=Path(a.directory) if a.directory else (prepare() if a.action=="prepare" else Path(read(HERE/"latest.json")["directory"]))
    if a.action=="prepare": print(root)
    elif a.action=="check": check_host(root,filename="host_preflight.json")
    elif a.action=="audit":
        ns=scope(root)
        print(json.dumps(dict(RANK_TOL=ns["RANK_TOL"],SEED=ns["SEED"],
              min_order=ns["BOX_MFS_ARNOLDI_MIN_ORDER"],max_order=ns["BOX_MFS_ARNOLDI_MAX_ORDER"]),indent=2))
    elif a.action=="run": run_e0(root)
    elif a.action=="cold": cold_worker(root,a.domain,a.q,a.K,a.factor,a.repeat,a.destination)
    elif a.action=="launch": print(json.dumps(launch(root),indent=2))
    elif a.action=="status": print(json.dumps(read(root/"progress.json"),indent=2))


if __name__=="__main__":
    main()
