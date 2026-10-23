"""Sequential, resumable E1a/E1b/E1c; accepted main-table models are immutable."""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "8"
os.environ.setdefault("MPLBACKEND", "Agg")

import argparse
import json
import math
import hashlib
import inspect
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

import e0_compression as E0

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
PROTOCOL = "paper1-revision-E1-20261022-v1"
MAIN = (("circle",16,3), ("triangle",16,5), ("square",16,3), ("square",1,3))
SWEEP = tuple((domain,q,K) for domain,K in (("circle",3),("triangle",5),("square",3))
              for q in (1,2,4,8,16))
read, write, digest = E0.read, E0.write, E0.digest
table = E0.table


def progress(directory, stage, **values):
    write(Path(directory)/"progress.json", dict(stage=stage,pid=os.getpid(),
          recorded_utc=datetime.now(timezone.utc).isoformat(),**values))
    print(f"[E1] {stage}: {values}",flush=True)


def rounded_ratio(numerator, denominator):
    a,b = float(f"{numerator:.2g}"),float(f"{denominator:.2g}")
    return a/b if b>0 else None


def make_config(accepted, e0_run):
    return dict(protocol=PROTOCOL,accepted_snapshot=str(accepted),accepted_E0=str(e0_run),
        main_specs=MAIN,sweep_specs=SWEEP,collocation_points=2000,tau_svd=1e-12,
        source_seed=20260926,load_seed=20260924,queries=1000,distributed_queries=50,
        E1a_receiver_M=128,E1b_receiver_M=256,E1b_distributed_M=256,
        E1b_refit_sources=200,near_distance=15.,mask_radius=3*500/128,
        S1="Original cellwise projected B solve with two RHS [y,1], followed by the same raw-residual scalar a0 elimination, independently per source.",
        S2="Uncompressed [1,B], independently column normalized, truncated SVD at 1e-12.",
        rank_S1="Retained rank of Q_b^T B, excluding the separately eliminated scalar.",
        rank_S2="Retained rank of column-normalized raw [1,B], including the scalar column.",
        attribution="S1/S2 also differ in column scaling and constant elimination. Their difference alone does not isolate projection.",
        references="Disk closed form; square 1024-term separated series; triangle antisymmetric reflected square series.",
        ratio_policy="Ratio column divides medians rounded to two significant digits; CSV values have three significant digits.",
        test_data_selection=False,main_models_replaced=False,source_batch=4,
        cold_repeats=3,A_scope="Post-import fit including heldout validation plus merged kernel/scatter preparation at M256.",
        offline_reuse="Reuse the three accepted E0 baseline cold records for circle(16,3) and triangle(16,5); label origins.",
        point_timing="Per-source fitting/evaluation times are diagnostics, not b. No online b is requested in E1.",
        b_protocol_for_later_stages="Three warmups then 20 synchronized host-to-host batches.",
        sequencing="E1 only in this worker. E3, E2, E4 and E5 are not dispatched here.",
        optional_experiments=False,csv_precision=3)


def prepare(directory=None):
    e0_run=Path(read(HERE/"latest.json")["directory"])
    final=read(e0_run/"E0_FINAL_SUMMARY.json")
    if any(r["decision"]=="compression_limited_stop" for r in final["decisions"]):
        raise RuntimeError("E0 requires a main-model decision before E1")
    accepted=Path(final["configuration"]["accepted_snapshot"])
    root=Path(directory or HERE/"E1_results"/datetime.now().strftime("%Y%m%d_%H%M%S")).resolve()
    if (root/"config.json").exists():
        return root
    for name in ("inputs/models","inputs/loads","inputs/sources","models","cold","chunks","references",
                 "scores","timings","logs","diagnostics","code","source_fits"):
        (root/name).mkdir(parents=True,exist_ok=True)
    shutil.copy2(e0_run/"runtime_cells.json",root/"runtime_cells.json")
    for path in (accepted/"models").glob("*.pt"):
        shutil.copy2(path,root/"inputs/models"/path.name)
    for domain in ("circle","triangle","square"):
        shutil.copy2(accepted/"inputs/cp1"/f"loads_{domain}.json",root/"inputs/loads")
        shutil.copy2(accepted/"sources"/f"{domain}_test.csv",root/"inputs/sources")
    shutil.copy2(e0_run/"inputs/experiment_design.md",root/"inputs/experiment_design.md")
    cfg=make_config(accepted,e0_run)
    cfg["authorization"]="User approved retaining existing main-table models and proceeding sequentially through E1-E5 after E0."
    write(root/"config.json",cfg)
    hashes={str(p.relative_to(root)):digest(p) for p in (root/"inputs").rglob("*") if p.is_file()}
    hashes["runtime_cells.json"]=digest(root/"runtime_cells.json")
    write(root/"frozen_inputs.json",hashes)
    write(HERE/"latest_e1.json",{"directory":str(root)})
    for path in HERE.glob("*.py"):
        shutil.copy2(path,root/"code"/path.name)
    progress(root,"prepared",status="not_started",next="E1a")
    return root


def scope(directory):
    ns=E0.scope(directory)
    verify_kernel(directory)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return ns


def release():
    E0.cp._SCOPE=None
    sys.modules.pop("cp2_runtime",None)
    E0.cp.release()


def kernel_fingerprint():
    functions=(source_metadata,batch_tsvd,single_source_fits,corrector_predictions,metrics)
    return hashlib.sha256("".join(inspect.getsource(f) for f in functions).encode("utf-8")).hexdigest()


def verify_kernel(directory,install=False):
    path=Path(directory)/"config.json"
    cfg=read(path)
    expected=cfg.get("numerical_kernel_sha256")
    actual=kernel_fingerprint()
    if expected is not None and actual!=expected:
        raise RuntimeError("The numerical kernels changed. Preserve the previous E1 run and prepare a new run.")
    if expected is None and install:
        cfg["numerical_kernel_sha256"]=actual
        write(path,cfg)


def test_sources(directory, domain, limit):
    sources=pd.read_csv(Path(directory)/"inputs/sources"/f"{domain}_test.csv")[["xi_x","xi_y"]].to_numpy()
    if len(sources)!=1000:
        raise RuntimeError("The frozen 1000-source set is incomplete")
    return sources[:limit]


def reference(directory,ns,domain,M,sources):
    root=Path(directory)
    target,mask=E0.cp.point_grid(ns,domain,M)
    source_hash=hashlib.sha256(np.ascontiguousarray(sources).tobytes()).hexdigest()
    path=root/"references"/f"{domain.name}_M{M}_n{len(sources)}_{source_hash[:12]}.npz"
    if not path.exists():
        # E0 already contains exactly the same 1000-source reference for these cases.
        prior=Path(read(root/"config.json")["accepted_E0"])/"references"/f"{domain.name}_point_M128.npz"
        if M==128 and prior.is_file():
            with np.load(prior) as data:
                if np.array_equal(data["sources"],sources) and np.array_equal(data["target"],target):
                    return target,data["reference"]-data["free"],data["reference"]
        progress(root,"reference",status="running",domain=domain.name,M=M,sources=len(sources))
        if domain.name=="circle":
            G=np.stack([ns["g47_reference_green"](domain,target,s) for s in sources])
        else:
            values=E0.cp.square_reference_grid(ns,domain,sources,M=M,terms=1024)
            if domain.name=="triangle":
                values-=E0.cp.square_reference_grid(ns,domain,500-sources[:,::-1],M=M,terms=1024)
            G=values[:,mask]
        free=-np.log(np.linalg.norm(target[None]-sources[:,None],axis=-1))/(2*math.pi)
        C=G-free
        np.savez_compressed(path,sources=sources,target=target,corrector=C,green=G)
    with np.load(path) as data:
        if not np.array_equal(data["sources"],sources) or not np.array_equal(data["target"],target):
            raise RuntimeError("Reference cache does not match source/receiver coordinates")
        return target,data["corrector"],data["green"]


def source_metadata(domain,sources,q):
    sources=np.asarray(sources)
    local=domain.normalize(sources)*q
    cells=np.clip(np.floor(local).astype(int),0,q-1)
    theta=local-cells
    face=np.min(np.minimum(theta,1-theta)*domain.L[None]/q,axis=1)
    distance=E0.boundary_distance(domain,sources)
    result=[]
    if domain.name=="circle":
        center=.5*(domain.bbox_min+domain.bbox_max)
        delta=sources-center
        radius=.5*domain.L[0]
        den=np.sum(delta*delta,axis=1)
        kelvin=center+radius**2*delta/np.maximum(den[:,None],1e-300)
        inside=np.all((kelvin>=domain.bbox_min)&(kelvin<=domain.bbox_max),axis=1)&(den>0)
    for i,s in enumerate(sources):
        edge=None
        if domain.name=="triangle":
            x,y=s-domain.bbox_min
            edge="leg" if min(x,y)<=(domain.L[0]-x-y)/math.sqrt(2) else "hyp"
        result.append(dict(src_id=i,x=float(s[0]),y=float(s[1]),dist_bdry=float(distance[i]),
            cell_r1=int(cells[i,0]),cell_r2=int(cells[i,1]),theta1=float(theta[i,0]),
            theta2=float(theta[i,1]),dist_to_face=float(face[i]),
            kelvin_inside=bool(inside[i]) if domain.name=="circle" else None,nearest_edge=edge,
            theta_center_distance=float(np.linalg.norm(theta[i]-.5))))
    return result


def batch_tsvd(matrix,rhs,tolerance=1e-12):
    U,s,Vh=torch.linalg.svd(matrix,full_matrices=False)
    keep=s>tolerance*s[:,:1]
    inv=torch.where(keep,1/s.clamp_min(torch.finfo(s.dtype).tiny),0)
    coefficient=Vh.transpose(-1,-2)@((U.transpose(-1,-2)@rhs)*inv[:,:,None])
    return coefficient,keep.sum(1)


def single_source_fits(B,y,Q,include_S2=True):
    """The original two-RHS cell solve, with one independent a0 per source."""
    h=torch.ones_like(y)
    rhs=torch.stack([y,h],dim=-1)
    C=torch.einsum("bn,sbm->snm",Q,B)
    d=torch.einsum("bn,sbk->snk",Q,rhs)
    a,rank1=batch_tsvd(C,d)
    remainder=B@a-rhs
    gram=remainder.transpose(-1,-2)@remainder
    a0=gram[:,0,1]/gram[:,1,1].clamp_min(1e-300)
    alpha1=torch.cat([a0[:,None],a[:,:,0]-a0[:,None]*a[:,:,1]],dim=1)
    alpha2=rank2=None
    if include_S2:
        A=torch.cat([h[:,:,None],B],dim=2)
        scale=torch.linalg.vector_norm(A,dim=1)
        scaled=A/scale[:,None].clamp_min(1e-300)
        a2,rank2=batch_tsvd(scaled,y[:,:,None])
        alpha2=a2[:,:,0]/scale.clamp_min(1e-300)
    return alpha1,rank1,alpha2,rank2


def corrector_predictions(ns,domain,q,K,cell,sources,target,coefficients):
    """Evaluate every requested coefficient vector on the same target/image basis."""
    images=ns["partitioned_cell_images_hat_batch"](domain.normalize(sources),q,K,cell,domain=domain)[0]
    outputs=torch.empty((len(sources),len(target),coefficients.shape[-1]),device=images.device,dtype=torch.float64)
    for begin in range(0,len(target),512):
        physical=torch.as_tensor(domain.normalize(target[begin:begin+512]),device=images.device,dtype=torch.float64)
        radius=torch.linalg.vector_norm((physical[None,:,None]-images[:,None])*images.new_tensor(domain.L),dim=-1)
        basis=ns["phi_laplace_torch"](radius)
        outputs[:,begin:begin+len(physical)]=basis@coefficients[:,1:]+coefficients[:,:1]
    return outputs.cpu().numpy()


def metrics(predicted,corrector_reference,green_reference,target,sources,mask_radius):
    difference=predicted-corrector_reference[:,:,None]
    den=np.linalg.norm(corrector_reference,axis=1)
    far=np.linalg.norm(target[None]-sources[:,None],axis=-1)>mask_radius
    green_den=np.linalg.norm(np.where(far,green_reference,0),axis=1)
    if np.any(den<=0) or np.any(green_den<=0):
        raise FloatingPointError("Undefined Green/corrector relative error denominator")
    return (np.linalg.norm(difference,axis=1)/den[:,None],
            np.linalg.norm(np.where(far[:,:,None],difference,0),axis=1)/green_den[:,None])


def check_stop(directory):
    if (Path(directory)/"STOP_E1").exists():
        progress(directory,"paused",status="checkpoint_saved")
        raise PauseRequested()


class PauseRequested(Exception):
    pass


@torch.inference_mode()
def point_comparison(directory,ns,model,stage,M,count,include_S2):
    root=Path(directory)
    domain,q,K=model.domain,model.q,model.K
    label=f"{stage}_{domain.name}_q{q}K{K}_M{M}_n{count}"
    final_path=root/"scores"/f"{label}.json"
    if final_path.exists():
        return read(final_path)
    sources=test_sources(root,domain.name,count)
    target,Cref,Gref=reference(root,ns,domain,M,sources)
    meta=source_metadata(domain,sources,q)
    cells=np.array([[r["cell_r1"],r["cell_r2"]] for r in meta])
    ids=cells[:,1]*q+cells[:,0]
    boundary=domain.sample_boundary(2000)[0]
    Q=ns["box_trace_arnoldi_basis"](domain,boundary,ns["count_images_qK"](q,K,domain=domain))["Q"]
    chunk_dir=root/"chunks"/label
    chunk_dir.mkdir(parents=True,exist_ok=True)
    fit_dir=root/"source_fits"/f"{domain.name}_q{q}K{K}"
    fit_dir.mkdir(exist_ok=True)
    rows=[]
    for bid in np.unique(ids):
        selected=np.flatnonzero(ids==bid)
        cell=np.array([bid%q,bid//q])
        for start in range(0,len(selected),4):
            index=selected[start:start+4]
            tag="_".join(map(str,index))
            destination=chunk_dir/f"{tag}.json"
            if destination.exists():
                rows.extend(read(destination))
                continue
            check_stop(root)
            B,y=ns["build_cell_basis_rhs_torch"](sources[index],boundary,domain,q,K,cell)
            B=B.reshape(len(index),len(boundary),-1)
            y=y.reshape(len(index),len(boundary))
            coefficients1=[]
            coefficients2=[]
            rank1=[]
            rank2=[]
            cached=all((fit_dir/f"source_{i}.npz").exists() for i in index)
            if cached:
                for i in index:
                    with np.load(fit_dir/f"source_{i}.npz") as data:
                        if not np.array_equal(data["source"],sources[i]):
                            raise RuntimeError("Single-source fit cache source mismatch")
                        coefficients1.append(data["S1"]);rank1.append(int(data["rank_S1"]))
                        if include_S2:
                            if "S2" not in data: cached=False;break
                            coefficients2.append(data["S2"]);rank2.append(int(data["rank_S2"]))
            if cached:
                a1=torch.as_tensor(np.stack(coefficients1),device=B.device)
                a2=torch.as_tensor(np.stack(coefficients2),device=B.device) if include_S2 else None
                r1=np.array(rank1);r2=np.array(rank2) if include_S2 else None
            else:
                a1,r1_gpu,a2,r2_gpu=single_source_fits(B,y,Q,include_S2)
                r1=r1_gpu.cpu().numpy()
                r2=r2_gpu.cpu().numpy() if include_S2 else None
                for j,i in enumerate(index):
                    data=dict(source=sources[i],S1=a1[j].cpu().numpy(),rank_S1=r1[j])
                    if include_S2: data.update(S2=a2[j].cpu().numpy(),rank_S2=r2[j])
                    np.savez_compressed(fit_dir/f"source_{i}.npz",**data)
            shared=torch.cat([model.a0.reshape(1),model.image_alpha_for_cell(*cell)]).expand(len(index),-1)
            coefficients=torch.stack([shared,a1,a2] if include_S2 else [shared,a1],dim=-1)
            A=torch.cat([torch.ones_like(y)[:,:,None],B],dim=2)
            error=A@coefficients-y[:,:,None]
            residual=(torch.linalg.vector_norm(error,dim=1)/torch.linalg.vector_norm(y,dim=1)[:,None]).cpu().numpy()
            predicted=corrector_predictions(ns,domain,q,K,cell,sources[index],target,coefficients)
            ecorr,emask=metrics(predicted,Cref[index],Gref[index],target,sources[index],3*500/128)
            current=[]
            for j,i in enumerate(index):
                row=dict(meta[i],Ecorr_shared=float(ecorr[j,0]),Ecorr_S1=float(ecorr[j,1]),
                    Emask_shared=float(emask[j,0]),Emask_S1=float(emask[j,1]),
                    R_shared=float(residual[j,0]),R_S1=float(residual[j,1]),rank_S1=int(r1[j]))
                if include_S2:
                    row.update(Ecorr_S2=float(ecorr[j,2]),Emask_S2=float(emask[j,2]),
                               R_S2=float(residual[j,2]),rank_S2=int(r2[j]))
                current.append(row)
            write(destination,current)
            rows.extend(current)
            progress(root,stage,status="running",domain=domain.name,q=q,K=K,M=M,
                     completed=len(rows),total=count)
            del B,y,A,error,coefficients,predicted,a1,a2
    rows=sorted(rows,key=lambda r:r["src_id"])
    if [r["src_id"] for r in rows] != list(range(count)):
        raise RuntimeError("Missing or duplicated source rows")
    write(final_path,rows)
    table(root/f"{stage}_{'disc' if domain.name=='circle' else domain.name}_q{q}K{K}.csv",rows)
    return rows


def summarize_groups(name,q,K,rows):
    subsets={}
    d=np.array([r["dist_bdry"] for r in rows])
    subsets["far"]=d>=15;subsets["near"]=d<15
    if name=="circle":
        kelvin=np.array([r["kelvin_inside"] for r in rows],bool)
        band=(d>5)&(d<=15)
        subsets["Kelvin_in_(5,15]"]=band&kelvin
        subsets["Kelvin_out_(5,15]"]=band&~kelvin
    if name=="triangle":
        x=np.array([r["x"] for r in rows]);y=np.array([r["y"] for r in rows])
        subsets["within_2_of_leg"]=np.minimum(x,y)<2
        subsets["within_2_of_hyp"]=(500-x-y)/math.sqrt(2)<2
    result=[]
    for label,mask in subsets.items():
        a=np.array([r["Ecorr_shared"] for r in rows])[mask]
        b=np.array([r["Ecorr_S1"] for r in rows])[mask]
        c=np.array([r["Ecorr_S2"] for r in rows])[mask]
        if len(a):
            med_a,med_b,med_c=map(float,(np.median(a),np.median(b),np.median(c)))
            result.append(dict(Domain=name,q=q,K=K,Group=label,n=len(a),
                Shared_median=med_a,Per_source_S1_median=med_b,Ratio=rounded_ratio(med_a,med_b),
                Shared_p95=float(np.quantile(a,.95)),Per_source_S1_p95=float(np.quantile(b,.95)),
                Per_source_S2_median=med_c,Per_source_S2_p95=float(np.quantile(c,.95)),
                S1_over_S2_ratio=rounded_ratio(med_b,med_c),indicative=bool(len(a)<20)))
        else:
            result.append(dict(Domain=name,q=q,K=K,Group=label,n=0,Shared_median=None,
                Per_source_S1_median=None,Ratio=None,Shared_p95=None,Per_source_S1_p95=None,
                Per_source_S2_median=None,Per_source_S2_p95=None,S1_over_S2_ratio=None,indicative=True))
    return result


def model_from_data(ns,domain,q,K,data):
    return ns["LGNNModel2D"](ns["DOMAINS"][domain],q,K,data["alpha"].to(ns["DEVICE"]),
                             use_a0=True,alpha_mode="cellwise")


def available_model(directory,ns,domain,q,K):
    root=Path(directory)
    path=root/"inputs/models"/f"{domain}_q{q}_K{K}.pt"
    if not path.exists():
        path=root/"models"/f"{domain}_q{q}K{K}_repeat0.pt"
    data=torch.load(path,map_location="cpu",weights_only=False)
    if "mfs" not in str(data["metadata"].get("solver_backend","")).lower():
        raise RuntimeError(f"Archived model is not the requested MFS-SVD solver: {path}")
    return model_from_data(ns,domain,q,K,data),dict(file=str(path),sha256=digest(path),
                                                 origin="accepted" if "inputs" in path.parts else "new_q_sweep")


@torch.inference_mode()
def cold_worker(directory,domain_name,q,K,repeat,destination):
    root=Path(directory);ns=scope(root);domain=ns["DOMAINS"][domain_name]
    torch.empty(1,device=ns["DEVICE"]);torch.cuda.synchronize()
    ns["_BOX_TRACE_BASIS_CACHE"].clear()
    capture=[];original=ns["_box_cell_projected_solve"]
    def cell(*args,**kwargs):
        value=original(*args,**kwargs)
        capture.append(int(value[1]))
        if len(capture)%25==0:
            progress(root,"E1b_cold",status="running",domain=domain_name,q=q,K=K,
                     repeat=repeat,cells=len(capture))
        return value
    ns["_box_cell_projected_solve"]=cell
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t0=time.perf_counter()
    trained=ns["train_lgnn_cellwise_gpu"](domain,q=q,K=K,n_sources=1024,n_boundary=2000,
        seed=ns["SEED"],sources_per_cell=max(16,math.ceil(1024/q**2)),
        val_sources_per_cell=max(4,math.ceil(256/q**2)),rcond=1e-12)
    torch.cuda.synchronize();fit_s=time.perf_counter()-t0
    import paper1_cp4_kernels as kernels
    t0=time.perf_counter()
    plan=kernels.cached_fft_plan(ns,trained["model"],domain,256,sample_limit=8)
    torch.cuda.synchronize();plan_s=time.perf_counter()-t0
    record=dict(protocol=PROTOCOL,domain=domain_name,q=q,K=K,repeat=repeat,pid=os.getpid(),
        fit_s=fit_s,plan_s=plan_s,A_s=fit_s+plan_s,solver_backend=trained["solver_backend"],
        retained_ranks=capture,training_sources=trained["actual_Ns"],
        heldout_sources=trained["actual_val_sources"],peak_memory_bytes=torch.cuda.max_memory_allocated(),
        worker_sha256=digest(HERE/"e1_plateau.py"),timing_origin="new_independent_cold_process")
    modelpath=root/"models"/f"{domain_name}_q{q}K{K}_repeat{repeat}.pt"
    torch.save(dict(alpha=trained["alpha"].cpu(),metadata=record),modelpath)
    record["model_file"]=str(modelpath)
    write(destination,record)


def cost_records(directory,name,q,K):
    root=Path(directory);cfg=read(root/"config.json");records=[]
    for repeat in range(3):
        dest=root/"cold"/f"{name}_q{q}K{K}_r{repeat}.json"
        if not dest.exists():
            prior=Path(cfg["accepted_E0"])/"cold"/f"{name}_q{q}K{K}_factor1_r{repeat}.json"
            if (name,q,K) in (("circle",16,3),("triangle",16,5)) and prior.exists():
                record=read(prior)
                record.update(timing_origin="accepted_E0_baseline",origin_file=str(prior))
                write(dest,record)
            else:
                check_stop(root)
                E0.require_clear_host(root,filename="host_preflight.json")
                progress(root,"E1b_cold",status="running",domain=name,q=q,K=K,repeat=repeat)
                command=[sys.executable,"-X","utf8",str(HERE/"e1_plateau.py"),"cold",
                         "--directory",str(root),"--domain",name,"--q",str(q),"--K",str(K),
                         "--repeat",str(repeat),"--destination",str(dest)]
                with dest.with_suffix(".log").open("w",encoding="utf-8") as log:
                    subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
                try:
                    E0.require_clear_host(root,filename="host_preflight.json")
                except RuntimeError:
                    dest.replace(root/"diagnostics"/f"{dest.stem}_interfered_{time.time_ns()}.json")
                    raise
        records.append(read(dest))
    if len({r["pid"] for r in records})!=3:
        raise RuntimeError("Cold timings must come from three independent processes")
    return records


@torch.inference_mode()
def score_sweep(directory,ns,model,costs,origin):
    root=Path(directory);name,q,K=model.domain.name,model.q,model.K
    tag=f"E1b_{name}_q{q}K{K}"
    path=root/"scores"/f"{tag}_summary.json"
    if path.exists():
        return read(path)
    boundary=model.domain.sample_boundary(2000)[0]
    n_img=ns["count_images_qK"](q,K,domain=model.domain)
    trace=ns["box_trace_arnoldi_basis"](model.domain,boundary,n_img)
    tr,ho=E0.source_sets(ns,model.domain,q)
    trrows,trstat=E0.residuals(ns,model,tr,boundary,trace["Q"])
    horows,hostat=E0.residuals(ns,model,ho,boundary,trace["Q"])
    table(root/"scores"/f"{tag}_training.csv",trrows)
    table(root/"scores"/f"{tag}_heldout.csv",horows)
    parameters=read(root/"inputs/loads"/f"loads_{name}.json")
    if parameters["seed"]!=20260924 or parameters["count"]!=50:
        raise RuntimeError("Unmatched distributed test dataset")
    fields=ns["_evaluate_mms_family"](model.domain,256,{k:np.asarray(v) for k,v in parameters["parameters"].items()},
                                      output_dtype=np.float64)
    import paper1_cp4_kernels as kernels
    plan=kernels.cached_fft_plan(ns,model,model.domain,256,sample_limit=8)
    pred=ns["apply_merged_image_fft_batch"](model,model.domain,fields["f"].to(ns["DEVICE"]),plan).cpu().numpy()
    exact=fields["u"].numpy();mask=np.asarray(fields["mask"],bool)
    errors=np.linalg.norm((pred-exact)[:,mask],axis=1)/np.linalg.norm(exact[:,mask],axis=1)
    table(root/f"{tag}_loads.csv",[dict(load_id=i,rel_l2_error=float(e)) for i,e in enumerate(errors)])
    del fields,plan,pred,exact
    E0.cp.release()
    points=point_comparison(root,ns,model,"E1b",256,200,False)
    far=[r for r in points if r["dist_bdry"]>=15]
    shared=float(np.median([r["Ecorr_shared"] for r in far]))
    single=float(np.median([r["Ecorr_S1"] for r in far]))
    result=dict(Domain=name,q=q,K=K,N_qK=n_img,n_cell=len(np.unique(ns["source_cell_indices"](model.domain,tr,q),axis=0)),
        n_Q=int(trace["Q"].shape[1]),polynomial_order=int(trace["order"]),R_ho=hostat["raw"],
        R_tr_raw=trstat["raw"],R_tr_compressed=trstat["compressed"],E=float(errors.mean()),
        Corr_median_far_shared=shared,Corr_median_far_per_source=single,Ratio=rounded_ratio(shared,single),
        A_s=float(np.median([r["A_s"] for r in costs])),point_samples=200,far_samples=len(far),
        model_origin=origin["origin"],model_sha256=origin["sha256"],timing_origin=costs[0]["timing_origin"])
    write(path,result)
    return result


def finish(directory,groups,sweep,models):
    root=Path(directory)
    table(root/"T1.csv",groups);table(root/"T2.csv",sweep)
    write(root/"T1_full_precision.json",groups)
    write(root/"T2_full_precision.json",sweep)
    order=[]
    for name in ("circle","triangle","square"):
        rows=[r for r in sweep if r["Domain"]==name]
        rankR=np.argsort([r["R_ho"] for r in rows]).tolist()
        rankE=np.argsort([r["E"] for r in rows]).tolist()
        order.append(dict(domain=name,q=[r["q"] for r in rows],R_ho_order=rankR,E_order=rankE,
                          identical_order=rankR==rankE))
    write(root/"E1_E2b_residual_order_check.json",order)
    write(root/"E1_FINAL_SUMMARY.json",dict(protocol=PROTOCOL,recorded_utc=datetime.now(timezone.utc).isoformat(),
        configuration=read(root/"config.json"),hardware=read(root/"environment.json"),groups=groups,
        q_sweep=sweep,model_provenance=models,accepted_models_replaced=False,
        E1a_cases=4,E1a_sources_per_case=1000,E1b_cases=15,E1b_sources_per_case=200,
        slope_policy="The requester will fit the q=4,8,16 slope; no causal category assigned automatically.",
        next_stage="E3 mixed triangle; not started by this E1 worker",
        source_sha256=digest(HERE/"e1_plateau.py")))
    note=["# E1 results", "", "The accepted main-table models were retained. Only per-source fits and the q-sweep were computed.",
          "E1a: four models and 1000 identical physical sources each. E1b: fifteen q configurations, 200 common sources and fifty distributed loads each.",
          "S1 retains the original cellwise two-RHS projection/SVD plus raw scalar-constant elimination, independently per source.",
          "S2 is uncompressed column-normalized least squares. Its difference from S1 also includes scaling and constant treatment, so it is not a compression-only ablation.",
          "Point errors for polygon domains are discrepancies against the frozen 1024-term series convention.",
          "T1/T2 ratios divide the two medians after rounding each to two significant digits. Full source data remain in JSON.",
          "T2 uses exactly the same first 200 sources for shared and per-source medians at M256.",
          "The q=4,8,16 slope is left to the requester as specified. No test error selected weights, basis sizes, or models.",
          "The residual ordering check is saved for E2b. A predictive-plateau claim must not be made if its ordering disagrees.",
          "E3/E2/E4/E5 are not launched by this worker."]
    (root/"E1_REPORT_EN.md").write_text("\n".join(note)+"\n",encoding="utf-8")
    progress(root,"E1_complete",status="ready_for_E3",E1a_sources=4000,q_configurations=15,
             accepted_models_replaced=False)


def run(directory):
    root=Path(directory)
    verify_kernel(root,install=True)
    E0.require_clear_host(root,filename="host_preflight.json")
    E0.verify_inputs(root)
    lock=root/"worker.lock"
    import psutil
    if lock.exists() and psutil.pid_exists(read(lock)["pid"]):
        raise RuntimeError("An E1 worker is already running")
    write(lock,dict(pid=os.getpid(),created=psutil.Process().create_time()))
    groups=[];origins=[]
    try:
        ns=scope(root)
        write(root/"environment.json",dict(python=sys.version,numpy=np.__version__,torch=torch.__version__,
              gpu=torch.cuda.get_device_name(),precision="float64",cpu_threads=8,tf32=False))
        for name,q,K in MAIN:
            model,origin=available_model(root,ns,name,q,K)
            origins.append(dict(domain=name,q=q,K=K,**origin))
            rows=point_comparison(root,ns,model,"E1a",128,1000,True)
            groups.extend(summarize_groups(name,q,K,rows))
            table(root/"T1.csv",groups)
            del model
        del ns
        release()
        sweep=[]
        for name,q,K in SWEEP:
            costs=cost_records(root,name,q,K)
            ns=scope(root)
            model,origin=available_model(root,ns,name,q,K)
            sweep.append(score_sweep(root,ns,model,costs,origin))
            table(root/"T2.csv",sweep)
            del ns,model
            release()
        finish(root,groups,sweep,origins)
        E0.verify_inputs(root)
    except PauseRequested:
        return
    except Exception as error:
        write(root/"failure.json",dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
        progress(root,"failed",status="stopped",error=str(error))
        raise
    finally:
        lock.unlink(missing_ok=True)


def launch(directory):
    root=Path(directory)
    if (root/"E1_FINAL_SUMMARY.json").exists():
        return dict(status="already_complete",directory=str(root))
    verify_kernel(root,install=True)
    E0.require_clear_host(root,filename="host_preflight.json")
    import psutil
    path=root/"launch.json"
    if path.exists():
        old=read(path)
        try:
            p=psutil.Process(old["pid"])
            if abs(p.create_time()-old["created"])<1 and p.is_running():
                raise RuntimeError(f"E1 is already running: {p.pid}")
        except psutil.NoSuchProcess:
            pass
    with (root/"logs/E1.log").open("a",encoding="utf-8") as log:
        p=subprocess.Popen([sys.executable,"-u","-X","utf8",str(HERE/"e1_plateau.py"),"run",
                            "--directory",str(root)],stdout=log,stderr=subprocess.STDOUT,
                           creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    record=dict(pid=p.pid,created=psutil.Process(p.pid).create_time(),directory=str(root),log=str(root/"logs/E1.log"))
    for source in HERE.glob("*.py"):
        shutil.copy2(source,root/"code"/source.name)
    write(path,record)
    return record


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","check","run","cold","launch","status"))
    parser.add_argument("--directory")
    parser.add_argument("--domain")
    parser.add_argument("--q",type=int)
    parser.add_argument("--K",type=int)
    parser.add_argument("--repeat",type=int)
    parser.add_argument("--destination")
    a=parser.parse_args()
    root=Path(a.directory) if a.directory else (prepare() if a.action=="prepare" else Path(read(HERE/"latest_e1.json")["directory"]))
    if a.action=="prepare":print(root)
    elif a.action=="check":E0.check_host(root,filename="host_preflight.json")
    elif a.action=="run":run(root)
    elif a.action=="cold":cold_worker(root,a.domain,a.q,a.K,a.repeat,a.destination)
    elif a.action=="launch":print(json.dumps(launch(root),indent=2))
    elif a.action=="status":print(json.dumps(read(root/"progress.json"),indent=2))


if __name__=="__main__":
    main()
