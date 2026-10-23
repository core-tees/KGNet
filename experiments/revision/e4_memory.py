"""E4: unchanged frozen 3D implementation, actual memory and cold costs."""
from __future__ import annotations
import argparse
import ast
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
import e1_plateau as E

GRIDS=((50,50,25),(100,100,50))


def dimensions(grid,K=2,mixed=False):
    nx,ny,nz=grid
    px,py=2*(1+K)*nx,2*(1+K)*ny
    pz=max(2*(1+K)*nz,(4 if mixed else 2)*nz)
    complex_bytes=pz*py*(px//2+1)*16
    return dict(padded_xyz=[px,py,pz],padded_points=px*py*pz,
        rfft_bytes=complex_bytes,scatter_entries=124*nx*ny*nz,
        hypothetical_cached_scatter_bytes=124*nx*ny*nz*16,
        original_peak_estimate_bytes=4*(px*py*pz*8)+4*complex_bytes)


def load(root):
    ns=E.E0.scope(root)
    source=(Path(root)/"inputs/section46_frozen.py").read_text(encoding="utf-8")
    tree=ast.parse(source)
    keep=[]
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name.startswith("_s46_"):
            keep.append(node)
        elif isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id.startswith("SECTION46_") for t in node.targets):
            keep.append(node)
    exec(compile(ast.fix_missing_locations(ast.Module(body=keep,type_ignores=[])),"E4_frozen_section46","exec"),ns)
    if ns["SECTION46_Q"]!=1 or ns["SECTION46_K"]!=2:raise RuntimeError("Unexpected frozen 3D parameters")
    return ns


@torch.inference_mode()
def worker(root,mode,grid,repeat,destination):
    root=Path(root);grid=tuple(grid);ns=load(root)
    device=ns["DEVICE"];lengths=ns["SECTION46_LENGTHS"]
    torch.empty(1,device=device);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    begin=time.perf_counter();partial_fit=None
    base=dict(mode=mode,grid=list(grid),q=1,K=2,N_qK=124,repeat=repeat,pid=os.getpid(),
              dimensions=dimensions(grid,mixed=mode=="mixed"),scatter_map_cached=False,
              gpu=torch.cuda.get_device_name(),precision="float64",tf32=False,
              source_sha256=E.digest(root/"inputs/section46_frozen.py"))
    try:
        model=ns["_s46_fit_green"](mode,lengths,source_shape=ns["SECTION46_SOURCE_SHAPE"],
                                  face_side=ns["SECTION46_FACE_SIDE"])
        torch.cuda.synchronize();partial_fit=time.perf_counter()-begin
        plan=ns["_s46_build_volume_plan"](model,lengths,grid,z_padding_factor=4 if mode=="mixed" else 2)
        torch.cuda.synchronize();A=time.perf_counter()-begin
        peak_offline=torch.cuda.max_memory_allocated()
        actual=list(reversed(plan["padded_shape"]))
        if actual!=base["dimensions"]["padded_xyz"]:raise RuntimeError("Actual padding differs from audited formula")
        persistent=sum(v.numel()*v.element_size() for v in plan.values() if isinstance(v,torch.Tensor))
        result=dict(**base,status="ok",A_s=A,fit_s=partial_fit,plan_s=A-partial_fit,
                    peak_GPU_bytes=peak_offline,persistent_bytes=persistent,actual_padded_xyz=actual,
                    internal_fit_residual=model["epsilon_T"],heldout_fit_residual=model["validation_epsilon_T"])
        if repeat==0:
            _,_,_,xx,yy,zz=ns["_s46_cell_grid"](lengths,grid)
            if mode=="mixed":
                rhs=torch.full_like(xx,float(ns["SECTION46_BODY_FORCE"]))
                exact=ns["_s46_case1_exact_reference"](grid,lengths,ns["SECTION46_BODY_FORCE"],ns["SECTION46_TOP_FLUX"])
            else:exact,rhs=ns["_s46_mms_exact_rhs"](xx,yy,zz,lengths)
            source=rhs.cpu();reference=exact.cpu()
            del xx,yy,zz,rhs,exact
            def predict():
                incoming=source.to(device=device,dtype=torch.float64)
                output=ns["_s46_apply_volume_plan"](plan,incoming)[0]
                if mode=="mixed":output=output+ns["_s46_top_flux_field"](model,lengths,grid,ns["SECTION46_TOP_FLUX"])
                return output.cpu()
            torch.cuda.synchronize();first=time.perf_counter();prediction=predict();torch.cuda.synchronize()
            first=time.perf_counter()-first
            error=float(torch.linalg.vector_norm(prediction-reference)/torch.linalg.vector_norm(reference))
            for _ in range(3):predict()
            torch.cuda.synchronize();peak_including_warmup=torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            times=[]
            for _ in range(20):
                torch.cuda.synchronize();tick=time.perf_counter();prediction=predict();torch.cuda.synchronize()
                times.append(time.perf_counter()-tick)
            result.update(b_s=float(np.median(times)),online_repeats_s=times,E=error,
                peak_GPU_bytes=max(peak_offline,peak_including_warmup,torch.cuda.max_memory_allocated()),
                first_apply_s=first,A_plus_first_apply_s=A+first,warmups=3,batch_size=1,
                b_scope="Host RHS transfer, unchanged volume scatter/FFT, mixed top-flux scatter/kernel/FFT, result transfer",
                top_flux_kernel_cached=False,first_apply_excluded_from_reported_A_and_b=True)
        E.write(destination,result)
    except (MemoryError,torch.OutOfMemoryError) as error:
        torch.cuda.synchronize()
        E.write(destination,dict(**base,status="CUDA_OOM" if isinstance(error,torch.OutOfMemoryError) else "memory_guard_rejected",
            A_s=None,b_s=None,E=None,partial_fit_s=partial_fit,elapsed_before_failure_s=time.perf_counter()-begin,
            peak_GPU_bytes=torch.cuda.max_memory_allocated(),failure=str(error),
            allocation_attempted=isinstance(error,torch.OutOfMemoryError),parameters_or_grid_reduced=False))


def run(root):
    from e2_profile import stop
    root=Path(root);out=root/"E4"
    if (out/"E4_FINAL_SUMMARY.json").exists():return
    if not (root/"E2/E2_FINAL_SUMMARY.json").exists():raise RuntimeError("Complete E2 before E4")
    rows=[];all_records=[]
    for grid in GRIDS:
        for mode in ("dirichlet","mixed"):
            records=[]
            for repeat in range(3):
                stop(root)
                path=out/"cold"/f"{mode}_{'x'.join(map(str,grid))}_r{repeat}.json"
                if not path.exists():
                    E.E0.require_clear_host(root,filename="host_preflight.json")
                    E.progress(root,"E4_cold",status="running",mode=mode,grid=grid,repeat=repeat)
                    command=[sys.executable,"-u","-X","utf8",str(Path(__file__).resolve()),"worker","--root",str(root),
                        "--mode",mode,"--grid",*[str(n) for n in grid],"--repeat",str(repeat),"--destination",str(path)]
                    with path.with_suffix(".log").open("a",encoding="utf-8") as log:
                        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,
                                       creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                    try:E.E0.require_clear_host(root,filename="host_preflight.json")
                    except RuntimeError:
                        path.replace(out/"diagnostics"/(path.stem+"_interfered.json"));raise
                records.append(E.read(path))
            if len({r["pid"] for r in records})!=3:raise RuntimeError("Cold process independence failed")
            all_records.extend(records)
            success=[r for r in records if r["status"]=="ok"]
            row=dict(case=mode,grid="x".join(map(str,grid)),q=1,K=2,N_qK=124,
                status="ok" if len(success)==3 else ";".join(sorted({r["status"] for r in records})),
                A_s=float(np.median([r["A_s"] for r in success])) if len(success)==3 else None,
                b_per_load_ms=records[0].get("b_s",0)*1000 if records[0].get("b_s") is not None else None,
                peak_GPU_GiB=max(r["peak_GPU_bytes"] for r in records)/2**30,
                scatter_map_cached=False,E=records[0].get("E"),
                padded_xyz="x".join(map(str,records[0]["dimensions"]["padded_xyz"])),
                rfft_array_MiB=records[0]["dimensions"]["rfft_bytes"]/2**20,
                hypothetical_cached_scatter_MiB=records[0]["dimensions"]["hypothetical_cached_scatter_bytes"]/2**20)
            rows.append(row);E.table(out/"T5.csv",rows)
    E.write(out/"E4_FINAL_SUMMARY.json",dict(T5=rows,records=all_records,
        unchanged_qK=True,unchanged_memory_guard=True,no_MOOSE_recomputation=True,
        note="The design's doubled mixed z-padding does not match the frozen code; actual dimensions are reported. Memory-guard rejection is not called an actual allocation OOM."))
    E.progress(root,"E4_complete",status="ready_for_E5")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["worker","run"]);p.add_argument("--root",required=True)
    p.add_argument("--mode");p.add_argument("--grid",nargs=3,type=int);p.add_argument("--repeat",type=int);p.add_argument("--destination")
    a=p.parse_args()
    if a.action=="worker":worker(a.root,a.mode,a.grid,a.repeat,a.destination)
    else:run(a.root)
