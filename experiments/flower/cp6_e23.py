"""CP6 E2/E3: frozen KGNet-V equations, independent cold fits, resumable scoring."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
import psutil
import torch
from threadpoolctl import threadpool_limits

from cp6_driver import ROOT,MATERIALS,prepare_run,read_json,write_json,require_conformance,sha256
from cp6_preflight import require_clear_host

sys.path.insert(0,str(MATERIALS))
import cp6_definitions as D
from cp6_kgnetv import KGNetV,rel_l2,masked_green_error

ROLES=("accurate","cheap")
WARMUPS,REPEATS=3,20


def sync():
    torch.cuda.synchronize()


def progress(directory,phase,**data):
    write_json(Path(directory)/"e23_progress.json",dict(
        status="running",phase=phase,pid=os.getpid(),
        recorded_utc=datetime.now(timezone.utc).isoformat(),**data))


def require_prerequisites(directory):
    directory=Path(directory)
    require_conformance(directory)
    selected=read_json(directory/"g0_selected.json")
    if selected["E_star"]>1e-2 or not read_json(directory/"g0_integration_check.json")["passed"]:
        raise RuntimeError("G0 does not permit proceeding")
    if read_json(directory/"e1_progress.json")["status"]!="complete":
        raise RuntimeError("The complete E1 references are required")
    if read_json(directory/"e4_progress.json")["status"]!="training_complete":
        raise RuntimeError("E4 training must finish before GPU benchmark timings")
    D.BOX=tuple(selected["box_bounds"])
    for sub in ("e23_cases","e23_cold","e23_predictions","timings","logs"):
        (directory/sub).mkdir(exist_ok=True)
    return selected


def case_specs(stage="E2"):
    out=[]
    for role in ROLES:
        for coefficient in D.all_test_coefficients():
            family=coefficient.meta["family"]
            grids=(64,128,256) if coefficient.meta.get("ell")==.1 else (64,128)
            if stage=="E3":
                if family=="H1":
                    grids=(64,128)
                elif role=="accurate" and (family in ("H2","H3") or
                      (family=="H4" and coefficient.meta["seed"]%10==0)):
                    grids=(128,)
                else:
                    continue
            for M in grids:
                out.append((role,coefficient,M))
    return out


def case_key(stage,role,coef,M):
    return f"{stage}_{role}_{coef.name}_M{M}"


def base_row(stage,role,coef,M):
    return dict(stage=stage,configuration=role,field=coef.name,family=coef.meta["family"],
                parameters=json.dumps(coef.meta,sort_keys=True),M=M,
                test_selection=False,precision="float64",rtol=1e-8,restart=50,max_iter=400)


def cold_fit(directory,role,repeat):
    """Repeat only the original G0 fit; never replace coefficients used for scoring."""
    from cp6_flower_runtime import configure,FlowerAdapter,cleanup
    cpu_limit=threadpool_limits(limits=8)
    selected=require_prerequisites(directory)
    spec=selected[role]["spec"]
    output=directory/"e23_cold"/f"{role}_repeat{repeat}.json"
    if output.exists():
        return read_json(output)
    ns,domain=configure(spec)
    original=ns["_box_cell_projected_solve"]
    cells=[0]
    def monitored(*args,**kwargs):
        result=original(*args,**kwargs)
        cells[0]+=1
        if cells[0]==1 or cells[0]%10==0:
            progress(directory,"cold_offline_fit",role=role,repeat=repeat,source_cells=cells[0])
            print(f"[E2/3 cold] {role}, repeat={repeat}, source_cells={cells[0]}",flush=True)
        return result
    ns["_box_cell_projected_solve"]=monitored
    sync();start=time.perf_counter()
    try:
        trained=ns["train_lgnn_cellwise_gpu"](
            domain,q=int(spec["q"]),K=int(spec["K"]),n_sources=1024,n_boundary=2000,seed=2026,
            sources_per_cell=max(16,math.ceil(1024/spec["q"]**2)),
            val_sources_per_cell=max(4,math.ceil(256/spec["q"]**2)),rcond=1e-12)
    finally:
        ns["_box_cell_projected_solve"]=original
    sync();fit_s=time.perf_counter()-start
    checkpoint=directory/"models"/(selected[role]["case_id"]+".pt")
    stored=torch.load(checkpoint,map_location="cpu",weights_only=False)
    alpha=trained["model"].alpha.detach().cpu().numpy()
    old=np.asarray(stored["alpha"])
    coefficient_relative_difference=float(np.linalg.norm(alpha-old)/max(np.linalg.norm(old),1e-300))
    plans={}
    for M in (64,128,256):
        sync();start=time.perf_counter()
        adapter=FlowerAdapter(trained["model"],domain,M)
        sync()
        plans[str(M)]=dict(plan_s=time.perf_counter()-start,
                           persistent_bytes=int(adapter.plan["estimated_persistent_bytes"]),
                           extended_grid=int(adapter.plan["pad"]),n_receivers=len(adapter.X))
        del adapter
        gc.collect();torch.cuda.empty_cache()
    record=dict(configuration=role,repeat=repeat,spec=spec,pid=os.getpid(),
                process_creation=psutil.Process().create_time(),fit_s=fit_s,plans=plans,
                coefficient_relative_difference=coefficient_relative_difference,
                scoring_coefficients_replaced=False,original_model_sha256=sha256(checkpoint),
                cold_fit_scope="Original sampling, GPU MFS-SVD/Arnoldi, validation; no import/process-launch time",
                recorded_utc=datetime.now(timezone.utc).isoformat())
    write_json(output,record)
    cleanup()
    return record


def offline_cost(directory,role,M):
    records=[read_json(directory/"e23_cold"/f"{role}_repeat{i}.json") for i in range(3)]
    fits=np.array([r["fit_s"] for r in records])
    plans=np.array([r["plans"][str(M)]["plan_s"] for r in records])
    shared_plans=np.array([sum(p['plan_s'] for p in r['plans'].values()) for r in records])
    np.save(directory/"timings"/f"E23_A_{role}_M{M}.npy",fits+shared_plans)
    return dict(A=float(np.median(fits+shared_plans)),A_fit_median_s=float(np.median(fits)),
                A_plan_median_s=float(np.median(shared_plans)),A_grid_plan_median_s=float(np.median(plans)),
                A_cold_repeats=3,
                A_scope="One Laplace fit plus preparation of all three evaluation grids, once per configuration; do not sum A across fields/grids")


def timed_host_batches(fn,directory,key,batch_size):
    """Each call includes host input -> all iterations -> completed host outputs."""
    def invoke():
        answer=fn()
        host=tuple(t.detach().cpu().numpy() for t in answer)
        return host
    for _ in range(WARMUPS):
        invoke()
    samples=[]
    peak_base=int(torch.cuda.memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    for i in range(REPEATS):
        sync();start=time.perf_counter()
        invoke()
        sync();samples.append(time.perf_counter()-start)
    raw=np.asarray(samples)
    np.save(directory/"timings"/(key+"_batch_s.npy"),raw)
    per=raw/batch_size
    return dict(b=float(np.median(per)),b_q25=float(np.quantile(per,.25)),
                b_q75=float(np.quantile(per,.75)),timing_batch_size=batch_size,
                warmups=WARMUPS,timing_repeats=REPEATS,
                peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
                baseline_allocated_bytes=peak_base,peak_reserved_bytes=int(torch.cuda.max_memory_reserved()),
                timing_scope="host-to-host, includes source/Green evaluation and all GMRES work; excludes scoring/reference/I/O",
                timing_raw_file=f"timings/{key}_batch_s.npy")


def resolution_limits(directory,coef,M):
    table=pd.read_csv(directory/"e1_reference_resolution.csv")
    row=table[(table.field==coef.name)&(table.M_eval==M)]
    if row.empty:
        return dict(load=np.nan,corrector=np.nan,masked=np.nan,status="not_measured_for_this_field")
    r=row.iloc[0]
    return dict(load=float(r.max_relative_load_difference),
                corrector=float(r.max_relative_corrector_difference),masked=np.nan,
                status="measured_on_this_field")


def reported_value(value,resolution):
    censored=bool(np.isfinite(resolution) and value<2*resolution)
    return (np.nan if censored else float(value)),censored


def masked_errors(pred,ref,X,xi,coef):
    sx=coef.s(X)
    return np.array([masked_green_error(a,b,X,p,sx,float(coef.s(p[None])[0]))
                     for a,b,p in zip(pred,ref,xi)])


def iteration_summary(iterations,residuals):
    converged=(iterations>=0)&np.isfinite(residuals)&(residuals<=1e-8)
    valid=iterations[iterations>=0]
    return dict(status="ok" if converged.all() else "nonconverged",
                gmres_iterations_median=float(np.median(valid)) if len(valid) else np.nan,
                gmres_iterations_max=int(valid.max()) if len(valid) else -1,
                gmres_final_residual_max=float(np.max(residuals)),
                gmres_converged=int(converged.sum()),gmres_queries=len(iterations))


def error_summary(values,resolution,prefix=""):
    out={}
    for label,fn in (("median",np.median),("p95",lambda v:np.quantile(v,.95)),
                     ("mean",np.mean),("max",np.max)):
        value=float(fn(values))
        shown,censored=reported_value(value,resolution)
        out[prefix+label]=shown
        out[prefix+label+"_raw"]=value
        out[prefix+label+"_below_reference_resolution"]=censored
    return out


def make_adapter(directory,role,M):
    from cp6_g0 import load_model
    from cp6_flower_runtime import FlowerAdapter
    selected=read_json(directory/"g0_selected.json")
    ns,domain,model,stored=load_model(directory,selected[role]["spec"])
    adapter=FlowerAdapter(model,domain,M)
    solver=KGNetV(M,adapter.S0_apply,adapter.corrector0,device=adapter.device,dtype=torch.float64,
                  rtol=1e-8,restart=50,max_iter=400)
    return adapter,solver,selected[role]["spec"]


def coefficient_summary(coef,X):
    a=coef.a(X);q=coef.q(X)
    return dict(contrast=float(a.max()/a.min()),a_min=float(a.min()),a_max=float(a.max()),
                q_inf_over_lambda1=float(np.abs(q).max()/D.LAMBDA1))


def setup_coefficient(solver,coef):
    sync();start=time.perf_counter()
    solver.set_coefficient(coef)
    sync()
    return time.perf_counter()-start


def run_load_case(directory,role,coef,M,adapter,solver,spec):
    key=case_key("E2",role,coef,M)
    path=directory/"e1_references"/f"{coef.name}_M{M}_reference.npz"
    with np.load(path) as data:
        X,reference,jcp_ref=data["receivers"],data["loads"],data["jcp_load"]
    if not np.array_equal(X,solver.X):
        raise ValueError("Reference receivers differ from KGNet-V receivers")
    nloads=10 if coef.meta["family"]=="H4" else 50
    F=np.stack([D.eval_load(L,X) for L in D.test_loads()[:nloads]])
    Fjcp=D.jcp_load(X)[None]
    setup_s=setup_coefficient(solver,coef)
    prediction,it,rr=solver.solve_loads(F)
    pred=prediction.cpu().numpy();it=it.cpu().numpy();rr=rr.cpu().numpy()
    jcp,jit,jrr=solver.solve_loads(Fjcp)
    jcp,jit,jrr=[v.cpu().numpy() for v in (jcp,jit,jrr)]
    error=rel_l2(pred,reference[:nloads]);jcp_error=float(rel_l2(jcp[0],jcp_ref))
    res=resolution_limits(directory,coef,M)
    row=base_row("E2",role,coef,M)
    row.update(spec,**coefficient_summary(coef,X),**offline_cost(directory,role,M),
               a_coef=setup_s,load_samples=nloads,n_receivers=len(X),reference_resolution=res["load"],
               reference_resolution_status=res["status"],**iteration_summary(np.r_[it,jit],np.r_[rr,jrr]))
    for name,value in (("E_mean",error.mean()),("E_median",np.median(error)),
                       ("E_max",error.max()),("E_jcp_load",jcp_error)):
        row[name],row[name+"_below_reference_resolution"]=reported_value(value,res["load"])
        row[name+"_raw"]=float(value)
    perload=[]
    for i,e in enumerate(error):
        value,censored=reported_value(e,res["load"])
        perload.append(dict(configuration=role,field=coef.name,family=coef.meta["family"],M=M,
            load_id=i,err_raw=float(e),err=value,below_reference_resolution=censored,
            iterations=int(it[i]),final_residual=float(rr[i])))
    timing=timed_host_batches(lambda:solver.solve_loads(F),directory,key,nloads)
    row.update(timing)
    np.savez_compressed(directory/"e23_predictions"/(key+".npz"),u=pred,u_jcp=jcp[0],
                        load_errors=error,iterations=it,residuals=rr,receivers=X)
    pd.DataFrame(perload).to_csv(directory/"e23_cases"/(key+"_perload.csv"),index=False)
    return row


def run_source_case(directory,role,coef,M,adapter,solver,spec):
    key=case_key("E3",role,coef,M)
    with np.load(directory/"e1_references"/f"{coef.name}_M{M}_reference.npz") as data:
        X,reference,xi,labels=[data[k] for k in ("receivers","sources","source_coordinates","source_labels")]
    if not len(xi) or not np.array_equal(X,solver.X):
        raise ValueError("Missing source references or mismatched receivers")
    setup_s=setup_coefficient(solver,coef)
    parts=[];iterations=[];residuals=[]
    for start in range(0,len(xi),100):
        stop=min(start+100,len(xi))
        part_file=directory/"e23_cases"/(key+f"_sources_{start:04d}.npz")
        if part_file.exists():
            with np.load(part_file) as a:
                pred,it,rr=a["corrector"],a["iterations"],a["residuals"]
        else:
            answer=solver.solve_sources(xi[start:stop],batch=100)
            pred,it,rr=[v.cpu().numpy() for v in answer]
            np.savez_compressed(part_file,corrector=pred,iterations=it,residuals=rr)
        parts.append(pred);iterations.append(it);residuals.append(rr)
        progress(directory,"E3_source_scoring",configuration=role,field=coef.name,M=M,
                 sources_complete=stop,sources_total=len(xi))
        print(f"[E3] {key}: {stop}/{len(xi)} sources",flush=True)
    pred=np.concatenate(parts);it=np.concatenate(iterations);rr=np.concatenate(residuals)
    error=rel_l2(pred,reference)
    masked=masked_errors(pred,reference,X,xi,coef)
    res=resolution_limits(directory,coef,M)
    check=directory/"e1_references"/f"{coef.name}_M{M}_check.npz"
    if check.exists():
        with np.load(check) as a:
            if not np.array_equal(a["source_coordinates"],xi):
                raise ValueError("Check and primary source coordinates differ")
            res["masked"]=float(masked_errors(a["sources"],reference,X,xi,coef).max())
    distance=D.distance_to_boundary(xi)
    group_test=labels=="test"
    near=distance<D.NEAR_DISTANCE
    row=base_row("E3",role,coef,M)
    row.update(spec,**coefficient_summary(coef,X),**offline_cost(directory,role,M),
               a_coef=setup_s,source_samples=int(group_test.sum()),jcp_sources=int((labels=="jcp").sum()),
               n_receivers=len(X),corrector_reference_resolution=res["corrector"],
               masked_reference_resolution=res["masked"],**iteration_summary(it,rr))
    for group,select in (("overall",group_test),("near",group_test&near),("far",group_test&~near)):
        if select.any():
            row.update(error_summary(error[select],res["corrector"],f"err_corrector_{group}_"))
            row.update(error_summary(masked[select],res["masked"],f"err_masked_{group}_"))
    per=[];bands=[]
    for i,(e,em) in enumerate(zip(error,masked)):
        value,censored=reported_value(e,res["corrector"])
        value_m,censored_m=reported_value(em,res["masked"])
        band=min(int(np.searchsorted(D.BANDS,distance[i],side="left")-1),len(D.BANDS)-2)
        per.append(dict(configuration=role,field=coef.name,family=coef.meta["family"],M=M,
             source_id=i,source_type=str(labels[i]),x=float(xi[i,0]),y=float(xi[i,1]),
             distance_to_boundary=float(distance[i]),near=bool(near[i]),band=band,
             err_corrector_raw=float(e),err_corrector=value,corrector_below_reference_resolution=censored,
             err_masked_raw=float(em),err_masked=value_m,masked_below_reference_resolution=censored_m,
             iterations=int(it[i]),final_residual=float(rr[i])))
    for band,(lower,upper) in enumerate(zip(D.BANDS[:-1],D.BANDS[1:])):
        selected=group_test&(distance>lower)&(distance<=upper)
        if selected.any():
            band_row=dict(configuration=role,field=coef.name,M=M,method="KGNet-V",band=f"({lower:g},{upper:g}]",
                distance_lower=lower,distance_upper=upper,samples=int(selected.sum()),
                indicative=bool(selected.sum()<20),
                **error_summary(error[selected],res["corrector"],"err_corrector_"),
                **error_summary(masked[selected],res["masked"],"err_masked_"))
            band_row.update(domain="flower",q=spec["q"],K=spec["K"],N_s=np.nan,eta=np.nan,
                edge_on_box_face=False,n=int(selected.sum()),evaluation_grid_M=M,
                backend="GPU MFS-SVD/Arnoldi, merged FFT, provided GMRES",
                count_reference_limited_err_corrector=int((error[selected]<2*res["corrector"]).sum()),
                count_reference_limited_err_masked=int((masked[selected]<2*res["masked"]).sum()))
            for kind,values,lim in (("corrector",error[selected],res["corrector"]),
                                    ("masked",masked[selected],res["masked"])):
                for name,fun in (("median",np.median),("p95",lambda a:np.quantile(a,.95)),("maximum",np.max)):
                    band_row[f"{name}_err_{kind}"]=reported_value(float(fun(values)),lim)[0]
                band_row[f"below_resolution_err_{kind}"]=float((values<2*lim).mean()) if np.isfinite(lim) else np.nan
            for kind in ("abs","nearfield"):
                for name in ("median","p95","maximum","below_resolution"):
                    band_row[f"{name}_err_{kind}"]=np.nan
            band_row['count_reference_limited_err_abs']=np.nan
            bands.append(band_row)
    timing=timed_host_batches(lambda:solver.solve_sources(xi[:100],batch=100),directory,key,100)
    row.update(timing)
    pd.DataFrame(per).to_csv(directory/"e23_cases"/(key+"_persource.csv"),index=False)
    pd.DataFrame(bands).to_csv(directory/"e23_cases"/(key+"_bands.csv"),index=False)
    np.savez_compressed(directory/"e23_predictions"/(key+".npz"),corrector=pred,
        corrector_errors=error,masked_errors=masked,iterations=it,residuals=rr,receivers=X,xi=xi,labels=labels)
    return row


def aggregate(directory):
    for stage,name,suffix in (("E2","e2_kgnetv_loads.csv","perload"),
                              ("E3","e3_kgnetv_sources.csv","persource")):
        rows=[read_json(p) for p in sorted((directory/"e23_cases").glob(f"{stage}_*.json"))]
        if rows:
            pd.DataFrame(rows).to_csv(directory/name,index=False)
        files=sorted((directory/"e23_cases").glob(f"{stage}_*_{suffix}.csv"))
        if files:
            detail=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
            detail.to_csv(directory/("e2_kgnetv_loads_perload.csv" if stage=="E2" else
                                     "e3_kgnetv_sources_persource.csv"),index=False)
            if stage=="E3":
                detail[detail.source_type.eq("jcp")].to_csv(directory/"e3_jcp_sources.csv",index=False)
    bands=sorted((directory/"e23_cases").glob("E3_*_bands.csv"))
    if bands:
        combined=pd.concat([pd.read_csv(p) for p in bands],ignore_index=True)
        combined.to_csv(directory/"e3_bands_kgnetv.csv",index=False)
        destination=directory/"e3_bands.csv"
        if destination.exists():
            previous=pd.read_csv(destination)
            combined=pd.concat([previous[previous.method.ne('KGNet-V')],combined],ignore_index=True)
        combined.to_csv(destination,index=False)
    failures=[]
    for file in (directory/"e23_cases").glob("E[23]_*.json"):
        record=read_json(file)
        if record['status']!='ok':
            failures.append(dict(item=file.stem,stage=record['stage'],current_status=record['status'],
                reason=record.get('error',f"Final residual {record.get('gmres_final_residual_max')} exceeds tolerance for some queries")))
    failure_file=directory/'failures.csv'
    previous=pd.read_csv(failure_file)
    if 'stage' in previous:
        previous=previous[~previous.stage.isin(['E2','E3'])]
    pd.concat([previous,pd.DataFrame(failures)],ignore_index=True).to_csv(failure_file,index=False)
    state=pd.read_csv(directory/"delivery_status.csv")
    for stage in ("E2","E3"):
        files=list((directory/"e23_cases").glob(f"{stage}_*.json"))
        expected=len(case_specs(stage))
        state.loc[state.item.eq(stage),["status","reason"]]=[
            "delivered" if len(files)==expected else "partial",
            f"{len(files)}/{expected} case records, including explicitly reported failures/nonconvergence"]
    state.to_csv(directory/"delivery_status.csv",index=False)


def run(directory,limit_cases=None):
    cpu_limit=threadpool_limits(limits=8)
    selected=require_prerequisites(directory)
    lock=directory/"e23.lock"
    if lock.exists():
        old=read_json(lock)
        if psutil.pid_exists(old['pid']):
            try:
                if abs(psutil.Process(old['pid']).create_time()-old['created'])<1:
                    raise RuntimeError('E2/E3 worker already active; use Status, not a second launch')
            except psutil.NoSuchProcess:
                pass
        write_json(directory/'diagnostics'/f'e23_stale_lock_{time.time_ns()}.json',old)
        lock.unlink()
    descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.close(descriptor)
    write_json(lock,dict(pid=os.getpid(),created=psutil.Process().create_time()))
    try:
        require_clear_host(directory)
        protocol=read_json(directory/"protocol.json")
        protocol["E23_execution"]=dict(warmups=3,repeats=20,offline_cold_processes=3,
            offline_A="Median fit plus all M=64/128/256 plan preparations in each cold process; shared once over all fields and grids",
            scoring_models="Original G0 selected coefficients, never overwritten by timing fits",
            batch_loads_H1_H2_H3=50,batch_loads_H4=10,batch_sources=100,
            coefficient_setup="Host evaluation and transfer, synchronized before and after",
            online="Host-to-host, includes all GMRES iterations and source corrector evaluation",
            resolution="Numbers below twice measured resolution censored in report columns; raw diagnostic columns retained",
            no_test_selection=True)
        write_json(directory/"protocol.json",protocol)
        for role in ROLES:
            for repeat in range(3):
                file=directory/"e23_cold"/f"{role}_repeat{repeat}.json"
                if file.exists():
                    continue
                progress(directory,"cold_offline",role=role,repeat=repeat)
                subprocess.run([sys.executable,"-X","utf8",str(ROOT/"cp6_e23.py"),"cold",
                    "--directory",str(directory),"--role",role,"--repeat",str(repeat)],check=True)
                if (directory/"STOP_E23").exists():
                    write_json(directory/"e23_progress.json",dict(status="paused_after_cold_fit",role=role,repeat=repeat))
                    return
        done=0
        for stage in ("E2","E3"):
            for role in ROLES:
                for M in (64,128,256):
                    jobs=[(r,c,m) for r,c,m in case_specs(stage) if r==role and m==M]
                    pending=[(r,c,m) for r,c,m in jobs if not (directory/"e23_cases"/(case_key(stage,r,c,m)+".json")).exists()]
                    if not pending:
                        continue
                    require_clear_host(directory)
                    adapter,solver,spec=make_adapter(directory,role,M)
                    for _,coef,_ in pending:
                        key=case_key(stage,role,coef,M)
                        progress(directory,stage,configuration=role,field=coef.name,M=M)
                        print(f"[{stage}] {role}, {coef.name}, M={M}",flush=True)
                        try:
                            fn=run_load_case if stage=="E2" else run_source_case
                            row=fn(directory,role,coef,M,adapter,solver,spec)
                        except Exception:
                            row=base_row(stage,role,coef,M)
                            row.update(status="failed",error=traceback.format_exc())
                            print(row["error"],flush=True)
                        write_json(directory/"e23_cases"/(key+".json"),row)
                        aggregate(directory)
                        done+=1
                        if (directory/"STOP_E23").exists() or (limit_cases is not None and done>=limit_cases):
                            write_json(directory/"e23_progress.json",dict(status="paused_case_saved",cases_completed_this_session=done))
                            return
                    del adapter,solver
                    from cp6_flower_runtime import cleanup
                    cleanup()
        aggregate(directory)
        write_json(directory/"e23_progress.json",dict(status="complete",
                   E2_cases=len(case_specs("E2")),E3_cases=len(case_specs("E3")),
                   recorded_utc=datetime.now(timezone.utc).isoformat(),
                   next="E4 evaluation, then E5/E6; no additional neural training automatically started"))
    finally:
        lock.unlink(missing_ok=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("run","cold","aggregate"))
    parser.add_argument("--directory")
    parser.add_argument("--role",choices=ROLES)
    parser.add_argument("--repeat",type=int)
    parser.add_argument("--limit-cases",type=int)
    args=parser.parse_args()
    directory=Path(args.directory) if args.directory else prepare_run()
    if args.action=="cold":
        cold_fit(directory,args.role,args.repeat)
    elif args.action=="aggregate":
        aggregate(directory)
    else:
        try:
            run(directory,args.limit_cases)
        except Exception:
            write_json(directory/"e23_progress.json",dict(status="held_or_failed",error=traceback.format_exc(),
                       recorded_utc=datetime.now(timezone.utc).isoformat()))
            raise
