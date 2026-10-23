"""E2: source-derived parameters, raw residuals, and cold phase profiling."""
from __future__ import annotations
import argparse
import ast
from contextlib import contextmanager
import copy
import functools
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import e1_plateau as E

NAMES = {0:"Startup/import/runtime/CUDA",1:"Geometry/sampling/cells/boundary/Q",
         2:"Image generation",3:"Kernel and RHS assembly",4:"Row compression",
         5:"SVD/truncation/conditioning",6:"Residual Gram/a0/cell bookkeeping",
         7:"Validation",8:"Kernel sampling and FFT preparation",9:"Cached scatter map preparation",
         10:"Model file output"}
SPECS = (("circle",16,3),("triangle",16,5),("square",1,3))


class Clock:
    def __init__(self,sync=lambda:None):
        self.sync=sync;self.stack=[];self.seconds={i:0. for i in NAMES}

    @contextmanager
    def span(self,phase,force=False):
        inherited=next((f["forced"] for f in reversed(self.stack) if f["forced"] is not None),None)
        actual=phase if inherited is None else inherited
        self.sync();start=time.perf_counter()
        frame=dict(children=0.,forced=actual if force else inherited)
        self.stack.append(frame)
        try:
            yield
        finally:
            self.sync();elapsed=time.perf_counter()-start
            self.stack.pop()
            self.seconds[actual]+=elapsed-frame["children"]
            if self.stack:self.stack[-1]["children"]+=elapsed

    def wrap(self,function,phase,force=False):
        @functools.wraps(function)
        def measured(*args,**kwargs):
            with self.span(phase,force):return function(*args,**kwargs)
        return measured


def with_phase(statements,phase,force=False):
    context=ast.Call(func=ast.Attribute(value=ast.Name(id="_E2_CLOCK",ctx=ast.Load()),
                       attr="span",ctx=ast.Load()),args=[ast.Constant(phase)],
                     keywords=[ast.keyword(arg="force",value=ast.Constant(force))])
    return ast.With(items=[ast.withitem(context_expr=context)],body=statements)


def names_in_target(node):
    return {n.id for n in ast.walk(node) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}


def instrument(namespace,sources,clock):
    nodes={n.name:copy.deepcopy(n) for s in sources for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
    namespace["_E2_CLOCK"]=clock
    stream=nodes["iter_cell_basis_rhs_blocks_torch"]
    outer=next(n for n in stream.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=="s0")
    inner=next(n for n in outer.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=="b0")
    before=stream.body[:stream.body.index(outer)]
    source_setup=outer.body[:outer.body.index(inner)]
    kernel=inner.body[:-1]
    if not isinstance(inner.body[-1],ast.Expr) or not isinstance(inner.body[-1].value,ast.Yield):
        raise RuntimeError("Frozen streaming layout changed")
    inner.body=[with_phase(kernel,3),inner.body[-1]]
    outer.body=[with_phase(source_setup,2),inner]
    stream.body=[with_phase(before,2),outer]
    cell=nodes["_box_cell_projected_solve"]
    body=[];in_solve=False;svd_block=[]
    for node in cell.body:
        target=names_in_target(node)
        if isinstance(node,ast.Assign) and "solve_start" in target:in_solve=True
        if in_solve:
            svd_block.append(node)
            if isinstance(node,ast.Assign) and "solve_time" in target:
                body.append(with_phase(svd_block,5));svd_block=[];in_solve=False
        elif isinstance(node,ast.For) and isinstance(node.target,ast.Tuple):
            if "B" in names_in_target(node.target):
                projection=any(isinstance(x,ast.Name) and x.id=="projected_matrices" for x in ast.walk(node))
                body.append(with_phase([node],4 if projection else 6))
            else:body.append(node)
        elif isinstance(node,ast.Assign) and target.intersection({"C","d"}):
            body.append(with_phase([node],4))
        else:body.append(node)
    if in_solve or svd_block:raise RuntimeError("Unclosed frozen SVD block")
    cell.body=body
    plan=nodes["build_merged_image_fft_plan"]
    mapblock=next(n for n in plan.body if isinstance(n,ast.If) and isinstance(n.test,ast.Name)
                  and n.test.id=="cache_mapping")
    plan.body[plan.body.index(mapblock)]=with_phase([mapblock],9)
    plan.body=[with_phase(plan.body,8)]
    train=nodes["train_lgnn_cellwise_gpu"]
    validation=next(n for n in train.body if isinstance(n,ast.If) and any(
        isinstance(x,ast.Name) and x.id=="val_sources_per_cell" for x in ast.walk(n.test)))
    train.body[train.body.index(validation)]=with_phase([validation],7,force=True)
    for definition in (stream,cell,plan,train):
        tree=ast.fix_missing_locations(ast.Module(body=[definition],type_ignores=[]))
        exec(compile(tree,"E2_instrumented_"+definition.name,"exec"),namespace)
    namespace["box_trace_arnoldi_basis"]=clock.wrap(namespace["box_trace_arnoldi_basis"],1)
    namespace["train_cellwise_box_mfs_svd_arnoldi"]=clock.wrap(namespace["train_cellwise_box_mfs_svd_arnoldi"],6)
    domain_class=type(namespace["DOMAINS"]["circle"])
    domain_class.sample_sources_stratified=clock.wrap(domain_class.sample_sources_stratified,1)
    domain_class.sample_boundary=clock.wrap(domain_class.sample_boundary,1)


@torch.inference_mode()
def worker(root,name,q,K,repeat,destination,launch_tick):
    root=Path(root);ns=E.E0.scope(root)
    torch.empty(1,device=ns["DEVICE"]);torch.cuda.synchronize()
    clock=Clock(torch.cuda.synchronize)
    clock.seconds[0]=time.perf_counter()-launch_tick
    instrument(ns,E.read(root/"runtime_cells.json"),clock)
    ns["_BOX_TRACE_BASIS_CACHE"].clear()
    torch.cuda.reset_peak_memory_stats()
    begin=time.perf_counter()
    trained=ns["train_lgnn_cellwise_gpu"](ns["DOMAINS"][name],q=q,K=K,n_sources=1024,n_boundary=2000,
        seed=ns["SEED"],sources_per_cell=max(16,math.ceil(1024/q**2)),
        val_sources_per_cell=max(4,math.ceil(256/q**2)),rcond=1e-12)
    import paper1_cp4_kernels as kernels
    plan=kernels.cached_fft_plan(ns,trained["model"],trained["model"].domain,128,sample_limit=8)
    torch.cuda.synchronize();A=time.perf_counter()-begin
    peak=torch.cuda.max_memory_allocated()
    path=root/"E2/models"/f"{name}_q{q}K{K}_r{repeat}.pt"
    with clock.span(10):
        torch.save(dict(alpha=trained["alpha"].cpu(),metadata=dict(domain=name,q=q,K=K,
                   solver_backend=trained["solver_backend"])),path)
    previous=Path(E.read(root/"config.json")["E1"])
    original=next(r for r in E.read(previous/"E1_FINAL_SUMMARY.json")["q_sweep"] if (r["Domain"],r["q"],r["K"])==(name,q,K))
    raw=float(trained["train_residual"])
    if abs(raw-original["R_tr_raw"])>max(1e-10,.01*original["R_tr_raw"]):
        raise RuntimeError("Instrumented fit changed the training residual materially")
    other=A-sum(clock.seconds[k] for k in range(1,10))
    record=dict(domain=name,q=q,K=K,repeat=repeat,pid=os.getpid(),A_s=A,phases_s=clock.seconds,
        other_s=other,total_with_startup_and_output_s=A+clock.seconds[0]+clock.seconds[10],
        raw_train_residual=raw,reference_raw_train_residual=original["R_tr_raw"],
        train_sources=trained["actual_Ns"],validation_sources=trained["actual_val_sources"],
        precision="float64",gpu=torch.cuda.get_device_name(),torch=torch.__version__,tf32=False,
        peak_GPU_bytes=peak,M=128,mapping_cached=plan["mapping_cached"],
        scope="A excludes phase0 and phase10; includes validation7 and kernel/map8/9; synchronized instrumentation overhead is retained",
        source_sha256=E.digest(Path(__file__)),model_path=str(path))
    E.write(destination,record)


def run(root):
    root=Path(root);out=root/"E2"
    if (out/"E2_FINAL_SUMMARY.json").exists():return
    cfg=E.read(root/"config.json")
    if E.read(Path(cfg["E3"])/"progress.json")["stage"]!="E3_complete":raise RuntimeError("E3 incomplete")
    audit=E.HERE/"source_audit_20261022"
    for name in ("E2a_parameters_prepared.csv","E2a_parameters_full_precision.json","E2b_residuals_prepared.csv","source_audit.json"):
        import shutil
        shutil.copy2(audit/name,out/name.replace("_prepared",""))
    records=[]
    for name,q,K in SPECS:
        for repeat in range(3):
            stop(root)
            path=out/"cold"/f"{name}_r{repeat}.json"
            if not path.exists():
                E.E0.require_clear_host(root,filename="host_preflight.json")
                E.progress(root,"E2_cold",status="running",domain=name,q=q,K=K,repeat=repeat)
                command=[sys.executable,"-u","-X","utf8",str(Path(__file__).resolve()),"worker",
                         "--root",str(root),"--domain",name,"--q",str(q),"--K",str(K),
                         "--repeat",str(repeat),"--destination",str(path),"--launch-tick",str(time.perf_counter())]
                with path.with_suffix(".log").open("a",encoding="utf-8") as log:
                    subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,
                                   creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                try:E.E0.require_clear_host(root,filename="host_preflight.json")
                except RuntimeError:
                    path.replace(out/"diagnostics"/(path.stem+"_interfered.json"));raise
            records.append(E.read(path))
    rows=[];summaries=[]
    for name,q,K in SPECS:
        selected=[r for r in records if r["domain"]==name]
        if len({r["pid"] for r in selected})!=3:raise RuntimeError("Cold processes not independent")
        A=float(np.median([r["A_s"] for r in selected]))
        med={str(k):float(np.median([r["phases_s"][str(k)] for r in selected])) for k in NAMES}
        other=float(np.median([r["other_s"] for r in selected]))
        for k,label in NAMES.items():
            rows.append(dict(Domain=name,q=q,K=K,phase=k,label=label,seconds=med[str(k)],
                             fraction_of_A=med[str(k)]/A,included_in_A=k not in (0,10)))
        rows.append(dict(Domain=name,q=q,K=K,phase="other",label="Measured unassigned time",seconds=other,fraction_of_A=other/A,included_in_A=True))
        summaries.append(dict(domain=name,q=q,K=K,A_s=A,phases_median_s=med,other_median_s=other,
                              phase_4_to_6_s=sum(med[str(k)] for k in (4,5,6)),
                              phase_medians_need_not_sum_to_median_A=True))
    E.table(out/"E2c_phases.csv",rows)
    E.write(out/"E2_FINAL_SUMMARY.json",dict(records=records,summaries=summaries,
       E2b_residual_order=E.read(Path(cfg["E1"])/"E1_E2b_residual_order_check.json"),
       startup_and_file_output_excluded_from_A=True,validation_included=True,
       headline_times_not_replaced=True,scatter_grid_M=128,
       caution="Synchronized profiling adds measurement overhead. E1 costs used M256; these profiles use the prescribed M128."))
    E.progress(root,"E2_complete",status="ready_for_E4")


def stop(root):
    if (Path(root)/"STOP_REMAINING").exists():raise E.PauseRequested()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["worker","run"])
    p.add_argument("--root",required=True);p.add_argument("--domain");p.add_argument("--q",type=int)
    p.add_argument("--K",type=int);p.add_argument("--repeat",type=int);p.add_argument("--destination")
    p.add_argument("--launch-tick",type=float)
    a=p.parse_args()
    if a.action=="worker":worker(a.root,a.domain,a.q,a.K,a.repeat,a.destination,a.launch_tick)
    else:run(a.root)
