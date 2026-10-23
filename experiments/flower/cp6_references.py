"""CP6 E1: resumable CPU-only references using the unmodified supplied solver."""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cp6_driver import MATERIALS, prepare_run, read_json, write_json
from cp6_phase2 import authorize

sys.path.insert(0,str(MATERIALS))
import cp6_definitions as D
from cp6_reference import SWReference

REF_GRIDS = {64:(960,832),128:(1152,896),256:(1280,768)}


class ChunkedCoefficient:
    """Evaluate provided field functions unchanged, in RAM-bounded chunks."""
    def __init__(self, coefficient):
        self.original = coefficient
        self.name,self.meta = coefficient.name,coefficient.meta
        self.points = None
        self.cache = {}

    def evaluate(self, name, x):
        if x is self.points and name in self.cache:
            return self.cache[name]
        x = np.asarray(x)
        shape = x.shape[:-1]
        flat = x.reshape(-1,2)
        fn = getattr(self.original,name)
        return np.concatenate([fn(flat[i:i+8192]) for i in range(0,len(flat),8192)]).reshape(shape)

    def a(self,x):
        return self.evaluate("a",x)

    def s(self,x):
        return self.evaluate("s",x)

    def q(self,x):
        return self.evaluate("q",x)

    def cache_receivers(self,x):
        self.points = x
        self.cache = {name:self.evaluate(name,x) for name in ("s","q")}


def source_selection(coefficient, M):
    family = coefficient.meta["family"]
    sources = D.test_sources()
    if family == "H1":
        return np.concatenate([sources,D.JCP_SOURCES]), np.array(["test"]*1000+["jcp"]*3)
    use = M==128 and (family in ("H2","H3") or
                     (family=="H4" and coefficient.meta["seed"]%10==0))
    return (sources[:200],np.array(["test"]*200)) if use else (np.empty((0,2)),np.array([],dtype="U4"))


def needs_check(coefficient):
    m = coefficient.meta
    return (m["family"]=="H1" or m.get("theta")==64 or m.get("beta")==.6 or
            (m["family"]=="H4" and m["seed"]%10==0))


def append_csv(path,row):
    path = Path(path)
    pd.DataFrame([row]).to_csv(path,index=False,mode="a",header=not path.exists())


def atomic_array(path,array):
    tmp = Path(str(path)+".tmp")
    with tmp.open("wb") as stream:
        np.save(stream,array)
    tmp.replace(path)


def solve_unit(directory, coefficient, M, grid, role, sources, labels, stop_after_items=None):
    output = directory/"e1_references"/f"{coefficient.name}_M{M}_{role}.npz"
    if output.exists():
        with np.load(output) as data:
            if int(data["M_ref"])!=grid or not np.array_equal(data["source_coordinates"],sources):
                raise RuntimeError(f"Existing reference metadata mismatch: {output}")
        return output
    work = directory/"e1_references/partial"/f"{coefficient.name}_M{M}_{role}"
    work.mkdir(parents=True,exist_ok=True)
    t0 = time.perf_counter()
    wrapped = ChunkedCoefficient(coefficient)
    ref = SWReference(grid).factor(wrapped)
    if len(sources):
        wrapped.cache_receivers(ref.xa)
    setup_s = time.perf_counter()-t0
    print(f"[E1] {coefficient.name} M={M}, {role}={grid}, n={len(ref.active)}, setup={setup_s:.2f}s",flush=True)
    loads = D.test_loads()
    jobs = [(f"load_{i:02d}",lambda L=L:ref.solve_load(lambda x:D.eval_load(L,x)))
            for i,L in enumerate(loads)]
    jobs += [("jcp_load",lambda:ref.solve_load(D.jcp_load))]
    jobs += [(f"source_{i:04d}",lambda xi=xi:ref.solve_corrector(xi)) for i,xi in enumerate(sources)]
    for index,(name,fn) in enumerate(jobs):
        file = work/f"{name}.npy"
        if not file.exists():
            start = time.perf_counter()
            value = ref.restrict(fn(),M)
            if not np.isfinite(value).all():
                raise FloatingPointError(f"Nonfinite reference {file}")
            atomic_array(file,value)
            append_csv(directory/"e1_reference_solve_times.csv",dict(
                field=coefficient.name,M_eval=M,M_ref=grid,role=role,item=name,
                solve_restrict_s=time.perf_counter()-start))
        if index%25==0 or index==len(jobs)-1:
            write_json(directory/"e1_progress.json",dict(status="running",pid=os.getpid(),
                       field=coefficient.name,M_eval=M,M_ref=grid,role=role,
                       unit_completed=index+1,unit_total=len(jobs),heartbeat=datetime.now().isoformat()))
            print(f"[E1] {coefficient.name} M={M} {role}: {index+1}/{len(jobs)}",flush=True)
        if (directory/"STOP_E1").exists() or (stop_after_items is not None and index+1>=stop_after_items):
            write_json(directory/"e1_progress.json",dict(status="paused_checkpoint_saved",pid=os.getpid(),
                       field=coefficient.name,M_eval=M,M_ref=grid,role=role,
                       unit_completed=index+1,unit_total=len(jobs),heartbeat=datetime.now().isoformat()))
            return None
    pts,mask,_ = D.cell_grid(M)
    n = int(mask.sum())
    values = dict(loads=np.stack([np.load(work/f"load_{i:02d}.npy") for i in range(50)]),
                  jcp_load=np.load(work/"jcp_load.npy"),
                  sources=np.stack([np.load(work/f"source_{i:04d}.npy") for i in range(len(sources))])
                          if len(sources) else np.empty((0,n)),
                  receivers=pts[mask.ravel()],mask=mask,box=np.array(D.BOX),
                  source_coordinates=sources,source_labels=labels,
                  M_eval=np.array(M),M_ref=np.array(grid),field=np.array(coefficient.name),
                  coefficient_meta=np.array(str(coefficient.meta)))
    tmp = Path(str(output)+".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream,**values)
    tmp.replace(output)
    append_csv(directory/"e1_reference_factor_times.csv",dict(field=coefficient.name,
        M_eval=M,M_ref=grid,role=role,setup_s=ref.setup_s,factor_s=ref.factor_s,
        setup_factor_cache_s=setup_s,total_unit_wall_s=time.perf_counter()-t0,
        unknowns=len(ref.active)))
    del ref,wrapped
    gc.collect()
    return output


def resolution(directory, coefficient, M, primary, check):
    def relative(a,b):
        return np.linalg.norm(a-b,axis=-1)/np.maximum(np.linalg.norm(a,axis=-1),np.finfo(float).tiny)
    with np.load(primary) as a,np.load(check) as b:
        loads = relative(a["loads"],b["loads"])
        jcp = float(relative(a["jcp_load"],b["jcp_load"]))
        correctors = relative(a["sources"],b["sources"]) if len(a["sources"]) else np.array([])
        row = dict(field=coefficient.name,M_eval=M,M_ref=int(a["M_ref"]),M_check=int(b["M_ref"]),
                   max_relative_load_difference=max(float(loads.max()),jcp),
                   max_relative_corrector_difference=float(correctors.max()) if len(correctors) else np.nan,
                   source_samples=len(correctors),load_samples=50,
                   interpolation="none: coincident cell centres, odd refinement",
                   censoring="method errors below twice the corresponding resolution are censored")
    path = directory/"e1_reference_resolution.csv"
    table = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(table):
        table = table[~((table.field==coefficient.name)&(table.M_eval==M))]
    pd.concat([table,pd.DataFrame([row])],ignore_index=True).to_csv(path,index=False)


def run(directory, limit_units=None, stop_after_items=None):
    directory = authorize(directory)
    selected = read_json(directory/"g0_selected.json")
    D.BOX = tuple(selected["box_bounds"])
    (directory/"e1_references").mkdir(exist_ok=True)
    done,failures = 0,[]
    with threadpool_limits(limits=8):
        for coefficient in D.all_test_coefficients():
            grids = (64,128,256) if coefficient.meta.get("ell")==.1 else (64,128)
            for M in grids:
                sources,labels = source_selection(coefficient,M)
                try:
                    primary = solve_unit(directory,coefficient,M,REF_GRIDS[M][0],"reference",sources,labels,stop_after_items)
                    if primary is None:
                        return
                    if needs_check(coefficient):
                        check = solve_unit(directory,coefficient,M,REF_GRIDS[M][1],"check",sources,labels)
                        if check is None:
                            return
                        resolution(directory,coefficient,M,primary,check)
                    done += 1
                    if limit_units and done>=limit_units:
                        write_json(directory/"e1_progress.json",dict(status="paused_unit_limit",units_complete=done,
                                   heartbeat=datetime.now().isoformat()))
                        return
                except Exception:
                    failure = dict(field=coefficient.name,M_eval=M,error=traceback.format_exc(),
                                   time=datetime.now().isoformat())
                    failures.append(failure)
                    append_csv(directory/"e1_failures.csv",failure)
                    print(failure["error"],flush=True)
    write_json(directory/"e1_progress.json",dict(status="complete" if not failures else "complete_with_failures",
               units_complete=done,failures=len(failures),heartbeat=datetime.now().isoformat()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory")
    parser.add_argument("--limit-units",type=int)
    parser.add_argument("--stop-after-items",type=int)
    args = parser.parse_args()
    directory = Path(args.directory) if args.directory else prepare_run()
    run(directory,args.limit_units,args.stop_after_items)
