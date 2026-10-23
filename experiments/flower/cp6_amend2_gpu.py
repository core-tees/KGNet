"""R3/V1 GPU diagnostics only: frozen models, no fitting or neural training."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
import psutil
import torch
from threadpoolctl import threadpool_limits

from cp6_driver import ROOT,prepare_run,read_json,write_json,refresh_manifest
from cp6_amend2_records import prepare,read,delivery,D,archive_records
from cp6_e23 import make_adapter,masked_errors
from cp6_preflight import require_clear_host
from cp6_flower_runtime import cleanup


def progress(out,stage,**data):
    write_json(out/'progress.json',dict(protocol='review-v8-paper1-cp6-amend2-20261017',
        status='running',stage=stage,pid=os.getpid(),recorded_utc=datetime.now(timezone.utc).isoformat(),**data))


def pause(out):
    if (out/'STOP_AMEND2').exists():raise InterruptedError('Pause requested; completed diagnostics/cases are retained')


def floor_metrics(outputs,aw,asum):
    a=np.asarray(outputs);den=float(np.linalg.norm(a[0]))
    differences=np.linalg.norm(a[:,None]-a[None,:],axis=-1)/max(den,1e-300)
    add=np.linalg.norm(asum-a[0]-aw)/max(np.linalg.norm(a[0])+np.linalg.norm(aw),1e-300)
    return float(differences.max()),float(add),differences


def floors(source,out):
    coefs=[D.H_poly(1.),D.H_osc(.6),D.H_random(2.,.1,D.SEED_H4_TEST*100+50)]
    records=[]
    for role in ('accurate','cheap'):
        for M in (64,128,256):
            pause(out)
            existing=[out/'diagnostics'/f'floor_{role}_M{M}_{c.name}.json' for c in coefs]
            if all(p.exists() for p in existing):records.extend(read_json(p) for p in existing);continue
            progress(out,'R3_prepare_operator',configuration=role,M=M)
            adapter,solver,spec=make_adapter(source,role,M)
            rng=np.random.default_rng(20261017)
            v=rng.normal(size=(1,len(solver.X)));w=rng.normal(size=v.shape)
            vt,wt=solver.t(v),solver.t(w)
            for coef,file in zip(coefs,existing):
                pause(out)
                if file.exists():records.append(read_json(file));continue
                solver.set_coefficient(coef)
                progress(out,'R3_operator_floor',configuration=role,M=M,field=coef.name)
                with torch.no_grad():
                    results=[solver._matvec(vt).cpu().numpy()[0] for _ in range(10)]
                    aw=solver._matvec(wt).cpu().numpy()[0];asum=solver._matvec(vt+wt).cpu().numpy()[0]
                rep,add,pairs=floor_metrics(results,aw,asum)
                row=dict(configuration=role,M=M,field=coef.name,applications=10,seed=20261017,
                    phi_rep=rep,phi_add=add,operator='A(v)=v+S0(q_a*v)',dtype='float64',
                    normalization='Maximum pairwise norm difference / norm of first A(v); additivity / (norm A(v)+norm A(w))',
                    vector_sha256=hashlib.sha256(v.tobytes()).hexdigest(),
                    max_abs_image_coefficient=float(adapter.model.alpha.abs().max()),new_model_fit=False)
                write_json(file,row);np.savez(file.with_suffix('.npz'),pairwise_relative_differences=pairs)
                records.append(row);pd.DataFrame(records).to_csv(out/'R3_operator_floor.csv',index=False)
                print(f'[R3 floor] {role}, M={M}, {coef.name}: repeat={rep:.4e}, add={add:.4e}',flush=True)
            del adapter,solver,vt,wt;cleanup()
    frame=pd.DataFrame(records)
    frame.to_csv(out/'R3_operator_floor.csv',index=False)
    tau=frame.groupby(['configuration','M'],as_index=False).phi_rep.max().rename(columns={'phi_rep':'phi_max'})
    tau['tau']=np.maximum(1e-6,5*tau.phi_max)
    tau['fixed_before_reclassification']=True
    tau.to_csv(out/'R3_thresholds.csv',index=False)
    return tau


def selection(source,out):
    file=out/'V1_selection.json'
    if file.exists():return read_json(file)
    rows=[]
    for stage,count,name in (('E2',5,'e2_kgnetv_loads.csv'),('E3',2,'e3_kgnetv_sources.csv')):
        table=read(source/name).nlargest(count,'gmres_final_residual_max')
        for _,r in table.iterrows():
            key=f'{stage}_{r.configuration}_{r.field}_M{int(r.M)}'
            rows.append(dict(stage=stage,key=key,configuration=r.configuration,field=r.field,M=int(r.M),
                original_max_residual=float(r.gmres_final_residual_max),original_iteration_max=int(r.gmres_iterations_max),
                new_max_iter=int(r.gmres_iterations_max)+10,new_rtol=1e-10))
    write_json(file,rows);return rows


def verify_case(source,out,spec):
    file=out/'diagnostics'/(spec['key']+'_V1.json')
    if file.exists():return read_json(file)
    progress(out,'V1_extra_iterations',case=spec)
    adapter,solver,_=make_adapter(source,spec['configuration'],spec['M'])
    coefficient={c.name:c for c in D.all_test_coefficients()}[spec['field']]
    solver.set_coefficient(coefficient);solver.rtol=1e-10;solver.max_iter=spec['new_max_iter']
    with np.load(source/'e1_references'/f"{spec['field']}_M{spec['M']}_reference.npz") as ref:
        X=ref['receivers']
        with np.load(source/'e23_predictions'/(spec['key']+'.npz')) as old:
            if spec['stage']=='E2':
                count=10 if coefficient.meta['family']=='H4' else 50
                F=np.stack([D.eval_load(L,X) for L in D.test_loads()[:count]])
                answer,it,rr=solver.solve_loads(F)
                pred,it,rr=[v.cpu().numpy() for v in (answer,it,rr)]
                jcp,jit,jrr=solver.solve_loads(D.jcp_load(X)[None])
                jcp,jit,jrr=[v.cpu().numpy() for v in (jcp,jit,jrr)]
                errors=np.linalg.norm(pred-ref['loads'][:count],axis=1)/np.linalg.norm(ref['loads'][:count],axis=1)
                old_errors=old['load_errors']
                stats=dict(E_mean=(float(old_errors.mean()),float(errors.mean())),
                    E_median=(float(np.median(old_errors)),float(np.median(errors))),
                    E_max=(float(old_errors.max()),float(errors.max())),
                    E_jcp=(float(np.linalg.norm(old['u_jcp']-ref['jcp_load'])/np.linalg.norm(ref['jcp_load'])),
                           float(np.linalg.norm(jcp[0]-ref['jcp_load'])/np.linalg.norm(ref['jcp_load']))))
                iterations=np.r_[it,jit];residuals=np.r_[rr,jrr]
                np.savez_compressed(out/'v1_predictions'/(spec['key']+'.npz'),u=pred,u_jcp=jcp[0],iterations=iterations,residuals=residuals)
            else:
                xi=ref['source_coordinates'];labels=ref['source_labels'];parts=[];its=[];rrs=[]
                for start in range(0,len(xi),100):
                    pause(out)
                    result=solver.solve_sources(xi[start:start+100],batch=100)
                    p,i,r=[v.cpu().numpy() for v in result]
                    parts.append(p);its.append(i);rrs.append(r)
                    progress(out,'V1_sources',key=spec['key'],complete=min(start+100,len(xi)),total=len(xi))
                pred=np.concatenate(parts);iterations=np.concatenate(its);residuals=np.concatenate(rrs)
                errors=np.linalg.norm(pred-ref['sources'],axis=1)/np.linalg.norm(ref['sources'],axis=1)
                masked=masked_errors(pred,ref['sources'],X,xi,coefficient)
                sel=labels=='test';stats={}
                for kind,a,b in (('corrector',old['corrector_errors'][sel],errors[sel]),('masked',old['masked_errors'][sel],masked[sel])):
                    for name,fn in (('median',np.median),('p95',lambda v:np.quantile(v,.95))):
                        stats[kind+'_'+name]=(float(fn(a)),float(fn(b)))
                np.savez_compressed(out/'v1_predictions'/(spec['key']+'.npz'),corrector=pred,iterations=iterations,residuals=residuals)
    row=dict(spec,new_max_true_residual=float(residuals.max()),
        new_iteration_first_convergence_max=int(iterations[iterations>=0].max()) if (iterations>=0).any() else -1,
        new_negative_iteration_flags=int((iterations<0).sum()),max_iter_limit=spec['new_max_iter'],
        original_predictions_replaced=False)
    changes=[]
    for key,(a,b) in stats.items():
        change=abs(b-a)/max(abs(a),1e-300)
        row[key+'_original']=a;row[key+'_rerun']=b;row[key+'_relative_change']=change;changes.append(change)
    row['max_error_statistic_relative_change']=float(max(changes));row['pass']=bool(max(changes)<=1e-3)
    write_json(file,row)
    print(f"[V1] {spec['key']}: max relative error-stat change={max(changes):.4e}; PASS={row['pass']}",flush=True)
    del adapter,solver;cleanup();return row


def classify(source,out,tau,verification):
    threshold={(r.configuration,int(r.M)):float(r.tau) for r in tau.itertuples()}
    failed=set(verification.loc[~verification['pass'],'configuration'])
    rows=[]
    for stage,name,detail in (('E2','e2_kgnetv_loads.csv','e2_kgnetv_loads_perload.csv'),
                              ('E3','e3_kgnetv_sources.csv','e3_kgnetv_sources_persource.csv')):
        cases=read(out/name);queries=read(out/detail)
        flags=[]
        for r in cases.itertuples():
            part=queries[(queries.configuration==r.configuration)&(queries.field==r.field)&(queries.M==r.M)]
            projected=bool(part.iterations.ge(0).all())
            bound=threshold[r.configuration,int(r.M)]
            effective=r.configuration not in failed
            flag=bool(projected and r.gmres_final_residual_max<=bound) if effective else pd.NA
            flags.append(dict(projected_residual_met_amend2=projected,true_residual_tolerance_amend2=bound,
                converged_amend2=flag,R3_effective_amend2=effective,
                projected_check_scope_amend2='stored per-query iteration flags; E2 JCP has no separately persisted original flag'))
        for column in flags[0]:cases[column]=pd.array([r[column] for r in flags],dtype='boolean') if column in ('converged_amend2','projected_residual_met_amend2','R3_effective_amend2') else [r[column] for r in flags]
        cases.to_csv(out/name,index=False)
        for (role,M),group in cases.groupby(['configuration','M']):
            rows.append(dict(stage=stage,configuration=role,M=M,tau=threshold[role,int(M)],cases=len(group),
                converged=int(group.converged_amend2.fillna(False).sum()),maximum_true_residual=group.gmres_final_residual_max.max(),
                V1_gate_passed=role not in failed))
        for _,r in cases.iterrows():
            file=out/'e23_cases'/f'{stage}_{r.configuration}_{r.field}_M{int(r.M)}.json'
            record=read_json(file)
            for key in flags[0]:record[key]=None if pd.isna(r[key]) else r[key]
            write_json(file,record)
        queries['true_residual_tolerance_amend2']=[threshold[r.configuration,int(r.M)] for r in queries.itertuples()]
        queries['converged_amend2']=pd.array([bool(r.iterations>=0 and r.final_residual<=threshold[r.configuration,int(r.M)])
            if r.configuration not in failed else pd.NA for r in queries.itertuples()],dtype='boolean')
        queries.to_csv(out/detail,index=False)
    summary=pd.DataFrame(rows);summary.to_csv(out/'R3_convergence_summary.csv',index=False)
    for file in (out/'tables').glob('0[2-7]_*.csv'):
        if file.stem.endswith('_v1'):continue
        table=read(file)
        table['R3_gate_passed_amend2']=not failed
        table.to_csv(file,index=False)
    return failed,summary


def notes(source,out,tau,verification,summary,failed):
    from summarize_checkpoint6 import markdown
    cause=read_json(out/'R1_root_cause.json')
    status='PASS: existing measured errors/timings stand; update record rules only' if not failed else 'HOLD: V1 failed; R3 not effective for '+', '.join(sorted(failed))
    floor_note=['# R3: floating-point operator floor and amended convergence','',
        'Thresholds were measured and fixed before reclassification. No fitted coefficient or official solution was changed.',
        markdown(tau),markdown(summary),
        'Criterion: the projected GMRES residual met 1e-8 (recorded nonnegative iteration flags), and true residual <= max(1e-6,5*phi_max). phi_max is the largest ten-repeat pairwise floor among the three prescribed coefficient fields, for that configuration and grid.',
        'The max(1e-6,...) safeguard is part of the criterion; tau is not always equal to exactly five times the floor. The original strict flags are retained.',
        'Original E2 per-load records retain random-load iteration flags, but not a separate JCP projected-residual flag. The amended case rule uses the available recorded flags together with the amendment statement that all projected tests passed; no missing numeric projected residual is invented.',status]
    (out/'R3_NOTE_EN.md').write_text('\n\n'.join(floor_note)+'\n',encoding='utf-8')
    corrected=read(out/'tables/03_H1_point_source_comparison.csv')
    note=['# Checkpoint 6 amendment 2: R1-R3 and V1 stage note','',status,'',
        f"R1: the H1 M128 masked-resolution global maximum was {cause['old_masked_resolution_max']:.8g}; its uniform threshold {cause['old_uniform_threshold']:.8g} caused {cause['old_censored_fraction']:.3%} censoring. Per-source flags reduce this to {cause['new_censored_fraction']:.3%}. The actual cause is documented with source lines; it was not a missing-resolution fallback.",
        'R2: per-source/per-load reference-check resolutions and same-family/sigma/ell boundary-band p95 proxies are now appended. No new check grid was computed. All original columns and _v1 tables are retained. For loads, the matching load-set p95 is used because there is no source boundary band.',
        'R3: actual GPU A(v)=v+S0(q_a*v) floor measured for both models, three grids and three coefficients (18 combinations; ten repeats each).',
        markdown(tau),markdown(summary),
        f"V1: {int(verification['pass'].sum())}/7 cases pass. Largest relative change across the recorded error statistics: {verification.max_error_statistic_relative_change.max():.9g}; limit 1e-3.",
        markdown(verification[['key','original_max_residual','new_max_true_residual','max_error_statistic_relative_change','pass']]),
        'Corrected H1 point-source headline statistics:',
        markdown(corrected[['method','M','median_corrector_display_amend2','p95_corrector_display_amend2','median_masked_Green_display_amend2']]),
        'Conclusion: '+('The existing numerical predictions and measured costs can be used. Replace censoring/resolution/convergence annotations by the amendment-2 columns; do not overwrite historical flags.' if not failed else 'Keep existing measured errors, but do not publish amended convergence claims for affected configurations until the failed V1 checks have been discussed.'),
        'E10a/E10b/E10c have not been run in this first stage. E12 remains optional and not authorized.']
    (out/'R1_R2_R3_V1_NOTE_EN.md').write_text('\n\n'.join(note)+'\n',encoding='utf-8')


def run(directory=None):
    source,out=prepare(directory)
    if not (out/'R1_root_cause.json').exists():raise RuntimeError('Run the CPU R1/R2 cell first')
    lock=out/'diagnostic.lock'
    clear_stale_lock(lock,out)
    write_json(lock,dict(pid=os.getpid(),created=psutil.Process().create_time()))
    try:
        require_clear_host(out,filename='amend2_host_preflight.json')
        limits=threadpool_limits(limits=8)
        torch.set_num_threads(8);torch.set_default_dtype(torch.float64)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        tau=floors(source,out)
        results=[]
        for spec in selection(source,out):
            pause(out);results.append(verify_case(source,out,spec))
            pd.DataFrame(results).to_csv(out/'V1_verification.csv',index=False)
        require_clear_host(out,filename='amend2_host_preflight.json')
        results=pd.DataFrame(results);failed,summary=classify(source,out,tau,results)
        notes(source,out,tau,results,summary,failed)
        delivery(source,'R3','partial' if failed else 'delivered','V1 gate failed for '+','.join(failed) if failed else 'Measured GPU floors and amended flags; original strict flags retained')
        delivery(source,'V1','partial' if failed else 'delivered',f"{int(results['pass'].sum())}/7 stability checks pass; no official solution replaced")
        write_json(out/'progress.json',dict(protocol='review-v8-paper1-cp6-amend2-20261017',
            status='phase1_complete' if not failed else 'phase1_hold_V1_failed',stage='R1_R3_V1_complete',
            pid=os.getpid(),recorded_utc=datetime.now(timezone.utc).isoformat(),
            V1_passed=not failed,E10_unlocked=not failed))
        archive_records(source,out)
    except InterruptedError:
        progress(out,'paused');raise
    finally:lock.unlink(missing_ok=True)
    refresh_manifest(out);refresh_manifest(source)


def launch(directory=None):
    source,out=prepare(directory)
    require_clear_host(out,filename='amend2_host_preflight.json')
    clear_stale_lock(out/'diagnostic.lock',out)
    (out/'STOP_AMEND2').unlink(missing_ok=True)
    env=os.environ.copy();env.update(PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8')
    with (out/'logs/R3_V1.log').open('a',encoding='utf-8') as log:
        child=subprocess.Popen([sys.executable,'-X','utf8',str(ROOT/'cp6_amend2_gpu.py'),'run','--directory',str(source)],
            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    write_json(out/'launch.json',dict(pid=child.pid,python=sys.executable,training=False))
    time.sleep(3)
    if child.poll() is not None:raise RuntimeError('Diagnostics exited; inspect amendment2/logs/R3_V1.log')
    print('R3/V1 diagnostics started; no training. Use Status for actual progress.')
    return child.pid


def clear_stale_lock(lock,out):
    if not lock.exists():return
    saved=read_json(lock)
    try:
        process=psutil.Process(saved['pid'])
        if abs(process.create_time()-saved['created'])<1:
            raise RuntimeError('Diagnostics are already running; do not launch twice')
    except psutil.NoSuchProcess:pass
    write_json(out/'diagnostics'/f'stale_lock_{time.time_ns()}.json',saved)
    lock.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('run','launch'));p.add_argument('--directory');a=p.parse_args()
    try:
        run(a.directory) if a.action=='run' else launch(a.directory)
    except Exception:
        _,out=prepare(a.directory)
        write_json(out/'diagnostic_error.json',dict(error=traceback.format_exc(),recorded_utc=datetime.now(timezone.utc).isoformat()))
        raise
