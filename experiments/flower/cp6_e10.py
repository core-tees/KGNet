"""Amendment 2 E10: conformance-gated classical GPU comparison, no training."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

import numpy as np
import pandas as pd
import psutil
import torch
from threadpoolctl import threadpool_limits

from cp6_driver import ROOT,MATERIALS,prepare_run,read_json,write_json,sha256,refresh_manifest
from cp6_amend2_records import prepare,read,delivery,D,Resolution,correct_loads,correct_points,add_stat
from cp6_amend2_gpu import floor_metrics
from cp6_amend2_classical import ClassicalLaplace,InvalidSourceLayout,V
from cp6_preflight import require_clear_host
sys.path.insert(0,str(MATERIALS))
from cp6_kgnetv import KGNetV,rel_l2,masked_green_error
from cp6_reference import SWReference,REF_FACTOR

POOLS={'B1-V':(16,32,64,128,256),'M-V':(32,64,128,256,512)}
ETAS=(.5,1.,2.,3.,4.)


class Paused(Exception):
    pass


def setup(directory=None):
    source,out=prepare(directory)
    state=read_json(out/'progress.json')
    if not state.get('V1_passed') or not read(out/'V1_verification.csv')['pass'].all():
        raise RuntimeError('R1-R3/V1 must pass before E10')
    for name in ('e10_cases','e10_cold','e10_references','timings','e10_predictions'):
        (out/name).mkdir(exist_ok=True)
    D.BOX=tuple(read_json(source/'g0_selected.json')['box_bounds'])
    return source,out


def progress(out,stage,**values):
    write_json(out/'e10_progress.json',dict(status='running',stage=stage,pid=os.getpid(),
        recorded_utc=datetime.now(timezone.utc).isoformat(),**values))


def pause(out):
    if (out/'STOP_E10').exists():raise Paused('Pause requested; completed references/configurations are retained')


def host(out):
    try:require_clear_host(out,filename='e10_host_preflight.json')
    except RuntimeError as error:raise Paused(str(error)) from error


def cleanup():
    gc.collect();torch.cuda.empty_cache()


def solver(op):
    return KGNetV(op.M,op.S0_apply,op.corrector0,device='cuda',dtype=torch.float64,
                  rtol=1e-8,restart=50,max_iter=400)


def ref_arrays(out,coef,M,box,prefix,loads,xi,Mref):
    """Only requested E10 scoring references; never a timed comparison method."""
    file=out/'e10_references'/f'{prefix}_{coef.name}_M{M}_R{Mref}.npz'
    if file.exists():
        with np.load(file) as data:return {k:data[k] for k in data.files}
    old=D.BOX;D.BOX=tuple(box)
    try:
        progress(out,'E10_reference',coefficient=coef.name,M=M,M_ref=Mref,prefix=prefix)
        system=SWReference(Mref).factor(coef)
        U=[];C=[]
        for i,f in enumerate(loads):
            pause(out);U.append(system.restrict(system.solve_load(f),M))
        for i,p in enumerate(xi):
            pause(out);C.append(system.restrict(system.solve_corrector(p),M))
            if i==0 or (i+1)%25==0:progress(out,'E10_reference_sources',coefficient=coef.name,M=M,prefix=prefix,complete=i+1,total=len(xi))
        pts,mask,_=D.cell_grid(M)
        result=dict(loads=np.asarray(U),sources=np.asarray(C),xi=np.asarray(xi),receivers=pts[mask.ravel()],box=np.asarray(box))
        temporary=file.with_suffix('.tmp')
        with temporary.open('wb') as stream:np.savez_compressed(stream,**result)
        temporary.replace(file)
        del system;gc.collect()
        return result
    finally:D.BOX=old


def conformance_compare(expected,actual):
    rows=[]
    for field,e in expected.items():
        a=actual[field]
        for key in ('iters_load','iters_src','ref_res_load','ref_res_corr','err_load','err_corr','masked','relres'):
            av=np.atleast_1d(a[key]);ev=np.atleast_1d(e[key])
            assert av.shape==ev.shape
            for i,(x,y) in enumerate(zip(av,ev)):
                if key.startswith('iters'):passed=bool(x==y);rule='identical'
                elif key.startswith('ref_res'):passed=bool(abs(x-y)<=1e-6*abs(y));rule='relative <= 1e-6'
                elif key=='relres':passed=bool(np.isfinite(x) and x<=1e-8);rule='actual <= 1e-8'
                else:passed=bool(abs(x-y)<=1e-8);rule='absolute <= 1e-8'
                rows.append(dict(field=field,quantity=key,index=i,expected=y,actual=x,
                    absolute_difference=float(abs(x-y)),criterion=rule,passed=passed))
    return pd.DataFrame(rows)


def conformance(source,out):
    file=out/'e10a_conformance.json'
    port_hash=sha256(ROOT/'cp6_amend2_classical.py')
    if file.exists():
        result=read_json(file)
        if result['port_sha256']!=port_hash:raise RuntimeError('Classical port changed since conformance; retain and archive the old attempt before a new run')
        return result['passed']
    delivery(source,'E10a','partial','GPU conformance running; no test-set selection allowed before PASS')
    old=D.BOX;D.BOX=D.DEFAULT_BOX
    op=ClassicalLaplace(64,256,2.,box=D.DEFAULT_BOX);kv=solver(op)
    coefs=[D.H_poly(1.),D.H_osc(.6),D.H_random(1.,.25,7),D.H_random(2.,.1,7)]
    loads=[D.jcp_load]+[lambda x,L=L:D.eval_load(L,x) for L in D.test_loads()[:4]]
    actual={}
    try:
        for coef in coefs:
            pause(out)
            ref=ref_arrays(out,coef,64,D.DEFAULT_BOX,'conformance',loads,D.JCP_SOURCES,REF_FACTOR[64][0]*64)
            check=ref_arrays(out,coef,64,D.DEFAULT_BOX,'conformance',loads,D.JCP_SOURCES,REF_FACTOR[64][1]*64)
            kv.set_coefficient(coef)
            F=np.stack([f(kv.X) for f in loads])
            u,it,rr=kv.solve_loads(F);C,ic,rc=kv.solve_sources(D.JCP_SOURCES)
            u,it,rr,C,ic=[a.cpu().numpy() for a in (u,it,rr,C,ic)]
            actual[coef.name]=dict(coef=coef.name,ref_res_load=float(rel_l2(check['loads'],ref['loads']).max()),
                ref_res_corr=float(rel_l2(check['sources'],ref['sources']).max()),
                err_load=rel_l2(u,ref['loads']).tolist(),iters_load=it.tolist(),relres=float(rr.max()),
                err_corr=rel_l2(C,ref['sources']).tolist(),iters_src=ic.tolist(),
                masked=[masked_green_error(C[j],ref['sources'][j],kv.X,p,coef.s(kv.X),float(coef.s(p[None])[0])) for j,p in enumerate(D.JCP_SOURCES)])
            write_json(out/'e10a_actual_scores.json',actual)
        expected=read_json(MATERIALS/'cp6_conformance_expected.json')
        comparison=conformance_compare(expected,actual)
        comparison.to_csv(out/'e10a_conformance_comparison.csv',index=False)
        result=dict(passed=bool(comparison.passed.all()),criterion='checkpoint6_amendment_1',
            port_sha256=port_hash,expected_sha256=sha256(MATERIALS/'cp6_conformance_expected.json'),
            default_box=list(D.DEFAULT_BOX),M=64,N_s=256,eta=2.,device='cuda',dtype='float64',
            checks=len(comparison),failed_checks=int((~comparison.passed).sum()),
            max_error_score_absolute_difference=float(comparison.loc[comparison.quantity.isin(['err_load','err_corr','masked']),'absolute_difference'].max()),
            operator=op.description(),actual=actual,expected_values_modified=False)
        write_json(file,result)
        delivery(source,'E10a','delivered' if result['passed'] else 'partial',
            'GPU implementation agrees under amendment 1' if result['passed'] else 'Conformance failed; E10b/E10c locked, no tolerance relaxation')
        return result['passed']
    finally:
        D.BOX=old;del kv,op;cleanup()


def tuning_reference(out,M):
    load=D.load_family(1,D.SEED_TUNING)[0]
    xi=D.sample_interior(200,np.random.default_rng(D.SEED_TUNING))
    return ref_arrays(out,D.H_poly(1.),M,D.BOX,'tuning',
        [lambda x:D.eval_load(load,x)],xi,960 if M==64 else 1152)


def tag(M,Ns,eta):
    return f'M{int(M)}_Ns{int(Ns)}_eta{float(eta):g}'


def tune(source,out):
    lockfile=out/'e10_eta_lock.json'
    if lockfile.exists():return read_json(lockfile)
    delivery(source,'E10b','partial','Tuning eta for all pools before any H1 test evaluation')
    rows=[];locks=[]
    for M in (64,128):
        ref=tuning_reference(out,M);load=D.load_family(1,D.SEED_TUNING)[0]
        for method,pool in POOLS.items():
            for Ns in pool:
                candidates=[]
                for eta in ETAS:
                    pause(out);key=method.replace('-','')+'_'+tag(M,Ns,eta)
                    file=out/'e10_cases'/('tune_'+key+'.json')
                    if file.exists():row=read_json(file)
                    else:
                        progress(out,'E10b_tuning',method=method,M=M,N_s=Ns,eta=eta)
                        row=dict(method=method,M=M,N_s=Ns,eta=eta,stage='tuning',test_used=False)
                        try:
                            op=ClassicalLaplace(M,Ns,eta);kv=solver(op);kv.set_coefficient(D.H_poly(1.))
                            if method=='B1-V':
                                u,it,rr=kv.solve_loads(D.eval_load(load,kv.X)[None])
                                error=float(rel_l2(u.cpu().numpy(),ref['loads'])[0]);p95=np.nan
                            else:
                                C,it,rr=kv.solve_sources(ref['xi'],batch=100)
                                errors=rel_l2(C.cpu().numpy(),ref['sources']);error=float(np.median(errors));p95=float(np.quantile(errors,.95))
                            row.update(op.description(),tuning_error=error,tuning_p95=p95,status='ok',
                                gmres_iteration_max=int(it.max()),true_residual_max=float(rr.max()))
                        except Paused:raise
                        except InvalidSourceLayout as e:row.update(status='invalid_layout',valid_layout=False,error=str(e))
                        except Exception:row.update(status='failed',error=traceback.format_exc())
                        finally:
                            op=kv=None;cleanup()
                        write_json(file,row)
                    rows.append(row)
                    if row['status']=='ok' and np.isfinite(row['tuning_error']):candidates.append(row)
                    pd.DataFrame(rows).to_csv(out/'e10_tuning_sweep.csv',index=False)
                if candidates:
                    best=min(candidates,key=lambda r:(r['tuning_error'],r['eta']))
                    locks.append(dict(method=method,M=M,N_s=Ns,eta=best['eta'],tuning_error=best['tuning_error'],
                        test_used=False,criterion='minimum tuning load error' if method=='B1-V' else 'minimum tuning corrector median'))
                else:
                    locks.append(dict(method=method,M=M,N_s=Ns,status='no_valid_successful_tuning_configuration',test_used=False))
    # This global lock is written only after every tuning choice is fixed.
    write_json(lockfile,locks);return locks


def cold_worker(source,out,M,Ns,eta,repeat):
    torch.cuda.init();torch.cuda.synchronize()
    op=ClassicalLaplace(M,Ns,eta)
    row=dict(op.description(),repeat=repeat,pid=os.getpid(),cold_process=True,
        process_creation=psutil.Process().create_time(),
        A_scope='MFS assembly, column scaling, SVD/pseudoinverse, receiver basis, trace stencil, FFT kernel; excludes process/import/context startup',
        code_sha256=sha256(ROOT/'cp6_amend2_classical.py'))
    write_json(out/'e10_cold'/f'{tag(M,Ns,eta)}_r{repeat}.json',row)


def offline(source,out,M,Ns,eta):
    rows=[]
    for repeat in range(3):
        pause(out);file=out/'e10_cold'/f'{tag(M,Ns,eta)}_r{repeat}.json'
        if not file.exists():
            host(out)
            with (out/'logs'/f'e10_cold_{tag(M,Ns,eta)}_r{repeat}.log').open('a',encoding='utf-8') as stream:
                job=subprocess.run([sys.executable,'-X','utf8',str(ROOT/'cp6_e10.py'),'cold','--directory',str(source),
                    '--M',str(M),'--Ns',str(Ns),'--eta',str(eta),'--repeat',str(repeat)],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            if job.returncode:raise RuntimeError(f'Cold worker failed: {file.name}; see its log')
        rows.append(read_json(file))
        if rows[-1]['code_sha256']!=sha256(ROOT/'cp6_amend2_classical.py'):
            raise RuntimeError('Cold record belongs to a different port version; retain/archive it before rerunning')
    values=np.array([r['build_wall_s'] for r in rows])
    np.save(out/'timings'/f'E10_A_{tag(M,Ns,eta)}.npy',values)
    return dict(A=float(np.median(values)),A_q25=float(np.quantile(values,.25)),A_q75=float(np.quantile(values,.75)),
        A_cold_processes=3,A_scope=rows[0]['A_scope'],A_pids=[r['pid'] for r in rows])


def timing(fn,count,out,key):
    host(out)
    def invoke():
        return tuple(a.detach().cpu().numpy() for a in fn())
    for _ in range(3):pause(out);invoke()
    values=[];torch.cuda.reset_peak_memory_stats()
    for repeat in range(20):
        pause(out);torch.cuda.synchronize();start=time.perf_counter();invoke();torch.cuda.synchronize()
        values.append(time.perf_counter()-start)
        if repeat==0 or (repeat+1)%5==0:progress(out,'E10_online_timing',key=key,repeat=repeat+1,batch=count,batch_seconds=values[-1])
    values=np.asarray(values)
    try:host(out)
    except Paused:
        np.save(out/'timings'/f'{key}_interference_unaccepted_batch_s.npy',values)
        raise
    np.save(out/'timings'/f'{key}_batch_s.npy',values)
    return dict(b=float(np.median(values)/count),b_q25=float(np.quantile(values,.25)/count),
        b_q75=float(np.quantile(values,.75)/count),timing_batch_size=count,warmups=3,timing_repeats=20,
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),peak_reserved_bytes=int(torch.cuda.max_memory_reserved()),
        timing_scope='host-to-host, all GMRES iterations and input/output transfers; excludes scoring/reference/I/O')


def evaluate(source,out,spec,coefficient=None,cross=False,shared=None):
    method=spec['method'];M=int(spec['M']);Ns=int(spec['N_s']);eta=float(spec['eta'])
    coef=coefficient or D.H_poly(1.)
    key=('cross_' if cross else 'test_')+method.replace('-','')+'_'+tag(M,Ns,eta)+'_'+coef.name
    file=out/'e10_cases'/(key+'.json')
    if file.exists():return read_json(file)
    pause(out);progress(out,'E10c_field' if cross else 'E10b_test',method=method,M=M,N_s=Ns,eta=eta,field=coef.name)
    costs=shared[2] if shared is not None else offline(source,out,M,Ns,eta)
    row=dict(spec,stage='E10c' if cross else 'test',field=coef.name,family=coef.meta['family'],parameters=json.dumps(coef.meta,sort_keys=True),**costs)
    if cross:
        row.update(matches_accuracy=None,matched=None,selection_reason='Fixed H1-selected configuration; no reselection on other fields')
    op=kv=None
    try:
        if shared is None:op=ClassicalLaplace(M,Ns,eta);kv=solver(op)
        else:op,kv=shared[:2]
        torch.cuda.synchronize();start=time.perf_counter();kv.set_coefficient(coef);torch.cuda.synchronize()
        coefficient_setup=time.perf_counter()-start
        a=coef.a(op.X);q=coef.q(op.X)
        row.update(op.description(),a_coef=coefficient_setup,n_receivers=len(op.X),
            configuration=f'classical_Ns{Ns}_eta{eta:g}',a_min=float(a.min()),a_max=float(a.max()),
            contrast=float(a.max()/a.min()),q_inf_over_lambda1=float(np.abs(q).max()/D.LAMBDA1))
        if shared is not None:row.update(operator_instance_id=id(op),per_field_operator_rebuilt=False,operator_builds_in_stage=1)
        with np.load(source/'e1_references'/f'{coef.name}_M{M}_reference.npz') as data:
            ref={k:data[k] for k in data.files}
        if not np.array_equal(op.X,ref['receivers']):raise ValueError('Classical and KGNet/reference receivers differ')
        if method=='B1-V':
            count=10 if coef.meta['family']=='H4' else 50
            F=np.stack([D.eval_load(L,op.X) for L in D.test_loads()[:count]])
            u,it,rr=kv.solve_loads(F);u,it,rr=[a.cpu().numpy() for a in (u,it,rr)]
            jcp,jit,jrr=kv.solve_loads(D.jcp_load(op.X)[None]);jcp,jit,jrr=[a.cpu().numpy() for a in (jcp,jit,jrr)]
            errors=rel_l2(u,ref['loads'][:count]);jcp_error=float(rel_l2(jcp[0],ref['jcp_load']))
            if not np.isfinite(errors).all() or not np.isfinite(jcp_error):raise FloatingPointError('Nonfinite classical load error')
            row.update(E_mean=float(errors.mean()),E_median=float(np.median(errors)),E_max=float(errors.max()),
                E_mean_raw=float(errors.mean()),E_median_raw=float(np.median(errors)),E_max_raw=float(errors.max()),E_jcp_load_raw=jcp_error,
                E_jcp_load=jcp_error,load_samples=count)
            details=pd.DataFrame(dict(field=coef.name,M=M,load_id=np.arange(count),err_raw=errors,iterations=it,final_residual=rr))
            details=correct_loads(details,Resolution(source,out))
            details.to_csv(out/'e10_cases'/(key+'_perload.csv'),index=False)
            for label,fn in (('mean',np.mean),('median',np.median),('max',np.max)):
                add_stat(row,'E_'+label,row['E_'+label],details.rho_load,fn)
            row.update(timing(lambda:kv.solve_loads(F),count,out,'E10_'+key))
            np.savez_compressed(out/'e10_predictions'/(key+'.npz'),u=u,u_jcp=jcp[0],errors=errors)
            all_it=np.r_[it,jit];all_rr=np.r_[rr,jrr]
        else:
            xi=ref['source_coordinates'];parts=[];its=[];rrs=[]
            for first in range(0,len(xi),100):
                pause(out);a,b,c=kv.solve_sources(xi[first:first+100],batch=100)
                parts.append(a.cpu().numpy());its.append(b.cpu().numpy());rrs.append(c.cpu().numpy())
                progress(out,'E10b_sources',key=key,complete=min(first+100,len(xi)),total=len(xi))
            C=np.concatenate(parts);all_it=np.concatenate(its);all_rr=np.concatenate(rrs)
            error=rel_l2(C,ref['sources'])
            if not np.isfinite(error).all():raise FloatingPointError('Nonfinite classical corrector error')
            sx=coef.s(op.X)
            masked=np.array([masked_green_error(a,b,op.X,p,sx,float(coef.s(p[None])[0])) for a,b,p in zip(C,ref['sources'],xi)])
            distance=D.distance_to_boundary(xi);sel=ref['source_labels']=='test'
            details=pd.DataFrame(dict(field=coef.name,M=M,source_id=np.arange(len(xi)),source_type=ref['source_labels'],
                x=xi[:,0],y=xi[:,1],distance_to_boundary=distance,err_corrector_raw=error,err_masked_raw=masked,iterations=all_it,final_residual=all_rr))
            details=correct_points(details,Resolution(source,out));details.to_csv(out/'e10_cases'/(key+'_persource.csv'),index=False)
            for kind,values in (('corrector',error),('masked',masked)):
                for name,fn in (('median',np.median),('p95',lambda x:np.quantile(x,.95)),('mean',np.mean),('max',np.max)):
                    stat=float(fn(values[sel]));row[f'err_{kind}_{name}']=stat
                    add_stat(row,f'err_{kind}_{name}',stat,details.loc[sel,'rho_'+kind],fn)
            row['source_samples']=int(sel.sum())
            row.update(timing(lambda:kv.solve_sources(xi[:100],batch=100),100,out,'E10_'+key))
            np.savez_compressed(out/'e10_predictions'/(key+'.npz'),corrector=C,xi=xi,corrector_errors=error,masked_errors=masked)
        good=all_it[all_it>=0]
        row.update(status='ok',projected_residual_met=bool((all_it>=0).all()),negative_iteration_flags=int((all_it<0).sum()),
            gmres_iterations_median=float(np.median(good)) if len(good) else np.nan,
            gmres_iterations_max=int(good.max()) if len(good) else -1,
            gmres_final_residual_max=float(all_rr.max()),rtol=1e-8,restart=50,max_iter=400)
    except Paused:raise
    except Exception:row.update(status='failed',error=traceback.format_exc())
    finally:
        if shared is None:op=kv=None;cleanup()
    write_json(file,row);return row


def choose(rows,method,M,target):
    valid=[r for r in rows if r.get('status')=='ok' and r['method']==method and r['M']==M]
    if not valid:return dict(method=method,M=M,status='failed',matched=False,reason='No successful test candidate')
    for r in valid:
        r['matches_accuracy']=bool(r['E_mean']<=target['mean']) if method=='B1-V' else bool(r['err_corrector_median']<=target['median'] and r['err_corrector_p95']<=target['p95'])
    matched=[r for r in valid if r['matches_accuracy']]
    if matched:
        dominating=[r for r in matched if all(r['A']<=s['A'] and r['b']<=s['b'] for s in matched)]
        pool=dominating or matched
        chosen=min(pool,key=lambda r:(r['A']+1000*r['b'],r['N_s'],r['eta']))
        reason='No worse than all matching candidates in A and b' if dominating else 'Minimum A+1000*b among accuracy-matching candidates'
    else:
        chosen=min(valid,key=lambda r:(r['E_mean'],r['A']+1000*r['b'])) if method=='B1-V' else min(valid,key=lambda r:(r['err_corrector_median'],r['err_corrector_p95'],r['A']+1000*r['b']))
        reason='No matching candidate: most accurate measured candidate reported'
    return dict(chosen,matched=bool(matched),selection_reason=reason)


def measure_classical_floor(source,out,spec):
    M,Ns,eta=int(spec['M']),int(spec['N_s']),float(spec['eta'])
    file=out/'e10_cases'/('floor_'+tag(M,Ns,eta)+'.json')
    if file.exists():return read_json(file)
    op=ClassicalLaplace(M,Ns,eta);kv=solver(op);rng=np.random.default_rng(20261017)
    v=kv.t(rng.normal(size=(1,len(op.X))));w=kv.t(rng.normal(size=(1,len(op.X))))
    rows=[]
    for coef in (D.H_poly(1.),D.H_osc(.6),D.H_random(2.,.1,D.SEED_H4_TEST*100+50)):
        kv.set_coefficient(coef)
        with torch.no_grad():
            a=[kv._matvec(v).cpu().numpy()[0] for _ in range(10)]
            b=kv._matvec(w).cpu().numpy()[0];c=kv._matvec(v+w).cpu().numpy()[0]
        rep,add,_=floor_metrics(a,b,c);rows.append(dict(field=coef.name,phi_rep=rep,phi_add=add,applications=10,seed=20261017))
    floor=max(r['phi_rep'] for r in rows);result=dict(M=M,N_s=Ns,eta=eta,phi_max=floor,tau=max(1e-6,5*floor),fields=rows)
    write_json(file,result);del op,kv;cleanup();return result


def match(source,out,rows):
    selected=[];table=[];floors=[]
    loads=read(out/'e2_kgnetv_loads.csv');points=read(out/'e3_kgnetv_sources.csv')
    for method in ('B1-V','M-V'):
        for M in (64,128):
            k=(loads if method=='B1-V' else points)
            k=k[k.configuration.eq('accurate')&k.field.eq('H1')&k.M.eq(M)].iloc[0]
            target={'mean':float(k.E_mean_raw)} if method=='B1-V' else {'median':float(k.err_corrector_overall_median_raw),'p95':float(k.err_corrector_overall_p95_raw)}
            chosen=choose(rows,method,M,target);selected.append(chosen)
            if chosen.get('status')!='ok':continue
            floor=measure_classical_floor(source,out,chosen);floors.append(floor)
            chosen['tau']=floor['tau'];chosen['converged_amend2']=bool(chosen['projected_residual_met'] and chosen['gmres_final_residual_max']<=floor['tau'])
            table.append(dict(load='distributed' if method=='B1-V' else 'point',domain='flower (H1)',M=M,
                KGNet_configuration='accurate',KGNet_q=int(k.q),KGNet_K=int(k.K),
                KGNet_error=float(k.E_mean_raw if method=='B1-V' else k.err_corrector_overall_median_raw),
                KGNet_p95=np.nan if method=='B1-V' else float(k.err_corrector_overall_p95_raw),KGNet_A=float(k.A),KGNet_b=float(k.b),KGNet_a_coef=float(k.a_coef),
                classical_method=method,N_s=chosen['N_s'],eta=chosen['eta'],
                classical_error=chosen['E_mean'] if method=='B1-V' else chosen['err_corrector_median'],
                classical_p95=np.nan if method=='B1-V' else chosen['err_corrector_p95'],
                KGNet_error_display_amend2=k.E_mean_display_amend2 if method=='B1-V' else k.err_corrector_overall_median_display_amend2,
                classical_error_display_amend2=chosen['E_mean_display_amend2'] if method=='B1-V' else chosen['err_corrector_median_display_amend2'],
                classical_p95_display_amend2=None if method=='B1-V' else chosen['err_corrector_p95_display_amend2'],
                classical_A=chosen['A'],classical_b=chosen['b'],classical_a_coef=chosen['a_coef'],
                matched=chosen['matched'],selection_reason=chosen['selection_reason'],
                classical_tau=floor['tau'],classical_converged_amend2=chosen['converged_amend2'],
                classical_retained_rank=chosen['retained_rank'],classical_persistent_bytes=chosen['persistent_bytes'],
                device='NVIDIA RTX 3070 Laptop GPU',precision='float64',finite_difference_method=False))
    write_json(out/'e10_selected.json',selected)
    floor_rows=[dict(M=f['M'],N_s=f['N_s'],eta=f['eta'],tau=f['tau'],**r) for f in floors for r in f['fields']]
    pd.DataFrame(floor_rows).to_csv(out/'e10_classical_operator_floor.csv',index=False)
    pd.DataFrame(table).to_csv(out/'e10_table8_rows.csv',index=False)
    return selected


def scan(source,out):
    locks=tune(source,out);rows=[]
    for spec in locks:
        pause(out)
        if spec.get('status'):
            rows.append(dict(spec,stage='test',valid_layout=False));continue
        rows.append(evaluate(source,out,spec))
        tuning=read(out/'e10_tuning_sweep.csv')
        pd.concat([tuning,pd.DataFrame(rows)],ignore_index=True).to_csv(out/'e10_classical_sweep.csv',index=False)
    selected=match(source,out,rows)
    pd.concat([read(out/'e10_tuning_sweep.csv'),pd.DataFrame(rows)],ignore_index=True).to_csv(out/'e10_classical_sweep.csv',index=False)
    complete=len([r for r in selected if r.get('status')=='ok'])==4
    delivery(source,'E10b','delivered' if complete else 'partial',
        'Four matched-or-explicitly-unmatched Table 8 rows; all pool records and timing arrays retained' if complete else 'Some Table 8 rows unavailable; failures retained')
    return selected


def all_fields(source,out,selected):
    chosen=next((r for r in selected if r['method']=='B1-V' and r['M']==64 and r.get('status')=='ok'),None)
    if chosen is None:
        delivery(source,'E10c','partial','No successful B1-V M64 selection; cannot invent a cross-field configuration');return
    floor=measure_classical_floor(source,out,chosen);rows=[]
    costs=offline(source,out,64,int(chosen['N_s']),float(chosen['eta']))
    op=ClassicalLaplace(64,int(chosen['N_s']),float(chosen['eta']));kv=solver(op)
    try:
        for coef in D.all_test_coefficients():
            pause(out);r=evaluate(source,out,chosen,coefficient=coef,cross=True,shared=(op,kv,costs))
            if r.get('status')=='ok':r.update(tau=floor['tau'],converged_amend2=bool(r['projected_residual_met'] and r['gmres_final_residual_max']<=floor['tau']))
            rows.append(r);pd.DataFrame(rows).to_csv(out/'e10c_classical_all_fields.csv',index=False)
    finally:del op,kv;cleanup()
    delivery(source,'E10c','delivered','All 30 prescribed coefficient fields attempted with one fixed B1-V M64 operator configuration; no reselection')


def report(source,out):
    from summarize_checkpoint6 import markdown
    table=read(out/'e10_table8_rows.csv') if (out/'e10_table8_rows.csv').exists() else pd.DataFrame()
    lines=['# Checkpoint 6 amendment 2: final delivery','',
        'R1-R3 and V1 passed. Existing KGNet predictions, raw errors and timings remain unchanged. Corrected annotations and previous _v1 tables are retained. See R1_R2_R3_V1_NOTE_EN.md.',
        'The E10 GPU port uses the supplied fundamental solution, rectangular self-cell average, 4x4 trace with two ghost cells, fold-over check and column-scaled SVD cutoff 1e-12. The supplied Liouville/GMRES equations and settings are unchanged. No finite-difference comparison method or B2c change was introduced.',
        'Eta is selected for each source count only on the prescribed H1 tuning data, globally locked before any test error or timing selects a Table 8 row. All attempted layouts and failed configurations remain in the sweep.',
        'Classical A is the median of three distinct cold processes: assembly, column scaling, SVD/pseudoinverse, evaluation basis, trace stencil and FFT kernel. Imports/process/CUDA context startup and analytic shared geometry-table import are excluded, as in the existing cold-fit protocol. No field-specific inverse or full N-by-N Green operator is precomputed.',
        'Online b is host-to-host, 3 warmups and 20 synchronized timed batches, 50 H1 loads or 100 sources. All GMRES iterations and query-dependent boundary coefficients are included. The provided point-source interface returns its corrector to host before the unchanged KGNetV layer transfers it back; this applies to both KGNet and the classical adapter and is timed.',
        'A is shared offline preparation, a_coef is separate coefficient setup, b is amortized per case within the prescribed batch. KGNet A includes its original all-grid plan scope; classical A prepares the grid of its Table 8 row. Reported memory is persistent operator tensor storage plus measured peak device allocation, not reference caches.',
        '## Table 8 rows','',markdown(table) if len(table) else 'No rows available: see conformance/status records.',
        'The matching rule is the prescribed simultaneous A/b dominator if one exists; otherwise minimum A+1000*b among accuracy-matching candidates. Point-source matching requires BOTH median and 95th-percentile corrector errors to be no larger than KGNet. A nonmatching most-accurate fallback is explicitly marked matched=False.',
        '## Reuse statement','',
        'The classical Liouville/GMRES layer also reuses one Laplace operator across coefficient fields. Reuse therefore distinguishes KGNet-V from the tested learned baselines, not from this classical construction. No universal lower-cost or higher-accuracy claim against classical solvers is made.',
        'E12 remains optional and not authorized. E10 tuning/scoring reference solves are reference generation only, not an added FDM method row.',
        'Raw and amended original records are not overwritten. Source code, protocols, conformance checks, eta locks, cold-process records, timing arrays and failures are retained inside amendment2/.']
    (out/'AMENDMENT2_FINAL_REPORT_EN.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    failures=[]
    for file in (out/'e10_cases').glob('*.json'):
        r=read_json(file)
        if r.get('status')=='failed':failures.append(dict(file=file.name,method=r.get('method'),M=r.get('M'),N_s=r.get('N_s'),eta=r.get('eta'),field=r.get('field'),error=r.get('error')))
    pd.DataFrame(failures,columns=['file','method','M','N_s','eta','field','error']).to_csv(out/'e10_failures.csv',index=False)


def run(directory=None):
    source,out=setup(directory)
    lock=out/'e10.lock';clear_lock(lock,out)
    write_json(lock,dict(pid=os.getpid(),created=psutil.Process().create_time()))
    limits=threadpool_limits(limits=8)
    torch.set_num_threads(8);torch.set_default_dtype(torch.float64)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    try:
        host(out)
        protocol=read_json(out/'protocol.json');protocol['E10']=dict(
            pools=POOLS,eta=list(ETAS),conformance='amendment1; no relaxed gate',test_used_for_eta=False,
            warmups=3,repeats=20,offline_cold_processes=3,E10c_authorized=True,E12_authorized=False,
            port_sha256=sha256(ROOT/'cp6_amend2_classical.py'))
        write_json(out/'protocol.json',protocol)
        passed=conformance(source,out)
        if not passed:
            write_json(out/'e10_progress.json',dict(status='blocked_conformance_failed',E10b_started=False,E10c_started=False))
            (out/'E10A_GATE_NOTE_EN.md').write_text('GPU conformance did not pass amendment 1. E10b/E10c were not started. Expected values and tolerances were not changed. See e10a_conformance_comparison.csv.\n',encoding='utf-8')
        else:
            selected=scan(source,out);all_fields(source,out,selected);report(source,out)
            state=read(source/'delivery_status.csv');items=state[state.item.isin(['R1','R2','R3','V1','E10a','E10b','E10c'])]
            write_json(out/'e10_progress.json',dict(status='amendment2_complete' if items.status.eq('delivered').all() else 'completed_with_pending_items',
                recorded_utc=datetime.now(timezone.utc).isoformat(),E12='not_run: optional, not authorized'))
        for pattern in ('cp6_e10.py','cp6_amend2_classical.py','test_cp6_e10.py','build_e10_notebook.py','Paper1_Checkpoint6_Amendment2_E10*.ipynb'):
            for file in ROOT.glob(pattern):shutil.copy2(file,out/'code'/file.name)
        shutil.copy2(source/'delivery_status.csv',out/'delivery_status_current.csv')
    finally:lock.unlink(missing_ok=True)
    refresh_manifest(out);refresh_manifest(source)
    archive=source.parent/(source.name+'_amendment2_summary.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for file in out.rglob('*'):
            if file.is_file() and file.suffix.lower() in ('.md','.csv','.json','.py','.ipynb','.npy'):
                z.write(file,'amendment2/'+file.relative_to(out).as_posix())


def clear_lock(lock,out):
    if not lock.exists():return
    old=read_json(lock)
    try:
        if abs(psutil.Process(old['pid']).create_time()-old['created'])<1:raise RuntimeError('E10 is already running; do not launch twice')
    except psutil.NoSuchProcess:pass
    write_json(out/'diagnostics'/f'e10_stale_lock_{time.time_ns()}.json',old);lock.unlink()


def launch(directory=None):
    source,out=setup(directory);host(out);clear_lock(out/'e10.lock',out)
    (out/'STOP_E10').unlink(missing_ok=True)
    env=os.environ.copy();env.update(PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8')
    with (out/'logs/E10.log').open('a',encoding='utf-8') as stream:
        child=subprocess.Popen([sys.executable,'-X','utf8',str(ROOT/'cp6_e10.py'),'run','--directory',str(source)],
            cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    write_json(out/'e10_launch.json',dict(pid=child.pid,python=sys.executable,stages=['E10a','E10b','E10c'],training=False))
    time.sleep(3)
    if child.poll() is not None:raise RuntimeError('E10 exited during startup; inspect amendment2/logs/E10.log')
    print('E10 launched. Conformance gates the tuning/matching and cross-field stages. No training.')
    return child.pid


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('run','launch','cold'))
    p.add_argument('--directory');p.add_argument('--M',type=int);p.add_argument('--Ns',type=int)
    p.add_argument('--eta',type=float);p.add_argument('--repeat',type=int);a=p.parse_args()
    try:
        if a.action=='run':run(a.directory)
        elif a.action=='launch':launch(a.directory)
        else:
            source,out=setup(a.directory);limits=threadpool_limits(limits=8)
            torch.set_num_threads(8);torch.set_default_dtype(torch.float64)
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            cold_worker(source,out,a.M,a.Ns,a.eta,a.repeat)
    except Paused as error:
        source,out=setup(a.directory);write_json(out/'e10_progress.json',dict(status='paused',reason=str(error)));sys.exit(75)
    except Exception:
        source,out=setup(a.directory);write_json(out/'e10_error.json',dict(error=traceback.format_exc()));raise
