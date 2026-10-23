"""Sequential CP6 continuation: residual audit, E4 evaluation, E5-E7, E8."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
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

from cp6_driver import ROOT,prepare_run,read_json,write_json,snapshot_code,refresh_manifest
from cp6_preflight import require_clear_host
from cp6_remaining_common import D,setup,progress,pause_check,PauseRequested,update_delivery

TASKS=('residual_audit','E4_evaluation','E5','E6','E7','E8')


def residual_audit(directory):
    """Supplementary floating-point diagnostic; never changes official GMRES/results."""
    from cp6_e23 import make_adapter
    from cp6_flower_runtime import cleanup
    rows=[]
    for role in ('accurate','cheap'):
        adapter,solver,spec=make_adapter(directory,role,128)
        rng=np.random.default_rng(20261023)
        v=rng.normal(size=(1,len(solver.X)));w=rng.normal(size=v.shape)
        a=adapter.S0_apply(v).cpu().numpy();b=adapter.S0_apply(v).cpu().numpy()
        c=adapter.S0_apply(w).cpu().numpy();d=adapter.S0_apply(v+w).cpu().numpy()
        rows.append(dict(configuration=role,M=128,
            repeat_relative_difference=float(np.linalg.norm(a-b)/np.linalg.norm(a)),
            addition_relative_difference=float(np.linalg.norm(d-a-c)/(np.linalg.norm(a)+np.linalg.norm(c))),
            max_abs_image_coefficient=float(adapter.model.alpha.abs().max()),
            diagnostic_only=True,official_GMRES_changed=False,official_results_changed=False))
        del adapter,solver;cleanup()
    pd.DataFrame(rows).to_csv(directory/'e23_operator_roundoff_diagnostic.csv',index=False)
    lines=['# E2/E3 execution and strict residual audit','',
        'The runs are complete, but completion is not a statement that every strict true-residual test passed.',
        'The supplied GMRES implementation, rtol=1e-8, restart=50 and max_iter=400 were not modified.','',
        '| Stage | Cases | Strict residual status ok | Nonconverged status | Maximum recomputed residual |',
        '|---|---:|---:|---:|---:|']
    for stage,file in (('E2','e2_kgnetv_loads.csv'),('E3','e3_kgnetv_sources.csv')):
        table=pd.read_csv(directory/file)
        lines.append(f"| {stage} | {len(table)} | {int(table.status.eq('ok').sum())} | {int(table.status.eq('nonconverged').sum())} | {table.gmres_final_residual_max.max():.9e} |")
    lines += ['',r'The stopping estimate is $r_{\mathrm{rec}}=\|\beta e_1-\bar H y\|/\|b\|$; the separately recomputed quantity is $r_{\mathrm{true}}=\|b-\widehat A x\|/\|b\|$, with $\widehat A v=v+\widehat S_0(qv)$.',
        'The provided routine stops using the projected residual/iteration flags; these quantities need not agree exactly in floating-point arithmetic.',
        'No query had a negative iteration flag. This is not evidence that every recomputed residual met 1e-8. The original nonconverged flags remain unchanged.',
        'The supplementary operator-repeat/additivity measurements quantify floating-point sensitivity, not a new solver or an automatic tolerance override.',
        'Any tighter true-residual stopping revision would require a separately labelled experiment; it is not silently substituted into the checkpoint tables.',
        '', 'E4 has no published numerical accuracy gate for Eq. (43). The checkpoint explicitly asks that failures be retained as rows; E4-E7 comparisons proceed with the frozen results and explicit residual flags.']
    (directory/'E23_RESIDUAL_AUDIT_EN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def merge_bands(directory):
    files=[directory/'e3_bands_kgnetv.csv',directory/'e4_bands.csv',directory/'e6_bands.csv']
    tables=[pd.read_csv(p) for p in files if p.exists()]
    if tables:
        pd.concat(tables,ignore_index=True).to_csv(directory/'e3_bands.csv',index=False)


def exclusions(directory):
    files=[p for p in (directory/'neural_jobs').glob('*_resume.pt')]
    files += [p for p in (directory/'models').glob('E[567]*_best.pt')]
    pd.DataFrame([dict(file=p.relative_to(directory).as_posix(),bytes=p.stat().st_size,
        reason='Neural weights/optimizer retained locally for resume; excluded from lightweight results delivery')
        for p in files],columns=['file','bytes','reason']).to_csv(directory/'excluded_checkpoints.csv',index=False)


def collect_failures(directory):
    records=[]
    for file in (directory/'neural_jobs').glob('*.json'):
        record=read_json(file)
        if record.get('status')=='failed':
            records.append(dict(item=file.stem,stage=record.get('stage'),kind='remaining_neural_failure',
                details=record.get('error'),current_status='failed'))
    for file in (directory/'remaining_cases').glob('TASK_*.json'):
        record=read_json(file)
        if record.get('status')=='failed':
            records.append(dict(item=file.stem,stage=record['task'],kind='remaining_stage_failure',
                details=record['log'],current_status='failed'))
    if records:
        file=directory/'failures.csv'
        previous=pd.read_csv(file) if file.exists() else pd.DataFrame()
        if 'kind' in previous:
            previous=previous[~previous.kind.isin(['remaining_neural_failure','remaining_stage_failure'])]
        pd.concat([previous,pd.DataFrame(records)],ignore_index=True).to_csv(file,index=False)


def report(directory):
    collect_failures(directory)
    state=pd.read_csv(directory/'delivery_status.csv')
    lines=['# Paper 1: checkpoint 6 continuation','',
        f"Updated (UTC): {datetime.now(timezone.utc).isoformat()}.",'',
        state.to_markdown(index=False) if __import__('importlib').util.find_spec('tabulate') else state.to_string(index=False),'',
        'E2/E3 have complete case records, not universal strict-residual passes. See E23_RESIDUAL_AUDIT_EN.md. No old result, fitted coefficient or stopping tolerance was replaced.',
        'Sun et al. is evaluated from its existing minimum-training-loss checkpoint. It is not trained again.',
        'Geo-FNO E5: six width/mode configurations plus two additional seeds of the validation-selected architecture (eight fits).',
        'Geo-FNO E6: one point-corrector fit. Geo-FNO-a E7: four configurations plus two additional seeds (six fits).',
        'All new networks start from epoch 1 unless resuming the matching model/optimizer/scheduler/RNG checkpoint. Test data are not used for selection or stopping.',
        'Every latent and physical network grid is M=64. All active physical output points participate in training/validation.',
        'Online times use three warmups, twenty host-to-host batches and CUDA synchronization. E6 includes source-bump encoding in its timed callable.',
        'Geo-FNO A includes the prescribed training-label generation. One fit per seed is used, with the median over the three selected seeds; the point-source task has one fit as requested.',
        'E9 is optional and remains not_run without a separate decision.',
        '', '## Preliminary time budget','',
        '| Work | Checkpoint estimate |','|---|---|',
        '| E4 evaluation | Part of the 6-7 h E4 evaluation/E5/E6 group |',
        '| E5 Geo-FNO distributed | 4-5 h |','| E6 Geo-FNO point corrector | about 1 h |',
        '| E7 coefficient-conditioned Geo-FNO | 4-6 h |',
        '| E8 plots / delivery | additional preparation and verification |','',
        'The workstation estimate before observing these fits is 12-24 GPU hours; this is not a measured completion guarantee. Live progress records include per-epoch throughput and a current-fit maximum-epoch estimate.']
    (directory/'REMAINING_CHECKPOINT6_NOTE_EN.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def execute_task(directory,task):
    directory=setup(directory);limits=threadpool_limits(limits=8)
    progress(directory,task)
    if task=='residual_audit':
        residual_audit(directory)
    elif task=='E4_evaluation':
        from cp6_sun_evaluation import run
        run(directory)
    elif task in ('E5','E6','E7'):
        from cp6_neural import run_stage
        run_stage(directory,task)
    else:
        from cp6_figures import run
        run(directory)
    merge_bands(directory);exclusions(directory);report(directory)


def run(directory):
    directory=setup(directory)
    lock=directory/'remaining.lock'
    if lock.exists():
        old=read_json(lock)
        if psutil.pid_exists(old['pid']):
            try:
                if abs(psutil.Process(old['pid']).create_time()-old['created'])<1:
                    raise RuntimeError('The remaining queue is already running')
            except psutil.NoSuchProcess:
                pass
        write_json(directory/'diagnostics'/f'remaining_stale_lock_{time.time_ns()}.json',old);lock.unlink()
    descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(descriptor)
    write_json(lock,dict(pid=os.getpid(),created=psutil.Process().create_time()))
    try:
        require_clear_host(directory,filename='remaining_host_preflight.json')
        protocol=read_json(directory/'protocol.json')
        protocol['E4_E8_continuation']=dict(order=list(TASKS),new_network_fits=15,
            Sun_retrained=False,GeoFNO_A='one fit per selected seed; median over three seeds',
            GeoFNO_point_A='one fit per CP6 E6',E9_authorized=False,
            GMRES_tolerance_changed=False,model_topology='Pinned official Geo-FNO with shared per-batch geometry',
            latent_grid_M=64,training_output_subsampling=False,all_case_failures_retained=True)
        write_json(directory/'protocol.json',protocol)
        for task in TASKS:
            pause_check(directory)
            record=directory/'remaining_cases'/f'TASK_{task}.json'
            if record.exists():
                continue
            require_clear_host(directory,filename='remaining_host_preflight.json')
            print(f'[CP6 remaining] starting {task}',flush=True)
            with (directory/'logs'/f'remaining_{task}.log').open('a',encoding='utf-8') as log:
                child=subprocess.run([sys.executable,'-X','utf8',str(ROOT/'cp6_remaining.py'),'task',
                    '--directory',str(directory),'--task',task],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if child.returncode==75 or (directory/'STOP_REMAINING').exists():
                raise PauseRequested('Queue paused after a saved epoch/case')
            result=dict(task=task,status='complete' if child.returncode==0 else 'failed',
                returncode=child.returncode,log=f'logs/remaining_{task}.log',
                completed_utc=datetime.now(timezone.utc).isoformat())
            write_json(record,result)
            if child.returncode:
                print(f'[CP6 remaining] {task} failed; record retained, continuing independent tasks',flush=True)
        merge_bands(directory);exclusions(directory);report(directory)
        snapshot_code(directory)
        vendor=directory/'code/vendor'
        vendor.mkdir(exist_ok=True)
        shutil.copy2(ROOT/'vendor/geofno_official.py',vendor/'geofno_official.py')
        state=pd.read_csv(directory/'delivery_status.csv')
        required=state[~state.item.eq('E9')]
        write_json(directory/'remaining_progress.json',dict(
            status='checkpoint6_complete' if required.status.eq('delivered').all() else 'queue_finished_with_pending_items',
            recorded_utc=datetime.now(timezone.utc).isoformat(),
            strict_residual_flags_preserved=True,E9_optional=True))
    finally:
        lock.unlink(missing_ok=True)
    refresh_manifest(directory)


def launch(directory=None):
    directory=setup(directory or prepare_run())
    require_clear_host(directory,filename='remaining_host_preflight.json')
    if (directory/'remaining.lock').exists():
        raise RuntimeError('A queue lock exists; inspect status before starting another process')
    (directory/'STOP_REMAINING').unlink(missing_ok=True)
    env=os.environ.copy();env.update(PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1',
        OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MPLBACKEND='Agg')
    with (directory/'logs/remaining_queue.log').open('a',encoding='utf-8') as stream:
        child=subprocess.Popen([sys.executable,'-X','utf8',str(ROOT/'cp6_remaining.py'),'run',
            '--directory',str(directory)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    write_json(directory/'remaining_launch.json',dict(pid=child.pid,python=sys.executable,tasks=list(TASKS)))
    time.sleep(3)
    if child.poll() is not None:
        raise RuntimeError('Queue exited during startup; inspect logs/remaining_queue.log')
    print('Remaining CP6 queue launched. Inspect Status for actual stage/epoch, not the launcher PID alone.')
    return child.pid


def status(directory=None):
    directory=Path(directory or prepare_run())
    file=directory/'remaining_progress.json'
    return read_json(file) if file.exists() else dict(status='not_started',tasks=list(TASKS))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('run','task','report'))
    p.add_argument('--task',choices=TASKS);p.add_argument('--directory');a=p.parse_args()
    directory=Path(a.directory) if a.directory else prepare_run()
    try:
        if a.action=='run':run(directory)
        elif a.action=='task':execute_task(directory,a.task)
        else:report(directory)
    except PauseRequested as e:
        progress(directory,'paused',message=str(e));sys.exit(75)
    except Exception:
        write_json(directory/'remaining_error.json',dict(task=a.task,error=traceback.format_exc()))
        raise
