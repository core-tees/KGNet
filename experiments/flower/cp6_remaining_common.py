"""Shared protocol, datasets and checkpoint handling for CP6 E4-E8."""
from __future__ import annotations

from datetime import datetime,timezone
import hashlib
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
import torch

from cp6_driver import ROOT,MATERIALS,prepare_run,read_json,write_json,require_conformance
sys.path.insert(0,str(MATERIALS))
import cp6_definitions as D
from cp6_reference import SWReference


class PauseRequested(Exception):
    pass


def setup(directory):
    directory=Path(directory)
    require_conformance(directory)
    if read_json(directory/'e23_progress.json')['status']!='complete':
        raise RuntimeError('Complete E2/E3 records are required before the remaining queue')
    D.BOX=tuple(read_json(directory/'g0_selected.json')['box_bounds'])
    for folder in ('neural_data','neural_jobs','remaining_cases','figures','timings','logs'):
        (directory/folder).mkdir(exist_ok=True)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return directory


def progress(directory,stage,**values):
    write_json(Path(directory)/'remaining_progress.json',dict(status='running',stage=stage,
        pid=os.getpid(),recorded_utc=datetime.now(timezone.utc).isoformat(),**values))


def pause_check(directory):
    if (Path(directory)/'STOP_REMAINING').exists():
        raise PauseRequested('Pause requested; the latest completed epoch/case is saved')


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda']])


def atomic_save(file,value):
    temporary=Path(str(file)+'.tmp')
    torch.save(value,temporary);temporary.replace(file)


def atomic_npz(file,**values):
    temporary=Path(str(file)+'.tmp')
    with temporary.open('wb') as stream:
        np.savez(stream,**values)
    temporary.replace(file)


def rel_error(pred,ref):
    return np.linalg.norm(np.asarray(pred)-np.asarray(ref),axis=-1)/np.maximum(np.linalg.norm(ref,axis=-1),1e-300)


def stats(errors):
    return dict(E_mean=float(np.mean(errors)),E_median=float(np.median(errors)),E_max=float(np.max(errors)))


def time_batches(fn,batch,directory,tag):
    from cp6_preflight import require_clear_host
    try:
        require_clear_host(directory,filename='remaining_host_preflight.json')
    except RuntimeError as error:
        raise PauseRequested(str(error)) from error
    for _ in range(3):
        fn()
    torch.cuda.reset_peak_memory_stats()
    values=[]
    for repeat in range(20):
        torch.cuda.synchronize();start=time.perf_counter();fn();torch.cuda.synchronize()
        values.append(time.perf_counter()-start)
        if repeat==0 or (repeat+1)%5==0:
            progress(directory,tag+'_timing',repeat=repeat+1,total_repeats=20,batch_s=values[-1])
            print(f'[{tag}] timed batch {repeat+1}/20: {values[-1]:.4f} s',flush=True)
    raw=np.asarray(values)
    try:
        require_clear_host(directory,filename='remaining_host_preflight.json')
    except RuntimeError as error:
        np.save(Path(directory)/'timings'/f'{tag}_interference_unaccepted_batch_s.npy',raw)
        raise PauseRequested(str(error)) from error
    np.save(Path(directory)/'timings'/f'{tag}_batch_s.npy',raw)
    return dict(b=float(np.median(raw)/batch),b_q25=float(np.quantile(raw,.25)/batch),
                b_q75=float(np.quantile(raw,.75)/batch),timing_batch=batch,warmups=3,timing_repeats=20,
                timing_scope='host-to-host with CUDA synchronization; excludes reference/scoring/file I/O',
                peak_allocated_bytes=int(torch.cuda.max_memory_allocated()))


def update_delivery(directory,stage,status,reason):
    file=Path(directory)/'delivery_status.csv'
    table=pd.read_csv(file)
    table.loc[table.item.eq(stage),['status','reason']]=[status,reason]
    table.to_csv(file,index=False)


def encode_sources(X,xi,hx,hy):
    difference=(X[None]-xi[:,None])/np.array([hx,hy])
    bump=np.exp(-.5*np.sum(difference*difference,axis=-1))
    mass=bump.sum(1)*hx*hy
    if np.any(mass<=0):
        raise FloatingPointError('Zero source bump mass')
    return (bump/mass[:,None]).astype(np.float32)


def reference(directory,coef,M=64):
    with np.load(Path(directory)/'e1_references'/f'{coef.name}_M{M}_reference.npz') as data:
        return {key:data[key] for key in data.files}


def generate_data(directory,stage):
    """All train/validation labels use the prescribed M=64 SW solver, never test labels."""
    directory=setup(directory)
    file=directory/'neural_data'/f'{stage}.pt'
    if file.exists():
        return torch.load(file,map_location='cpu',weights_only=False)
    start=time.perf_counter()
    pts,mask,(hx,hy)=D.cell_grid(64);X=pts[mask.ravel()]
    coords=((X-np.array(D.BOX)[[0,2]])/(np.array(D.BOX)[[1,3]]-np.array(D.BOX)[[0,2]])).astype(np.float32)
    train_count,val_count=(2000,400) if stage=='E7' else (1000,200)
    inputs=[];outputs=[];sample_sources=[];metas=[];block_times=[]
    partial=directory/'neural_data'/f'{stage}_partial'
    partial.mkdir(exist_ok=True)
    system=SWReference(64)
    if stage!='E7':
        system.factor(D.H_poly(1.))
    for split,count,seed in (('train',train_count,D.SEED_TRAIN),('val',val_count,D.SEED_VAL)):
        if stage=='E6':
            xi=D.sample_interior(count,np.random.default_rng(seed))
            source=encode_sources(X,xi,hx,hy)[:,:,None]
            target=[]
            for first in range(0,count,100):
                block=partial/f'{split}_{first:04d}.npz'
                if block.exists():
                    with np.load(block) as old:
                        target.extend(old['target']);block_times.append(float(old['elapsed_s']))
                else:
                    tblock=time.perf_counter()
                    values=np.stack([system.solve_corrector(p) for p in xi[first:first+100]])
                    dt=time.perf_counter()-tblock
                    atomic_npz(block,target=values,elapsed_s=dt)
                    target.extend(values);block_times.append(dt)
                progress(directory,stage+'_labels',split=split,item=min(first+100,count),total=count)
                pause_check(directory)
            inputs.append(source);outputs.append(np.asarray(target));sample_sources.append(xi)
        else:
            loads=D.load_family(count,seed)
            chooser=np.random.default_rng(seed)
            combinations=chooser.integers(6,size=count)
            xx=[];yy=[]
            for first in range(0,count,100):
                block=partial/f'{split}_{first:04d}.npz'
                if stage=='E7':
                    for i in range(first,min(first+100,count)):
                        combo=int(combinations[i])
                        metas.append(dict(split=split,index=i,sigma=D.H4_SIGMAS[combo//2],
                            ell=D.H4_ELLS[combo%2],coefficient_seed=seed*100+i))
                if block.exists():
                    with np.load(block) as old:
                        xx.extend(old['source']);yy.extend(old['target']);block_times.append(float(old['elapsed_s']))
                else:
                    tblock=time.perf_counter();bx=[];by=[]
                    for i in range(first,min(first+100,count)):
                        L=loads[i]
                        if stage=='E7':
                            combo=int(combinations[i]);sigma=D.H4_SIGMAS[combo//2];ell=D.H4_ELLS[combo%2]
                            coef=D.H_random(sigma,ell,seed*100+i);system.factor(coef)
                            channels=np.stack([D.eval_load(L,X),np.log(coef.a(X))],axis=-1)
                        else:
                            channels=D.eval_load(L,X)[:,None]
                        bx.append(channels);by.append(system.solve_load(lambda x,L=L:D.eval_load(L,x)))
                    dt=time.perf_counter()-tblock
                    atomic_npz(block,source=np.asarray(bx),target=np.asarray(by),elapsed_s=dt)
                    xx.extend(bx);yy.extend(by);block_times.append(dt)
                progress(directory,stage+'_labels',split=split,item=min(first+100,count),total=count)
                print(f'[{stage} labels] {split}: {min(first+100,count)}/{count}',flush=True)
                pause_check(directory)
            inputs.append(np.asarray(xx));outputs.append(np.asarray(yy))
    source_train=torch.from_numpy(np.asarray(inputs[0],dtype=np.float32))
    source_val=torch.from_numpy(np.asarray(inputs[1],dtype=np.float32))
    target_train=torch.from_numpy(np.asarray(outputs[0],dtype=np.float32))
    target_val=torch.from_numpy(np.asarray(outputs[1],dtype=np.float32))
    mean=source_train.mean((0,1));std=source_train.std((0,1)).clamp_min(1e-12)
    output_mean=float(target_train.mean());output_std=float(target_train.std())
    if output_std<=0:
        raise FloatingPointError('Training targets have zero variance')
    fingerprint=hashlib.sha256(source_train.numpy().tobytes()+target_train.numpy().tobytes()+source_val.numpy().tobytes()+target_val.numpy().tobytes()).hexdigest()
    data=dict(stage=stage,M=64,coords=torch.from_numpy(coords),X=X,mask=mask,hx=hx,hy=hy,
              train_x=source_train,val_x=source_val,train_y=target_train,val_y=target_val,
              input_mean=mean,input_std=std,output_mean=output_mean,output_std=output_std,
              train_count=train_count,val_count=val_count,train_seed=D.SEED_TRAIN,val_seed=D.SEED_VAL,
              normalization_scope='training set only',latent_grid_M=64,train_output_points=len(X),
              label_solver='Provided SWReference at M=64, exact flower and selected box',
              label_generation_s=max(sum(block_times),time.perf_counter()-start),dataset_sha256=fingerprint,
              label_timing_note='Sum of retained block times, or larger uninterrupted call wall time; pause intervals excluded',
              channel_order=['f','log_a','x','y'] if stage=='E7' else ['f_or_bump','x','y'])
    if sample_sources:
        data.update(train_sources=sample_sources[0],val_sources=sample_sources[1])
        test=D.test_sources()
        combined=np.concatenate(sample_sources+[test,D.JCP_SOURCES])
        if len(np.unique(combined,axis=0))!=len(combined):
            raise AssertionError('Training/validation/test source positions overlap')
    if metas:
        pd.DataFrame(metas).to_csv(directory/'neural_data/E7_coefficient_seeds.csv',index=False)
    atomic_save(file,data)
    write_json(directory/'neural_data'/f'{stage}_metadata.json',{k:v for k,v in data.items() if isinstance(v,(str,int,float,list))})
    return data
