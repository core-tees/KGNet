"""CP6 E5/E6/E7: validation-selected, checkpoint-resumable official Geo-FNO fits."""
from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch

from cp6_driver import ROOT,prepare_run,read_json,write_json
from cp6_remaining_common import (D,setup,progress,pause_check,PauseRequested,seed_all,rng_state,
    restore_rng,atomic_save,rel_error,stats,time_batches,update_delivery,generate_data,reference,encode_sources)
from cp6_networks import GeoOperator

SEEDS=(20261015,20261021,20261022)


def identifier(spec):
    return f"{spec['stage']}_w{spec['width']}_m{spec['modes']}_s{spec['seed']}"


def training_config(stage):
    return dict(epochs=500 if stage=='E6' else 1000,patience=12 if stage=='E6' else 100,
        validate_every=5 if stage=='E6' else 1,min_epochs=50 if stage=='E6' else 1,
        abs_delta=1e-4 if stage=='E6' else 0.,rel_delta=2e-3 if stage=='E6' else 0.,
        logical_batch=20,optimizer='Adam',lr=1e-3,weight_decay=1e-4,step=100,gamma=.5,
        accuracy_target_stop=False,AMP=False,TF32=False,latent_grid_M=64)


def errors_torch(pred,target):
    return torch.linalg.vector_norm(pred-target,dim=1)/torch.linalg.vector_norm(target,dim=1).clamp_min(1e-12)


def fit(directory,spec):
    directory=setup(directory);stage=spec['stage'];tag=identifier(spec)
    result_file=directory/'neural_jobs'/f'{tag}.json'
    if result_file.exists():
        return read_json(result_file)
    from cp6_preflight import require_clear_host
    try:
        require_clear_host(directory,filename='remaining_host_preflight.json')
    except RuntimeError as error:
        raise PauseRequested(str(error)) from error
    data=generate_data(directory,stage)
    config=training_config(stage)
    config.update(spec,dataset_sha256=data['dataset_sha256'],precision='float32',
        train_count=data['train_count'],val_count=data['val_count'],
        checkpoint_selection='minimum full validation relative L2; no test selection',
        official_commit='d499bde15104f4ac34db6eaf57d3528a101e4ef6')
    signature=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    write_json(directory/'neural_jobs'/f'{tag}_config.json',config)
    torch.set_default_dtype(torch.float32);seed_all(spec['seed'])
    model=GeoOperator(spec['width'],spec['modes'],data['train_x'].shape[-1],64).cuda().float()
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.StepLR(optimizer,step_size=100,gamma=.5)
    coords=data['coords'].cuda().float()
    mean,std=data['input_mean'].cuda(),data['input_std'].cuda()
    def forward(source):
        return model((source.to('cuda').float()-mean)/std,coords)*data['output_std']+data['output_mean']
    def infer(source,micro):
        with torch.inference_mode():
            return np.concatenate([forward(source[i:i+micro]).cpu().numpy() for i in range(0,len(source),micro)])
    resume=directory/'neural_jobs'/f'{tag}_resume.pt'
    epoch,best,bad,elapsed,micro=0,float('inf'),0,0.,20
    best_weights=None;history=[];best_epoch=0
    if resume.exists():
        saved=torch.load(resume,map_location='cpu',weights_only=False)
        if saved['signature']!=signature:
            raise RuntimeError('Neural resume signature mismatch; previous checkpoint retained')
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
        epoch,best,bad,elapsed,micro=[saved[k] for k in ('epoch','best','bad','elapsed_s','micro')]
        best_weights,best_epoch,history=saved['best_weights'],saved['best_epoch'],saved['history']
        restore_rng(saved['rng'])
    def checkpoint():
        atomic_save(resume,dict(signature=signature,model=model.state_dict(),optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),rng=rng_state(),epoch=epoch,best=best,bad=bad,
            elapsed_s=elapsed,micro=micro,best_weights=best_weights,best_epoch=best_epoch,history=history))
    if not resume.exists():
        checkpoint()
    torch.cuda.reset_peak_memory_stats()
    while epoch<config['epochs'] and not (bad>=config['patience'] and epoch>=config['min_epochs']):
        if (directory/'STOP_REMAINING').exists():
            checkpoint()
            pause_check(directory)
        torch.cuda.synchronize();start=time.perf_counter()
        try:
            model.train();order=torch.randperm(data['train_count']);total=0.
            for first in range(0,len(order),20):
                indices=order[first:first+20]
                optimizer.zero_grad(set_to_none=True)
                for j in range(0,len(indices),micro):
                    ix=indices[j:j+micro]
                    pred=forward(data['train_x'][ix])
                    loss=errors_torch(pred,data['train_y'][ix].cuda()).mean()
                    (loss*(len(ix)/len(indices))).backward()
                    total+=float(loss.detach())*len(ix)
                optimizer.step()
            scheduler.step();epoch+=1
            val=np.nan
            if epoch==1 or epoch%config['validate_every']==0 or epoch==config['epochs']:
                model.eval()
                prediction=infer(data['val_x'],micro)
                val=float(rel_error(prediction,data['val_y'].numpy()).mean())
                if not np.isfinite(val):
                    raise FloatingPointError('Nonfinite validation error')
                significant=(not np.isfinite(best)) or val<best-max(config['abs_delta'],config['rel_delta']*best)
                if val<best:
                    best=val;best_epoch=epoch
                    best_weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                bad=0 if significant else bad+1
            torch.cuda.synchronize();elapsed+=time.perf_counter()-start
            history.append(dict(epoch=epoch,train_rel_l2=total/data['train_count'],val_rel_l2=val,
                best_val=best,bad_validation_checks=bad,elapsed_s=elapsed,micro_batch=micro,
                lr=optimizer.param_groups[0]['lr']))
            if epoch==1 or epoch%10==0 or epoch==config['epochs'] or bad>=config['patience'] or (directory/'STOP_REMAINING').exists():
                io=time.perf_counter();checkpoint();elapsed+=time.perf_counter()-io
                pd.DataFrame(history).to_csv(directory/'neural_jobs'/f'{tag}_history.csv',index=False)
            progress(directory,stage+'_training',spec=spec,epoch=epoch,total_epochs=config['epochs'],
                best_val=best,best_epoch=best_epoch,bad_validation_checks=bad,elapsed_s=elapsed,
                mean_epoch_s=elapsed/epoch,fit_remaining_upper_s=(config['epochs']-epoch)*elapsed/epoch)
            if epoch==1 or epoch%10==0:
                print(f'[{tag}] epoch={epoch}, val={val:.6g}, best={best:.6g}@{best_epoch}, bad={bad}/{config["patience"]}',flush=True)
        except torch.cuda.OutOfMemoryError:
            if micro==1:
                raise
            spent=elapsed+time.perf_counter()-start
            saved=torch.load(resume,map_location='cpu',weights_only=False)
            model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler'])
            epoch,best,bad=[saved[k] for k in ('epoch','best','bad')]
            best_weights,best_epoch,history=saved['best_weights'],saved['best_epoch'],saved['history']
            restore_rng(saved['rng']);micro=max(1,micro//2);elapsed=spent
            pred=loss=None
            optimizer.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
            checkpoint()
            print(f'[{tag}] OOM: rollback complete epoch, retry micro_batch={micro}; logical batch remains 20',flush=True)
    checkpoint()
    pd.DataFrame(history).to_csv(directory/'neural_jobs'/f'{tag}_history.csv',index=False)
    if best_weights is None:
        raise RuntimeError('No validation-selected checkpoint exists')
    training_peak=int(torch.cuda.max_memory_allocated())
    model.load_state_dict(best_weights);model.eval();model.zero_grad(set_to_none=True)
    del optimizer,scheduler
    gc.collect();torch.cuda.empty_cache()
    metadata=dict(spec,epochs=epoch,best_epoch=best_epoch,best_val_loss=best,micro_batch=micro,
        logical_batch=20,training_wall_s=elapsed,label_generation_s=data['label_generation_s'],
        A=elapsed+data['label_generation_s'],A_repeats=1,
        A_scope='One fit plus label generation; selected architectures aggregated over three independent seeds',
        stop_reason='validation_patience' if bad>=config['patience'] else 'max_epochs',
        train_samples=data['train_count'],validation_samples=data['val_count'],
        peak_training_allocated_bytes=training_peak,precision='float32',latent_grid_M=64,
        training_output_points=len(data['X']),validation_output_points=len(data['X']),
        no_test_selection=True,official_commit=config['official_commit'],
        persistent_parameter_bytes=sum(v.numel()*v.element_size() for v in model.state_dict().values()))
    atomic_save(directory/'models'/f'{tag}_best.pt',dict(model=best_weights,metadata=metadata,signature=signature))
    if stage in ('E5','E6'):
        evaluate_h1(directory,spec,data,infer,micro,metadata)
    else:
        evaluate_conditioned(directory,spec,data,infer,micro,metadata)
    write_json(result_file,dict(metadata,status='ok'))
    return metadata


def evaluate_h1(directory,spec,data,infer,micro,metadata):
    from cp6_e23 import masked_errors,resolution_limits,reported_value,error_summary
    stage=spec['stage'];tag=identifier(spec);ref=reference(directory,D.H_poly(1.))
    X=data['X'];coefficient=D.H_poly(1.)
    if stage=='E5':
        source=np.stack([D.eval_load(L,X) for L in D.test_loads()]+[D.jcp_load(X)])[:,:,None].astype(np.float32)
        prediction=infer(torch.from_numpy(source),micro)
        truth=np.r_[ref['loads'],ref['jcp_load'][None]]
        errors=rel_error(prediction,truth)
        row=dict(metadata,**stats(errors[:50]),E_jcp_load=float(errors[-1]),method='Geo-FNO',M=64)
        resolution=resolution_limits(directory,coefficient,64)
        row['reference_load_resolution']=resolution['load']
        for key in ('E_mean','E_median','E_max','E_jcp_load'):
            row[key+'_raw']=row[key]
            row[key],row[key+'_below_reference_resolution']=reported_value(row[key],resolution['load'])
        row.update(time_batches(lambda:infer(torch.from_numpy(source[:50]),micro),50,directory,tag))
        np.savez_compressed(directory/'remaining_cases'/f'{tag}_fields.npz',prediction=prediction,reference=truth,errors=errors)
    else:
        xi=ref['source_coordinates'];source=encode_sources(X,xi,data['hx'],data['hy'])[:,:,None]
        prediction=infer(torch.from_numpy(source),micro)
        errors=rel_error(prediction,ref['sources']);masked=masked_errors(prediction,ref['sources'],X,xi,coefficient)
        resolution=resolution_limits(directory,coefficient,64)
        with np.load(directory/'e1_references/H1_M64_check.npz') as check:
            masked_resolution=float(masked_errors(check['sources'],ref['sources'],X,xi,coefficient).max())
        row=dict(metadata,method='Geo-FNO',M=64,source_samples=1000,
            **error_summary(errors[:1000],resolution['corrector'],'err_corrector_overall_'),
            **error_summary(masked[:1000],masked_resolution,'err_masked_overall_'))
        distances=D.distance_to_boundary(xi)
        for label,select in (('near',distances[:1000]<D.NEAR_DISTANCE),('far',distances[:1000]>=D.NEAR_DISTANCE)):
            row.update(error_summary(errors[:1000][select],resolution['corrector'],f'err_corrector_{label}_'))
            row.update(error_summary(masked[:1000][select],masked_resolution,f'err_masked_{label}_'))
        row.update(time_batches(lambda:infer(torch.from_numpy(encode_sources(X,xi[:100],data['hx'],data['hy']))[:,:,None],micro),100,directory,tag))
        row['timing_scope']='host source coordinates -> normalized Gaussian encoding -> H2D -> full network -> host corrector'
        per=pd.DataFrame(dict(source_id=np.arange(len(xi)),source_type=ref['source_labels'],
            x=xi[:,0],y=xi[:,1],distance_to_boundary=distances,err_corrector_raw=errors,err_masked_raw=masked))
        per.to_csv(directory/'e6_geofno_sources_persource.csv',index=False)
        bands=[]
        for lo,hi in zip(D.BANDS[:-1],D.BANDS[1:]):
            select=(distances[:1000]>lo)&(distances[:1000]<=hi)
            if select.any():
                bands.append(dict(method='Geo-FNO',field='H1',domain='flower',M=64,band=f'({lo:g},{hi:g}]',
                    n=int(select.sum()),indicative=bool(select.sum()<20),
                    **error_summary(errors[:1000][select],resolution['corrector'],'err_corrector_'),
                    **error_summary(masked[:1000][select],masked_resolution,'err_masked_')))
        pd.DataFrame(bands).to_csv(directory/'e6_bands.csv',index=False)
        np.savez_compressed(directory/'remaining_cases'/f'{tag}_fields.npz',corrector=prediction,xi=xi,
                            corrector_errors=errors,masked_errors=masked)
    write_json(directory/'remaining_cases'/f'{tag}_evaluation.json',row)


def evaluate_conditioned(directory,spec,data,infer,micro,metadata):
    from cp6_e23 import resolution_limits,reported_value
    tag=identifier(spec);rows=[];perfield=[]
    for coef in D.all_test_coefficients():
        ref=reference(directory,coef)
        count=10 if coef.meta['family']=='H4' else 50
        f=np.stack([D.eval_load(L,data['X']) for L in D.test_loads()[:count]])
        loga=np.broadcast_to(np.log(coef.a(data['X'])),f.shape)
        source=np.stack([f,loga],axis=-1).astype(np.float32)
        pred=infer(torch.from_numpy(source),micro);error=rel_error(pred,ref['loads'][:count])
        record=dict(metadata,method='Geo-FNO-a',field=coef.name,family=coef.meta['family'],
                    test_set='in_distribution' if coef.meta['family']=='H4' else 'out_of_distribution',
                    samples=count,M=64,**stats(error))
        limit=resolution_limits(directory,coef,64)['load']
        record['reference_load_resolution']=limit
        for key in ('E_mean','E_median','E_max'):
            record[key+'_raw']=record[key]
            record[key],record[key+'_below_reference_resolution']=reported_value(record[key],limit)
        record.update(time_batches(lambda:infer(torch.from_numpy(source),micro),count,directory,tag+'_'+coef.name))
        rows.append(record)
        perfield.extend([dict(field=coef.name,family=coef.meta['family'],test_set=record['test_set'],
            seed=spec['seed'],load_id=i,rel_l2_error=float(e)) for i,e in enumerate(error)])
    pd.DataFrame(rows).to_csv(directory/'remaining_cases'/f'{tag}_fields.csv',index=False)
    pd.DataFrame(perfield).to_csv(directory/'remaining_cases'/f'{tag}_perload.csv',index=False)


def run_stage(directory,stage):
    directory=setup(directory);update_delivery(directory,stage,'partial','Training/evaluation in progress; validation-only selection')
    data=generate_data(directory,stage)
    del data;gc.collect()
    choices=[(32,12)] if stage=='E6' else list(itertools.product((32,64),(12,16) if stage=='E7' else (12,16,20)))
    records=[]
    def job(spec):
        tag=identifier(spec);result=directory/'neural_jobs'/f'{tag}.json'
        if not result.exists():
            child=subprocess.run([sys.executable,'-X','utf8',str(ROOT/'cp6_neural.py'),'fit',
                '--directory',str(directory),'--spec',json.dumps(spec)])
            if child.returncode==75:
                raise PauseRequested('Neural fit paused after its saved epoch')
            if child.returncode and not result.exists():
                write_json(result,dict(spec,status='failed',error=f'Worker return code {child.returncode}; see stage log'))
        pause_check(directory)
        return read_json(result)
    for width,modes in choices:
        spec=dict(stage=stage,width=width,modes=modes,seed=SEEDS[0])
        records.append(job(spec))
        pd.DataFrame(records).to_csv(directory/f'{stage.lower()}_geofno_sweep.csv',index=False)
    valid=[r for r in records if r['status']=='ok']
    if not valid:
        update_delivery(directory,stage,'partial','All attempted fits failed; every configuration retained as a failure row')
        return
    best=min(valid,key=lambda r:(r['best_val_loss'],r['width'],r['modes']))
    write_json(directory/f'{stage.lower()}_architecture_lock.json',dict(
        width=best['width'],modes=best['modes'],criterion='minimum full validation error',test_used=False))
    selected=[best]
    if stage!='E6':
        for seed in SEEDS[1:]:
            selected.append(job(dict(stage=stage,width=best['width'],modes=best['modes'],seed=seed)))
    pd.DataFrame(selected).to_csv(directory/f'{stage.lower()}_selected_seeds.csv',index=False)
    selected_ok=[r for r in selected if r['status']=='ok']
    if len(selected_ok)!=len(selected):
        update_delivery(directory,stage,'partial',f'{len(selected_ok)}/{len(selected)} selected-seed fits succeeded; failure rows retained')
        return
    if stage=='E5':
        rows=[read_json(directory/'remaining_cases'/f"{identifier(r)}_evaluation.json") for r in selected]
        pd.DataFrame(rows).to_csv(directory/'e5_geofno_loads_byseed.csv',index=False)
        summary=dict(method='Geo-FNO',domain='flower',field='H1',M=64,width=best['width'],modes=best['modes'],
            seeds=json.dumps(SEEDS),E_mean=float(np.mean([r['E_mean'] for r in rows])),
            E_mean_min=min(r['E_mean'] for r in rows),E_mean_max=max(r['E_mean'] for r in rows),
            E_median=float(np.mean([r['E_median'] for r in rows])),E_max=max(r['E_max'] for r in rows),
            A=float(np.median([r['A'] for r in rows])),b=float(np.median([r['b'] for r in rows])),
            label_generation_included=True,independent_seed_fits=3)
        for key in ('E_mean','E_median','E_max','E_jcp_load'):
            source=[r[key+'_raw'] for r in rows]
            raw=float(np.mean(source)) if key!='E_max' else float(max(source))
            summary[key+'_raw']=raw
            summary[key+'_seed_min']=float(min(source))
            summary[key+'_seed_max']=float(max(source))
            from cp6_e23 import reported_value
            summary[key],summary[key+'_below_reference_resolution']=reported_value(raw,rows[0]['reference_load_resolution'])
        pd.DataFrame([summary]).to_csv(directory/'e5_geofno_loads.csv',index=False)
    elif stage=='E6':
        row=read_json(directory/'remaining_cases'/f"{identifier(best)}_evaluation.json")
        pd.DataFrame([row]).to_csv(directory/'e6_geofno_sources.csv',index=False)
    else:
        fields=pd.concat([pd.read_csv(directory/'remaining_cases'/f"{identifier(r)}_fields.csv") for r in selected],ignore_index=True)
        fields.to_csv(directory/'e7_geofno_a_byfield_byseed.csv',index=False)
        perload=pd.concat([pd.read_csv(directory/'remaining_cases'/f"{identifier(r)}_perload.csv") for r in selected],ignore_index=True)
        perload.to_csv(directory/'e7_geofno_a_perload.csv',index=False)
        grouped=[]
        kgnet=pd.read_csv(directory/'e2_kgnetv_loads.csv')
        kgload=pd.read_csv(directory/'e2_kgnetv_loads_perload.csv')
        for (testset,family),values in fields.groupby(['test_set','family']):
            chosen=kgnet[(kgnet.configuration=='accurate')&(kgnet.M==64)&kgnet.family.eq(family)]
            errors=perload[perload.test_set.eq(testset)&perload.family.eq(family)]
            seed_means=errors.groupby('seed').rel_l2_error.mean()
            kgerrors=kgload[(kgload.configuration=='accurate')&(kgload.M==64)&kgload.field.isin(chosen.field)]
            kgerrors=kgerrors[kgerrors.load_id.ge(0)]
            grouped.append(dict(test_set=testset,field_group=family,method='Geo-FNO-a',
                E_mean=float(errors.rel_l2_error.mean()),E_median=float(errors.rel_l2_error.median()),E_max=float(errors.rel_l2_error.max()),
                E_mean_seed_min=float(seed_means.min()),E_mean_seed_max=float(seed_means.max()),
                aggregation='All prescribed test pairs pooled across selected seeds; raw reference discrepancies',
                A=float(np.median([r['A'] for r in selected])),b=float(values.b.median()),
                independent_seed_fits=3,KGNet_E_mean=float(chosen.E_mean_raw.mean()),
                KGNet_E_median=float(kgerrors.err_raw.median()),KGNet_E_max=float(chosen.E_max_raw.max()),
                KGNet_A=float(chosen.A.iloc[0]),KGNet_b=float(chosen.b.median()),
                KGNet_a_coef=float(chosen.a_coef.median()),
                KGNet_nonconverged_cases=int(chosen.status.ne('ok').sum())))
        pd.DataFrame(grouped).to_csv(directory/'e7_geofno_a.csv',index=False)
    update_delivery(directory,stage,'delivered',f'{len(selected)} selected seed fit(s), full evaluation and raw timing arrays saved')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('fit','stage'))
    parser.add_argument('--directory');parser.add_argument('--spec');parser.add_argument('--stage')
    args=parser.parse_args();directory=Path(args.directory) if args.directory else prepare_run()
    try:
        fit(directory,json.loads(args.spec)) if args.action=='fit' else run_stage(directory,args.stage)
    except PauseRequested as error:
        progress(directory,'paused',message=str(error));sys.exit(75)
    except Exception:
        if args.action=='fit':
            job_spec=json.loads(args.spec)
            write_json(directory/'neural_jobs'/f'{identifier(job_spec)}.json',dict(job_spec,status='failed',error=traceback.format_exc()))
        raise
