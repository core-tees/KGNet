"""CP6 E4: evaluate the saved minimum-training-loss network, without retraining."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

from cp6_driver import prepare_run,read_json,write_json
from cp6_remaining_common import D,setup,progress,pause_check,reference,rel_error,stats,time_batches,update_delivery
from cp6_sun_flower import make_model
from cp6_e23 import masked_errors,resolution_limits,error_summary,reported_value


@torch.inference_mode()
def network_pairs(model,x,y):
    r=torch.linalg.vector_norm(x-y,dim=-1)
    if bool((r<=0).any()):
        raise ValueError('Unregularized coincident pair in Sun Green evaluation')
    return model(torch.cat([x,y,r.log()[:,None]],dim=1)).reshape(-1)


@torch.inference_mode()
def self_values(model,X,hx,hy):
    shifts=X.new_tensor([[hx/2,0],[-hx/2,0],[0,hy/2],[0,-hy/2]])
    y=X[:,None,:].expand(-1,4,-1)
    x=y+shifts[None]
    return network_pairs(model,x.reshape(-1,2),y.reshape(-1,2)).reshape(-1,4).mean(1)


@torch.inference_mode()
def point_green(model,X,xi,source_chunk=128,target_chunk=256,coefficient=None):
    device=next(model.parameters()).device
    targets=torch.as_tensor(X,device=device,dtype=torch.float64)
    sources=torch.as_tensor(xi,device=device,dtype=torch.float64)
    if coefficient is not None:
        sx=torch.as_tensor(coefficient.s(X),device=device,dtype=torch.float64)
        sy=torch.as_tensor(coefficient.s(xi),device=device,dtype=torch.float64)
    out=torch.empty((len(xi),len(X)),dtype=torch.float64,device='cpu')
    for s in range(0,len(xi),source_chunk):
        for t in range(0,len(X),target_chunk):
            yy=sources[s:s+source_chunk]
            xx=targets[t:t+target_chunk]
            x=xx[None].expand(len(yy),-1,-1).reshape(-1,2)
            y=yy[:,None].expand(-1,len(xx),-1).reshape(-1,2)
            values=network_pairs(model,x,y).reshape(len(yy),len(xx))
            if coefficient is not None:
                radius=torch.linalg.vector_norm(x-y,dim=1).reshape(len(yy),len(xx))
                values=values+torch.log(radius)/(2*np.pi*sy[s:s+len(yy),None]*sx[None,t:t+len(xx)])
            out[s:s+len(yy),t:t+len(xx)]=values.cpu()
    return out.numpy()


@torch.inference_mode()
def direct_loads(model,X,F,hx,hy,chunk=256):
    """No N-by-N persistent cache: all network kernel values are evaluated online."""
    device=next(model.parameters()).device
    points=torch.as_tensor(X,device=device,dtype=torch.float64)
    weights=torch.as_tensor(F,device=device,dtype=torch.float64).T*(hx*hy)
    diagonal=self_values(model,points,hx,hy)
    result=points.new_zeros((len(X),len(F)))
    for t in range(0,len(X),chunk):
        xx=points[t:t+chunk]
        for s in range(0,len(X),chunk):
            yy=points[s:s+chunk]
            x=xx[:,None].expand(-1,len(yy),-1).reshape(-1,2)
            y=yy[None].expand(len(xx),-1,-1).reshape(-1,2)
            coincident=torch.all(x==y,dim=1)
            y=y.clone();y[coincident,0]+=hx/4
            kernel=network_pairs(model,x,y).reshape(len(xx),len(yy))
            lo,hi=max(t,s),min(t+len(xx),s+len(yy))
            if lo<hi:
                indices=torch.arange(lo,hi,device=device)
                kernel[indices-t,indices-s]=diagonal[indices]
            result[t:t+len(xx)]+=kernel@weights[s:s+len(yy)]
    return result.T.cpu().numpy()


def corrector_fields(model,X,xi,coef):
    return point_green(model,X,xi,coefficient=coef)


def run(directory):
    directory=setup(directory)
    saved=torch.load(directory/'models/e4_sun_best.pt',map_location='cpu',weights_only=False)
    original=read_json(directory/'e4_progress.json')
    torch.set_default_dtype(torch.float64)
    model=make_model().cuda().double().eval()
    model.load_state_dict(saved['model'])
    rows_load=[];rows_source=[];bands=[]
    coefficient=D.H_poly(1.)
    for M in (64,128):
        pause_check(directory)
        file=directory/'remaining_cases'/f'E4_M{M}.json'
        if file.exists():
            old=read_json(file);rows_load.append(old['loads']);rows_source.append(old['sources'])
            bands.extend(old['bands']);continue
        progress(directory,'E4_evaluation',M=M,checkpoint_epoch=saved['epoch'])
        ref=reference(directory,coefficient,M)
        X=ref['receivers'];_,_,(hx,hy)=D.cell_grid(M)
        F=np.stack([D.eval_load(L,X) for L in D.test_loads()]+[D.jcp_load(X)])
        prediction=direct_loads(model,X,F,hx,hy)
        load_errors=rel_error(prediction,np.r_[ref['loads'],ref['jcp_load'][None]])
        common=dict(method='Sun et al.',field='H1',domain='flower',M=M,
            A=original['training_wall_s'],A_repeats=1,checkpoint_epoch=saved['epoch'],
            selection='minimum training loss, not test error',precision='float64',
            self_cell='Mean of four network Green values at receiver half-cell axis offsets',
            offline_note='One published-protocol 30000-epoch training; not a three-fit median')
        load=dict(common,**stats(load_errors[:50]),E_jcp_load=float(load_errors[-1]),test_samples=50)
        limits=resolution_limits(directory,coefficient,M)
        load['reference_load_resolution']=limits['load']
        for key in ('E_mean','E_median','E_max','E_jcp_load'):
            load[key+'_raw']=load[key]
            load[key],load[key+'_below_reference_resolution']=reported_value(load[key],limits['load'])
        load.update(time_batches(lambda:direct_loads(model,X,F[:50],hx,hy),50,directory,f'E4_load_M{M}'))
        xi=ref['source_coordinates']
        C=corrector_fields(model,X,xi,coefficient)
        error=rel_error(C,ref['sources'])
        masked=masked_errors(C,ref['sources'],X,xi,coefficient)
        with np.load(directory/'e1_references'/f'H1_M{M}_check.npz') as check:
            masked_limit=float(masked_errors(check['sources'],ref['sources'],X,xi,coefficient).max())
        distances=D.distance_to_boundary(xi)
        source=dict(common,source_samples=1000,
            **error_summary(error[:1000],limits['corrector'],'err_corrector_overall_'),
            **error_summary(masked[:1000],masked_limit,'err_masked_overall_'))
        for group,select in (('near',distances[:1000]<D.NEAR_DISTANCE),('far',distances[:1000]>=D.NEAR_DISTANCE)):
            source.update(error_summary(error[:1000][select],limits['corrector'],f'err_corrector_{group}_'))
            source.update(error_summary(masked[:1000][select],masked_limit,f'err_masked_{group}_'))
        source.update(time_batches(lambda:corrector_fields(model,X,xi[:100],coefficient),100,directory,f'E4_source_M{M}'))
        band_rows=[]
        for lo,hi in zip(D.BANDS[:-1],D.BANDS[1:]):
            select=(distances[:1000]>lo)&(distances[:1000]<=hi)
            if select.any():
                band_rows.append(dict(method='Sun et al.',field='H1',domain='flower',M=M,
                    band=f'({lo:g},{hi:g}]',n=int(select.sum()),indicative=bool(select.sum()<20),
                    **error_summary(error[:1000][select],limits['corrector'],'err_corrector_'),
                    **error_summary(masked[:1000][select],masked_limit,'err_masked_')))
        bands.extend(band_rows)
        pd.DataFrame(dict(source_id=np.arange(len(xi)),source_type=ref['source_labels'],
            x=xi[:,0],y=xi[:,1],distance_to_boundary=distances,err_corrector_raw=error,
            err_masked_raw=masked)).to_csv(directory/f'e4_sun_sources_M{M}_persource.csv',index=False)
        np.savez_compressed(directory/'remaining_cases'/f'E4_M{M}_fields.npz',
            loads=prediction,point_corrector=C,xi=xi,receivers=X,load_errors=load_errors,
            corrector_errors=error,masked_errors=masked)
        write_json(file,dict(loads=load,sources=source,bands=band_rows))
        rows_load.append(load);rows_source.append(source)
    pd.DataFrame(rows_load).to_csv(directory/'e4_sun_loads.csv',index=False)
    pd.DataFrame(rows_source).to_csv(directory/'e4_sun_sources.csv',index=False)
    pd.DataFrame(bands).to_csv(directory/'e4_bands.csv',index=False)
    update_delivery(directory,'E4','delivered','30000-epoch training, two receiver grids, both source types, raw timings and diagnostics delivered')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--directory');a=p.parse_args()
    run(Path(a.directory) if a.directory else prepare_run())
