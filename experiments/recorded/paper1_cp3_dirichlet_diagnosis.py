"""Isolate surface quadrature, source differentiation and learned-kernel error.

Run after checkpoint-3 timing finishes. No fitting and no archived output edits.
"""
from pathlib import Path
import json
import math
import time
import numpy as np
import pandas as pd
import torch
import paper1_checkpoint2 as cp
import paper1_checkpoint3 as cp3


def harmonic(points):
    x, y = np.asarray(points).T
    return x*x-y*y+0.3*x*y+5.0


def harmonic_gradient(points):
    x, y = np.asarray(points).T
    return np.column_stack((2*x+0.3*y, -2*y+0.3*x))


def exact_green(target, sources, domain):
    x = target[:, None, :] - np.asarray(domain.center)
    y = sources[None, :, :] - np.asarray(domain.center)
    r2 = float(domain.radius)**2
    distance2 = np.sum((x-y)**2,axis=-1)
    denominator = r2*r2-2*r2*np.sum(x*y,axis=-1)+np.sum(x*x,axis=-1)*np.sum(y*y,axis=-1)
    return np.log(denominator/(r2*distance2))/(4*math.pi)


def free_normal_derivative(target, sources, normals):
    difference = target[:, None]-sources[None]
    return np.sum(difference*normals[None], axis=-1)/(2*math.pi*np.sum(difference**2, axis=-1))


def free_stencil(target, sources, normals, step):
    values = [-np.log(np.linalg.norm(target[:, None]-(sources-k*step*normals)[None], axis=-1))/(2*math.pi)
              for k in (1, 2, 3)]
    return (5*values[0]-8*values[1]+3*values[2])/(2*step)


def integrate_exact(target, domain, count, step=None, analytic_free=False):
    boundary, normals, _ = domain.sample_boundary(count)
    ds=2*math.pi*float(domain.radius)/count
    value=np.zeros(len(target),dtype=np.float64)
    denominator_norm=0.0
    for first in range(0,count,64):
        b=np.asarray(boundary[first:first+64])
        n=np.asarray(normals[first:first+64])
        if step is None:
            numerator=float(domain.radius)**2-np.sum((target-domain.center)**2,axis=1)
            kernel=numerator[:,None]/(2*math.pi*float(domain.radius)*np.sum((target[:,None]-b[None])**2,axis=-1))
        else:
            values=[exact_green(target,b-k*step*n,domain) for k in (1,2,3)]
            kernel=-(5*values[0]-8*values[1]+3*values[2])/(2*step)
            if analytic_free:
                kernel += free_stencil(target,b,n,step)-free_normal_derivative(target,b,n)
        value += kernel@(harmonic(b)*ds)
        denominator_norm += float(np.sum(kernel**2))
    return value


@torch.inference_mode()
def integrate_learned(ns,model,target,count,step=None,analytic_free=False):
    domain=model.domain
    boundary,normals,_=domain.sample_boundary(count)
    ds=2*math.pi*float(domain.radius)/count
    values=np.zeros(len(target),dtype=np.float64)
    source_cells = []
    if step is not None:
        for k in (1,2,3):
            shifted=np.asarray(boundary)-k*step*np.asarray(normals)
            r=np.floor(model.q*domain.normalize(shifted)).astype(int).clip(0,model.q-1)
            source_cells.append(r[:,1]*model.q+r[:,0])
        crossing=int(np.count_nonzero((source_cells[0]!=source_cells[1])|(source_cells[0]!=source_cells[2])))
    else:
        crossing=0
    for first in range(0,count,8):
        b=np.asarray(boundary[first:first+8]); n=np.asarray(normals[first:first+8])
        if step is not None:
            greens=[cp.lgnn_points(ns,model,target,b-k*step*n,batch=8).numpy().T for k in (1,2,3)]
            kernel=-(5*greens[0]-8*greens[1]+3*greens[2])/(2*step)
            if analytic_free:
                kernel += free_stencil(target,b,n,step)-free_normal_derivative(target,b,n)
        else:
            src=torch.as_tensor(domain.normalize(b),device=ns['DEVICE'],dtype=torch.float64)
            y=model.q*src
            r=y.floor().long().clamp(0,model.q-1)
            theta=y-r
            lattice=ns['lattice_metadata_qK'](model.q,model.K,device=ns['DEVICE'],domain=domain)['m']
            even=(lattice[None]-r[:,None]).remainder(2)==0
            images=torch.where(even,lattice[None]+theta[:,None],lattice[None]+1-theta[:,None])/model.q
            sign=torch.where(even,1.0,-1.0)
            coefficients=model._image_alpha_cell[r[:,1],r[:,0]]
            L=src.new_tensor(domain.L)
            outward=src.new_tensor(n)
            receivers=src.new_tensor(domain.normalize(target))
            blocks=[]
            for i in range(0,len(target),1024):
                t=receivers[i:i+1024]
                diff=(t[None]-src[:,None])*L
                derivative=(diff*outward[:,None]).sum(-1)/(2*math.pi*(diff*diff).sum(-1))
                d=(t[None,:,None]-images[:,None])*L
                derivative_image=(d*sign[:,None]*outward[:,None,None]).sum(-1)/(2*math.pi*(d*d).sum(-1))
                derivative += torch.stack([derivative_image[j]@coefficients[j] for j in range(len(b))])
                blocks.append(-derivative.cpu().numpy().T)
            kernel=np.concatenate(blocks,axis=0)
        values += kernel@(harmonic(b)*ds)
    return values,crossing


def source_trace_term(ns, model, target, count):
    """Term omitted when assuming a zero source-side Dirichlet trace."""
    boundary, normals, _ = model.domain.sample_boundary(count)
    ds = 2*math.pi*float(model.domain.radius)/count
    weights = np.sum(harmonic_gradient(boundary)*normals, axis=1)*ds
    value = np.zeros(len(target), dtype=np.float64)
    for first in range(0, count, 8):
        green = cp.lgnn_points(ns, model, target, boundary[first:first+8], batch=8).numpy().T
        value += green@weights[first:first+8]
    return value


def main(directory):
    directory=Path(directory)
    output=directory/'dirichlet_diagnosis'
    output.mkdir(exist_ok=True)
    ns=cp.load_scope(directory)
    domain=ns['DOMAINS']['circle']
    target,mask=cp.point_grid(ns,domain,128)
    exact_w=harmonic(target)
    norm=float(np.linalg.norm(exact_w))
    h=500/128
    boundary_distance = float(domain.radius)-np.linalg.norm(target-np.asarray(domain.center), axis=1)
    interior = boundary_distance > 2*h
    cp3.dump(output/'protocol.json', dict(M=128, h=h, receiver_points=len(target),
        evaluation='all physical-domain cell centres; no source or boundary mask',
        diagnostic_interior='boundary distance > 2h; additional statistic only',
        minimum_receiver_boundary_distance=float(boundary_distance.min()),
        loads_sha256=cp.digest(directory/'inputs/cp1/loads_circle.json'),
        training='none; frozen coefficients only', archived_results='not overwritten'))
    rows=[]
    fields=cp3.fields(directory,ns,'circle',128)
    exact_v=np.asarray(fields['u'])[:,mask]
    predicted_v={}
    for q in (4,16):
        spec=dict(domain='circle',q=q,K=3,M=128)
        model=cp3.model_data(directory,spec,ns)
        plan=cp3.make_plan(ns,model,spec,cp3.MERGED)
        predicted_v[q]=cp3.apply(ns,model,plan,torch.as_tensor(fields['f'],dtype=torch.float64),cp3.MERGED).numpy()[:,mask]
        del model,plan
        cp.release()

    def save(route,count,step,pred,q=None,crossing=0):
        error=np.linalg.norm(pred-exact_w)/norm
        row=dict(route=route,boundary_points=count,step=step,q=q,K=3 if q else None,M=128,
                 E_w=float(error),max_abs_harmonic_error=float(np.max(np.abs(pred-exact_w))),
                 E_w_interior=float(np.linalg.norm((pred-exact_w)[interior])/np.linalg.norm(exact_w[interior])),
                 E_w_boundary_band=float(np.linalg.norm((pred-exact_w)[~interior])/np.linalg.norm(exact_w[~interior])),
                 differentiation_stencils_crossing_source_cells=crossing)
        if q:
            diff=predicted_v[q]+pred[None]-exact_v-exact_w[None]
            E=np.linalg.norm(diff,axis=1)/np.linalg.norm(exact_v+exact_w[None],axis=1)
            row.update(total_field_mean_rel_l2=float(E.mean()),total_field_median_rel_l2=float(np.median(E)),
                       total_field_max_rel_l2=float(E.max()),E_v_mean=float(np.mean(np.linalg.norm(predicted_v[q]-exact_v,axis=1)/np.linalg.norm(exact_v,axis=1))))
            np.save(output/f'{route}_q{q}_nb{count}_step{step}_errors.npy',E)
        rows.append(row)
        pd.DataFrame(rows).to_csv(output/'dirichlet_decomposition.csv',index=False)
        np.save(output/f'{route}_q{q}_nb{count}_step{step}_harmonic.npy',pred)
        print(row,flush=True)

    for count in (128,256,512,1024,2048,4096):
        save('exact_Poisson_kernel',count,None,integrate_exact(target,domain,count))
    if rows[-1]['E_w'] > 1e-8:
        for count in (8192,16384):
            save('exact_Poisson_kernel',count,None,integrate_exact(target,domain,count))
            if rows[-1]['E_w'] <= 1e-8:
                break
    for count,step in ((128,h/4),(512,h/4),(128,h/8),(128,h/16),(1024,h/16)):
        save('exact_G_same_finite_difference',count,step,integrate_exact(target,domain,count,step))
    for count in (128,512):
        save('exact_G_analytic_free_FD_corrector',count,h/4,
             integrate_exact(target,domain,count,h/4,analytic_free=True))
    for q,count,step in ((4,128,h/4),(4,512,h/4),(4,128,h/8),(4,128,h/16),(16,128,h/4),(16,512,h/4)):
        model=cp3.model_data(directory,dict(domain='circle',q=q,K=3,M=128),ns)
        pred,crossing=integrate_learned(ns,model,target,count,step)
        save('learned_G_finite_difference',count,step,pred,q,crossing)
        del model
        cp.release()
    for q,count in ((4,128),(4,512),(16,128)):
        model=cp3.model_data(directory,dict(domain='circle',q=q,K=3,M=128),ns)
        pred,crossing=integrate_learned(ns,model,target,count,h/4,analytic_free=True)
        save('learned_G_analytic_free_FD_corrector',count,h/4,pred,q,crossing)
        del model
        cp.release()
    for q,count in ((4,128),(4,512),(16,128),(16,512)):
        model=cp3.model_data(directory,dict(domain='circle',q=q,K=3,M=128),ns)
        pred,crossing=integrate_learned(ns,model,target,count,None)
        save('learned_G_analytic_source_derivative',count,None,pred,q,crossing)
        if count == 512:
            trace = source_trace_term(ns, model, target, count)
            save('learned_G_full_boundary_identity', count, None, pred+trace, q)
        del model
        cp.release()
    for q in (4,16):
        save('exact_harmonic_lifting_control',0,None,exact_w,q)
    source=cp3.ROOT/'paper1_data_20261003/data/current/WP1/wp1b_dirichlet_per_query.csv'
    if source.is_file():
        import shutil
        shutil.copy2(source,output/'accepted_CP2_lifting_errors.csv')
    return pd.DataFrame(rows)


if __name__=='__main__':
    main(Path(cp3.read(cp3.LATEST)['directory']))
