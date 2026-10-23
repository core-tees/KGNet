"""Portable orchestration; the recorded fitting and loss functions are unchanged."""
from pathlib import Path
import importlib
import json
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import kgnet
from . import ROOT, runtime


def host_check(out):
    sys.path.insert(0,str(ROOT/'experiments/flower'))
    from cp6_preflight import require_clear_host
    if not torch.cuda.is_available():
        raise RuntimeError('Formal recorded-device timing requires CUDA; CPU smoke tests are not benchmarks')
    return require_clear_host(out,filename='host_preflight.json')


def profile(args,out):
    from .cases import MAIN
    if not args.allow_training:
        raise ValueError('Use --allow-training for three independent cold refits')
    host_check(out)
    runtime.revision(out)
    q,K=MAIN[args.domain]
    q,K=args.q or q,args.K or K
    (out/'E2/models').mkdir(parents=True,exist_ok=True)
    results=[]
    for repeat in range(3):
        file=out/f'profile_r{repeat}.json'
        subprocess.run([sys.executable,'-m','kgnet_paper.worker','--root',str(out),
            '--domain',args.domain,'--q',str(q),'--K',str(K),'--repeat',str(repeat),
            '--destination',str(file),'--launch-tick',str(time.perf_counter())],check=True,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        results.append(json.loads(file.read_text(encoding='utf-8')))
        host_check(out)
    if len({r['pid'] for r in results})!=3:
        raise RuntimeError('Cold workers were not independent')
    return results


def benchmark(args,out):
    from .cases import selected_model
    host_check(out)
    model=selected_model(args)
    M=args.M or 64
    source=kgnet.load_family(args.domain,M)['f'][:args.count or 50]
    torch.cuda.synchronize();t0=time.perf_counter()
    plan=kgnet.fft_plan(model,M)
    torch.cuda.synchronize();plan_s=time.perf_counter()-t0
    def apply():
        return kgnet.distributed_field(model,source,plan)
    for _ in range(3):apply()
    samples=[]
    for _ in range(20):
        torch.cuda.synchronize();t0=time.perf_counter()
        prediction=apply()
        torch.cuda.synchronize();samples.append((time.perf_counter()-t0)/len(source))
    np.save(out/'online_per_query_seconds.npy',samples)
    storage=runtime.load(out)['g47_storage_bytes']({'plan':plan,'model':vars(model)})
    host_check(out)
    return dict(M=M,q=model.q,K=model.K,queries=len(source),warmups=3,repeats=20,
        b_median_s=float(np.median(samples)),b_q25_s=float(np.quantile(samples,.25)),
        b_q75_s=float(np.quantile(samples,.75)),kernel_and_mapping_prepare_s=plan_s,
        persistent_bytes_by_device=storage,persistent_bytes=sum(storage.values()),
        storage_scope='Unique model and plan array/tensor storages, including cached mappings; Python object overhead excluded',
        A_s=None,A_note='Frozen coefficients loaded; no fit was timed. Use profile for cold fitting phases.',
        scope='CPU input -> H2D/scatter/one convolution/constant term -> CPU field; synchronized',
        formal_timing=True,output_shape=list(prediction.shape))


def dirichlet(args,out):
    from .cases import selected_model, relative
    if args.domain!='circle':raise ValueError('The published nonzero boundary check is on the disc')
    ns=runtime.recorded(out)
    from paper1_cp3_boundary_fix import harmonic,unknown_boundary,circle_poisson_lift,learned_green_product_lift
    model=selected_model(args);M=args.M or 128
    fields=kgnet.load_family('circle',M);mask=np.asarray(fields['mask'],bool)
    _,_,points,_,_=kgnet.core.cell_centered_grid(model.domain,M)
    target=points[mask.ravel()]
    pred=kgnet.distributed_field(model,fields['f'][:args.count or 50],kgnet.fft_plan(model,M)).numpy()[:,mask]
    truth=fields['u'][:len(pred)].numpy()[:,mask]
    boundary=model.domain.sample_boundary(1024)[0]
    polynomial=harmonic(target)
    learned=learned_green_product_lift(ns,model,target,harmonic(boundary))
    theta=np.arange(8192)*2*np.pi/8192
    exact_lift=circle_poisson_lift(target,unknown_boundary(theta),model.domain)
    lift=circle_poisson_lift(target,unknown_boundary(np.arange(128)*2*np.pi/128),model.domain)
    e=relative(pred+lift,truth+exact_lift)
    pd.DataFrame({'query':np.arange(len(e)),'nonpolynomial_lift_full_field_error':e}).to_csv(out/'per_query.csv',index=False)
    return dict(q=model.q,K=model.K,M=M,samples=len(pred),
        source_derivative_lift_error=float(np.linalg.norm(learned-polynomial)/np.linalg.norm(polynomial)),
        boundary_only_lift_error=float(np.linalg.norm(lift-exact_lift)/np.linalg.norm(exact_lift)),
        nonpolynomial_full_field_mean=float(e.mean()),formal_timing=False)


def flower_setup(directory):
    """Standalone run context, not a forged completion of historical gates."""
    out=Path(directory);out.mkdir(parents=True,exist_ok=True)
    runtime.flower()
    for folder in ('models','neural_data','neural_jobs','remaining_cases','figures','timings','logs','e1_references'):
        (out/folder).mkdir(exist_ok=True)
    (out/'portable_context.json').write_text(json.dumps({'context':'standalone training; no historical gate status created',
        'selection':'frozen published architecture; no test tuning'}),encoding='utf-8')
    return out


def flower_evaluate(directory,spec,data,infer,micro,metadata):
    """Fresh predictions and raw errors; archival resolution metadata stays separate."""
    D,_,_=runtime.flower()
    from cp6_reference import SWReference
    from cp6_remaining_common import encode_sources,time_batches
    out=Path(directory);stage=spec['stage'];rows=[]
    coefficients=D.all_test_coefficients() if stage=='E7' else [D.H_poly(1.)]
    pts,mask,_=D.cell_grid(64);X=pts[mask.ravel()]
    for coef in coefficients:
        ref=SWReference(960).factor(coef)
        if stage=='E6':
            xi=D.test_sources()
            source=encode_sources(X,xi,*D.cell_grid(64)[2])[:,:,None]
            exact=np.stack([ref.restrict(ref.solve_corrector(p),64) for p in xi])
        else:
            loads=D.test_loads()[:10 if coef.meta['family']=='H4' else 50]
            source=np.stack([np.stack((D.eval_load(L,X),np.log(coef.a(X))),axis=-1) if stage=='E7' else D.eval_load(L,X)[:,None] for L in loads]).astype(np.float32)
            exact=np.stack([ref.restrict(ref.solve_load(lambda x,L=L:D.eval_load(L,x)),64) for L in loads])
        prediction=infer(torch.from_numpy(np.asarray(source,dtype=np.float32)),micro)
        errors=np.linalg.norm(prediction-exact,axis=1)/np.linalg.norm(exact,axis=1)
        for i,e in enumerate(errors):rows.append(dict(field=coef.name,query=i,error_raw=e,reference_M=960,resolution_status='raw; compare paired reference before censoring'))
    pd.DataFrame(rows).to_csv(out/f'{stage}_fresh_errors.csv',index=False)
    time_batches(lambda:infer(torch.from_numpy(np.asarray(source,dtype=np.float32)),micro),len(source),out,stage+'_portable')


def train_extra(args,out):
    if not args.allow_training:raise ValueError('Use --allow-training explicitly; these are long fits')
    host_check(out);out=runtime.prepare(out);ns=runtime.recorded(out)
    if args.case=='neural-point':
        import paper1_cp3_point_geofno as N
        data=N.dataset(out,ns,args.domain)
        torch.set_default_dtype(torch.float32)
        new=N.namespace(out,ns,data);new['GEOFNO_EARLY_STOP_TARGET']=-1.
        entry=new['train_official_geofno'](data,seed=args.seed or 20261005)
        torch.save(dict(model=entry['model'].state_dict(),iphi=entry['iphi'].state_dict()),out/'models/point_geofno.pt')
        entry['_g47_namespace']=new
        corrector=N.infer_corrector(entry,data,data['f_test']).double().cpu().numpy()
        from .references import corrector as reference
        exact=reference(args.domain,data['target'],data['test_sources'])
        errors=np.linalg.norm(corrector-exact,axis=1)/np.linalg.norm(exact,axis=1)
        pd.DataFrame({'source_id':np.arange(len(errors)),'corrector_error':errors}).to_csv(out/'point_errors.csv',index=False)
        entry['history'].to_csv(out/'training_history.csv',index=False)
        return {k:v for k,v in entry.items() if isinstance(v,(str,int,float,bool))}
    D,_,_=runtime.flower()
    if args.case=='neural-flower':
        import cp6_neural as N
        import cp6_remaining_common as C
        N.setup=C.setup=flower_setup
        N.evaluate_h1=N.evaluate_conditioned=flower_evaluate
        stages={'load':('E5',32,16),'point':('E6',32,12),'coefficient':('E7',32,12)}
        stage,w,m=stages[args.mode]
        return N.fit(out,dict(stage=stage,width=w,modes=m,seed=args.seed or 20261015))
    if args.case=='sun-flower':
        import cp6_sun_flower as S
        vendor=ROOT/'external/SgEncd_Green_Function'
        if not vendor.exists():raise FileNotFoundError('Fetch the pinned Sun source first; see THIRD_PARTY_NOTICES.md')
        S.VENDOR=vendor;S.TRAIN=vendor/'Exp_Poisson2D/SgEncd_Green_Poisson2D/Train_SgEncd_Green_Poisson2D'
        S.SCRIPT=S.TRAIN/'train_SgEncd_Green_Poisson2D.py';S.MODEL=S.TRAIN/'Models/FcNet/FcNet.py'
        S.authorize=flower_setup
        return S.train(out)
    raise ValueError(args.case)


def fdm_point(args,out):
    """The paper's B2c is SW + reused sparse LU, not a renamed AMG solve."""
    from . import references
    ns=runtime.recorded(out)
    import paper1_cp3_point_addendum as A
    import paper1_cp3_sw_point as SW
    geom=A.geometry(ns,args.domain);M=args.M or 128
    evaluation_M=args.eval_M or 128
    targets=A.target_points(ns,args.domain,evaluation_M)
    xi=kgnet.test_sources(args.domain,args.count or (200 if args.domain=='bracket' else 1000))
    system=SW.build_system(geom,M)
    prediction=SW.predict(system,xi,targets,route='corrector')
    if args.domain=='bracket':
        if evaluation_M!=128:raise ValueError('The deposited bracket reference has M128 receivers')
        with np.load(kgnet.DATA/'bracket_reference.npz') as f:
            exact=f['fine'][:len(xi)];free=f['free'][:len(xi)]
    else:
        free=references.phi(targets,xi);exact=free+references.corrector(args.domain,targets,xi)
    error=np.linalg.norm(prediction-exact,axis=1)/np.linalg.norm(exact-free,axis=1)
    pd.DataFrame({'query':np.arange(len(xi)),'corrector_error':error}).to_csv(out/'B2c_errors.csv',index=False)
    return dict(method='B2c',M=M,evaluation_grid_M=evaluation_M,sources=len(xi),median=float(np.median(error)),p95=float(np.quantile(error,.95)),
        factorization='Shortley-Weller, reused COLAMD sparse LU (not AMG)',formal_timing=False)


def sun_evaluate(args,out):
    """Original learned kernel, evaluated online in tiles; no dense operator cache."""
    from . import references
    ns=runtime.recorded(out)
    import paper1_cp5_sun_evaluation as N
    vendor=ROOT/'external/SgEncd_Green_Function'
    N.TRAIN_DIR=vendor/'Exp_Poisson2D/SgEncd_Green_Poisson2D/Train_SgEncd_Green_Poisson2D'
    model,metadata=N.load_model(out,ns['DEVICE'])
    M=args.M or 64
    data=kgnet.load_family('circle',M);mask=np.asarray(data['mask'],bool)
    _,_,pts,_,_=kgnet.core.cell_centered_grid(kgnet.domain('circle'),M)
    X=pts[mask.ravel()];xi=kgnet.test_sources('circle',args.count or 1000)
    prediction=N.point_fields(model,X,xi,ns['DEVICE']).numpy()
    C=references.corrector('circle',X,xi)
    e=np.linalg.norm(prediction-C,axis=1)/np.linalg.norm(C,axis=1)
    pd.DataFrame({'source_id':np.arange(len(xi)),'corrector_error':e}).to_csv(out/f'sun_points_M{M}.csv',index=False)
    kernel=ns['g47_lag_kernel_fft'](M,ns['DEVICE'],extended=False)
    apply=N.distributed_callable(ns,model,M,mask,torch.as_tensor(X,device=ns['DEVICE']),kernel)
    predicted=apply(data['f']).numpy();truth=data['u'].numpy()
    loads=np.linalg.norm((predicted-truth)[:,mask],axis=1)/np.linalg.norm(truth[:,mask],axis=1)
    pd.DataFrame({'query':np.arange(len(loads)),'rel_l2_error':loads}).to_csv(out/f'sun_loads_M{M}.csv',index=False)
    return dict(point_median=float(np.median(e)),distributed_mean=float(loads.mean()),M=M,metadata=metadata,formal_timing=False)


def sun_flower_evaluate(args,out):
    D,_,_=runtime.flower()
    import cp6_sun_flower as S
    import cp6_sun_evaluation as N
    from cp6_reference import SWReference
    vendor=ROOT/'external/SgEncd_Green_Function'
    S.TRAIN=vendor/'Exp_Poisson2D/SgEncd_Green_Poisson2D/Train_SgEncd_Green_Poisson2D'
    S.MODEL=S.TRAIN/'Models/FcNet/FcNet.py'
    torch.set_default_dtype(torch.float64)
    model=S.make_model().to('cuda').double().eval()
    model.load_state_dict(torch.load(out/'models/e4_sun_best.pt',map_location='cpu',weights_only=False)['model'])
    M=args.M or 64
    if M not in (64,128):raise ValueError('The published Sun flower receivers are M64/128')
    ref=SWReference({64:960,128:1152}[M]).factor(D.H_poly(1.))
    pts,mask,(hx,hy)=D.cell_grid(M);X=pts[mask.ravel()]
    loads=D.test_loads();F=np.stack([D.eval_load(L,X) for L in loads]+[D.jcp_load(X)])
    truth=np.stack([ref.restrict(ref.solve_load(lambda x,L=L:D.eval_load(L,x)),M) for L in loads]+[ref.restrict(ref.solve_load(D.jcp_load),M)])
    predicted=N.direct_loads(model,X,F,hx,hy)
    e=np.linalg.norm(predicted-truth,axis=1)/np.linalg.norm(truth,axis=1)
    pd.DataFrame({'query':np.arange(len(e)),'rel_l2_error':e}).to_csv(out/f'sun_flower_loads_M{M}.csv',index=False)
    xi=D.test_sources()[:args.count or 1000]
    C=N.corrector_fields(model,X,xi,D.H_poly(1.))
    exact=np.stack([ref.restrict(ref.solve_corrector(p),M) for p in xi])
    ec=np.linalg.norm(C-exact,axis=1)/np.linalg.norm(exact,axis=1)
    pd.DataFrame({'source_id':np.arange(len(ec)),'corrector_error':ec}).to_csv(out/f'sun_flower_points_M{M}.csv',index=False)
    return dict(distributed_mean=float(e[:50].mean()),jcp_load_error=float(e[-1]),corrector_median=float(np.median(ec)),M=M,formal_timing=False)
