"""Numerical recipes corresponding to the manuscript, not CSV replay."""
from __future__ import annotations
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch
import kgnet
from . import ROOT
from . import references, runtime

MAIN = {"circle": (16,3), "square": (1,3), "triangle": (16,5), "bracket": (10,2)}
# The deposited scoring code uses the rounded physical radius, not 3*h(M).
MASK_RADIUS = 11.72


def save_json(path, value):
    Path(path).write_text(json.dumps(value,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding="utf-8")


def relative(prediction, exact):
    n = np.linalg.norm(prediction-exact,axis=-1)
    d = np.linalg.norm(exact,axis=-1)
    if np.any(d <= 0):
        raise ValueError("A relative error requires a nonzero reference norm")
    return n/d


def selected_model(args):
    q,K = MAIN[args.domain]
    q = q if args.q is None else args.q
    K = K if args.K is None else args.K
    if args.refit:
        if not args.allow_training:
            raise ValueError("Pass --allow-training explicitly to fit a model")
        model = kgnet.fit(args.domain,q,K)["model"]
    else:
        model = kgnet.load_model(args.domain,q,K)
    return model


def grid(args, out):
    model = selected_model(args)
    grids = args.grids or [args.M or 64]
    results = []
    for M in grids:
        data = kgnet.load_family(args.domain,M)
        count = args.count or 50
        plan = kgnet.fft_plan(model,M)
        predicted = kgnet.distributed_field(model,data["f"][:count],plan).numpy()
        mask = np.asarray(data["mask"],bool)
        exact = data["u"][:count].numpy()
        errors = relative(predicted[:,mask],exact[:,mask])
        for i,e in enumerate(errors):
            results.append(dict(domain=args.domain,q=model.q,K=model.K,M=M,query=i,rel_l2_error=e,
                receivers=int(mask.sum()),model_scope="refit" if args.refit else "frozen",
                formal_timing=False))
        pd.DataFrame(results).to_csv(out/"per_load.csv",index=False)
        if args.save_fields:
            np.savez_compressed(out/f"fields_M{M}.npz",prediction=predicted,exact=exact,mask=mask)
        print(f"{args.domain}, q={model.q}, K={model.K}, M={M}: mean={errors.mean():.8e}",flush=True)
        del plan,predicted
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    frame = pd.DataFrame(results)
    summary = frame.groupby(["domain","q","K","M"]).rel_l2_error.agg(["mean","median","max","count"]).reset_index()
    summary.to_csv(out/"summary.csv",index=False)
    return summary.to_dict("records")


def points(args, out):
    model = selected_model(args)
    M = args.M or 128
    xi = kgnet.test_sources(args.domain,args.count or (200 if args.domain=="bracket" else 1000))
    _,_,pts,mask,_ = kgnet.core.cell_centered_grid(model.domain,M)
    X = pts[np.asarray(mask).ravel()]
    if args.domain=="bracket":
        if M != 128:
            raise ValueError("The frozen bracket reference is at M128 only; regenerate a new reference explicitly")
        with np.load(kgnet.DATA/"bracket_reference.npz") as ref:
            assert np.array_equal(ref["sources"][:len(xi)],xi)
            free = ref["free"][:len(xi)]
            exact = ref["fine"][:len(xi)]
            C = exact-free
            resolution = relative(ref["coarse"][:len(xi)]-free,C)
    else:
        C = references.corrector(args.domain,X,xi)
        free = references.phi(X,xi)
        exact = C+free
        resolution = np.full(len(xi),np.nan)
    predicted = kgnet.point_field(model,X,xi).numpy()
    error = predicted-exact
    ec = np.linalg.norm(error,axis=1)/np.linalg.norm(C,axis=1)
    keep = np.linalg.norm(X[None]-xi[:,None],axis=-1)>MASK_RADIUS
    em = np.linalg.norm(np.where(keep,error,0),axis=1)/np.linalg.norm(np.where(keep,exact,0),axis=1)
    distance = kgnet.core.g47_boundary_distance(model.domain,xi)
    frame = pd.DataFrame(dict(source_id=np.arange(len(xi)),x=xi[:,0],y=xi[:,1],
        boundary_distance=distance,near=distance<15,corrector_error=ec,masked_error=em,
        reference_resolution=resolution,mask_radius=MASK_RADIUS,receivers=len(X),M=M,
        q=model.q,K=model.K,domain=args.domain))
    frame.to_csv(out/"per_source.csv",index=False)
    summaries = []
    for label,index in (("all",np.ones(len(xi),bool)),("far",distance>=15),("near",distance<15)):
        if not index.any():
            continue
        summaries.append(dict(group=label,samples=int(index.sum()),corrector_median=float(np.median(ec[index])),
            corrector_p95=float(np.quantile(ec[index],.95)),masked_median=float(np.median(em[index])),masked_p95=float(np.quantile(em[index],.95))))
    pd.DataFrame(summaries).to_csv(out/"summary.csv",index=False)
    return summaries


def structural(args,out):
    model = selected_model(args)
    ns = runtime.load(out)
    results = []
    pairfile = kgnet.DATA/"structural"/f"wp1_pairs_{args.domain}_q{model.q}.npz"
    if not pairfile.exists():
        raise FileNotFoundError(f"No frozen pair set for {args.domain}, q={model.q}; do not invent a replacement")
    with np.load(pairfile) as a:
        x,xi = a["x"],a["xi"]
    n = args.count or len(x)
    x,xi = x[:n],xi[:n]
    # Paired evaluation uses the exact original point callable, not an n-by-n evaluation.
    forward = np.array([float(model.green_eval(a[None],b).cpu()[0]) for a,b in zip(x,xi)])
    backward = np.array([float(model.green_eval(b[None],a).cpu()[0]) for a,b in zip(x,xi)])
    asym = np.abs(forward-backward)
    _,_,gridpoints,mask,_ = kgnet.core.cell_centered_grid(model.domain,128)
    targets = gridpoints[np.asarray(mask).ravel()]
    scales = np.concatenate([np.max(np.abs(references.corrector(args.domain,targets,xi[i:i+8])),axis=1) for i in range(0,n,8)])
    data = pd.DataFrame(dict(x=x[:,0],y=x[:,1],xi_x=xi[:,0],xi_y=xi[:,1],forward=forward,
        backward=backward,absolute=asym,relative_G=asym/np.maximum(np.abs(forward),1e-14),relative_C=asym/scales))
    data.to_csv(out/"reciprocity_pairs.csv",index=False)
    for col in ("relative_G","relative_C"):
        results.append(dict(quantity=col,median=float(data[col].median()),p95=float(data[col].quantile(.95)),maximum=float(data[col].max()),pairs=n))
    facefile = kgnet.DATA/"structural"/f"wp1_faces_{args.domain}_q{model.q}.npz"
    if facefile.exists():
        with np.load(facefile) as a:
            faces,target,eps = a["faces"],a["receivers"],float(a["epsilon"])
        if args.count:
            faces,target = faces[:min(args.count,len(faces))],target[:min(100,len(target))]
        left = kgnet.point_field(model,target,faces[:,:2]-eps*faces[:,2:]).numpy()
        right = kgnet.point_field(model,target,faces[:,:2]+eps*faces[:,2:]).numpy()
        keep = np.linalg.norm(target[None]-faces[:,None,:2],axis=-1)>MASK_RADIUS
        jump = (np.abs(right-left)/np.maximum(np.abs(left),1e-14))[keep]
        pd.DataFrame({"relative_jump":jump}).to_csv(out/"jump_values.csv",index=False)
        results.append(dict(quantity="source_jump_G",median=float(np.median(jump)),p95=float(np.quantile(jump,.95)),maximum=float(jump.max()),faces=len(faces),receivers=len(target)))
    save_json(out/"normalization.json",dict(relative_G="abs(Ghat(x,xi)-Ghat(xi,x))/max(abs(Ghat(x,xi)),1e-14), historical protocol",relative_C="absolute asymmetry / max_receiver abs(C_reference)",mask_radius=MASK_RADIUS))
    return results


def fixed_case(args,out):
    module = "fixed_solver" if args.case=="solver" else "fixed_quadrature" if args.case=="fixed-grid" else "fixed_point"
    ns = runtime.fixed(module,out)
    ns.update(Q_SOLVER_LIST=[args.q] if args.q else [1,2,4],
        SECTION42_K_LIST=list(range(1,21)), POINT_SOURCE_DOMAIN_NAMES=(args.domain,),
        DISTRIBUTED_DOMAIN_NAMES=(args.domain,), Q_LIST=[args.q] if args.q else [1,2,4,6,8,10,12,14,16],
        K_LIST=[args.K] if args.K else list(range(1,11)))
    ns.update(SECTION43_ENGINE_REFERENCE_METHOD='fdm',SECTION43_GREEN_REFERENCE_M=128)
    if args.case=="solver":
        if args.q:
            ns["SECTION42_Q_LIST"]=[args.q]
        result,_ = ns["run_section_42_solver_selection"](M_eval=args.M or 160)
    elif args.case=="fixed-grid":
        if not args.allow_training:
            raise ValueError("The full fixed-load q,K sweep fits models; add --allow-training")
        domain=ns['DOMAINS'][args.domain];rows=[]
        for K in ([args.K] if args.K else [1,3,5,7]):
            for q in ([args.q] if args.q else [1,2,4,8,16]):
                trained=kgnet.fit(args.domain,q,K);model=trained['model']
                for M in (args.grids or [32,64,128,256,512,1024,2048]):
                    X,Y,_,mask,h=kgnet.core.cell_centered_grid(domain,M)
                    exact,source=ns['manufactured_solution'](domain,X,Y)
                    plan=kgnet.fft_plan(model,M,self_scheme='disk')
                    predicted=kgnet.distributed_field(model,torch.as_tensor(source)[None],plan).numpy()[0]
                    rows.append(dict(domain=args.domain,q=q,K=K,M=M,h=h,
                        rel_l2_error=float(np.linalg.norm((predicted-exact)[mask])/np.linalg.norm(exact[mask])),
                        fft='merged images; one convolution',self_scheme='equal-area-disk (historical refinement figures)',formal_timing=False))
                    pd.DataFrame(rows).to_csv(out/'numerical_results.csv',index=False)
                    del plan
                    if torch.cuda.is_available():torch.cuda.empty_cache()
        return rows
    elif args.case=="fd-monitor":
        if args.domain not in ("heptagon","engine_bracket"):
            raise ValueError("Use --domain heptagon or engine_bracket for the monitor study")
        reference = ns["_point_green_reference_data"](ns["DOMAINS"][args.domain])
        save_json(out/"reference.json",{k:v for k,v in reference.items() if np.isscalar(v)})
        return {"status":"computed","printed_monitor_table":"See notebook/stdout and original function"}
    else:
        if not args.allow_training:
            raise ValueError("The fixed-source map solves all requested q,K; add --allow-training")
        result,_ = ns["run_section_43_point_training_error"]()
    result.to_csv(out/"numerical_results.csv",index=False)
    return {"rows":len(result),"source":module,"recomputed":True}


def revision_case(args,out):
    out,E0,E1 = runtime.revision(out)
    ns = runtime.load(out)
    model = selected_model(args)
    if args.case=="refit":
        if not args.allow_training:
            raise ValueError("Per-source refits require --allow-training")
        return E1.point_comparison(out,ns,model,"E1a",args.M or 128,args.count or 1000,True)
    if args.case=="compression":
        if not args.allow_training:
            raise ValueError("Basis sensitivity refits require --allow-training")
        boundary = model.domain.sample_boundary(2000)[0]
        rows = []
        for factor in (.5,1.,2.):
            trace,_ = E0.install_basis(ns,model.domain,boundary,model.q,model.K,factor)
            fit = ns["train_lgnn_cellwise_gpu"](model.domain,model.q,model.K,n_sources=1024,n_boundary=2000,
                seed=2026,sources_per_cell=max(16,int(np.ceil(1024/model.q**2))),
                val_sources_per_cell=max(4,int(np.ceil(256/model.q**2))),rcond=1e-12)
            rows.append(E0.score_model(out,ns,fit["model"],str(factor),trace))
        return rows
    if args.case=="ranks":
        E0.SPECS = ((args.domain,model.q,model.K),)
        return E0.e0a(out,ns)
    if args.case=="profile":
        if not args.allow_training:
            raise ValueError("Profiling cold fits requires --allow-training")
        import e2_profile
        result = []
        for repeat in range(3):
            # The CLI starts each repeat in a fresh worker; direct use is diagnostic only.
            result.append(e2_profile.worker(out,args.domain,model.q,model.K,repeat,out/f"profile_r{repeat}.json"))
        return result
    raise ValueError(args.case)


def cube(args,out):
    extra.host_check(out)
    out,_,_ = runtime.revision(out)
    (out/"inputs").mkdir(exist_ok=True)
    shutil.copy2(ROOT/"experiments/frozen/cube_source.py",out/"inputs/section46_frozen.py")
    import e4_memory
    ns = e4_memory.load(out)
    modes = ("dirichlet","mixed") if args.mode=="both" else (args.mode,)
    records=[]
    grid_shape = tuple(args.grid3d or (50,50,25))
    for mode in modes:
        e4_memory.worker(out,mode,grid_shape,0,out/f"cube_{mode}.json")
        records.append(json.loads((out/f"cube_{mode}.json").read_text(encoding="utf-8")))
    return records


def backend(args,out):
    ns = runtime.load(out)
    model = selected_model(args)
    M = args.M or 32
    values = kgnet.load_family(args.domain,M)["f"][:args.count or 3]
    merged = kgnet.fft_plan(model,M)
    a = kgnet.distributed_field(model,values,merged).numpy()
    # Keep both original kernels/weights; do not replace either by a shorter image set.
    old=runtime.parity(out)
    plan,_=old['g47_lgnn_plan'](model.domain,M,{'model':model})
    b=old['g47_lgnn_predict'](values,plan,model.domain,model).cpu().numpy()
    return dict(relative_difference=float(np.linalg.norm(a-b)/np.linalg.norm(b)),M=M,q=model.q,K=model.K)


def variable(args,out):
    D,F,selection = runtime.flower()
    from cp6_g0 import load_model
    from cp6_kgnetv import KGNetV
    from cp6_reference import SWReference
    cp = ROOT/"data/frozen/flower"
    spec = selection[args.role]["spec"]
    M = args.M or 64
    if args.case=='variable-classical':
        from cp6_amend2_classical import ClassicalLaplace
        selected=pd.read_csv(ROOT/'data/published/cp6/e10_table8_rows.csv')
        selected=selected[(selected.M==M)&(selected.load==('point' if args.mode in ('point','jcp-point') else 'distributed'))]
        if selected.empty and (args.Ns is None or args.eta is None):
            raise ValueError('No published classical configuration at this M; supply explicit Ns and eta')
        Ns=args.Ns if args.Ns is not None else int(selected.iloc[0].N_s)
        eta=args.eta if args.eta is not None else float(selected.iloc[0].eta)
        adapter=ClassicalLaplace(M,Ns,eta,box=selection['box_bounds'],
                                 device='cuda' if torch.cuda.is_available() else 'cpu')
    else:
        _,domain,model,_ = load_model(cp,spec)
        adapter = F.FlowerAdapter(model,domain,M)
    solver = KGNetV(M,adapter.S0_apply,adapter.corrector0,device=adapter.device,rtol=1e-8,restart=50,max_iter=400)
    all_coef = D.all_test_coefficients()
    coefs = all_coef if args.all else [c for c in all_coef if c.name==args.field]
    if not coefs:
        raise ValueError(f"Unknown field {args.field}; choose one of {[c.name for c in all_coef]}")
    reference_grid = {64:960,128:1152,256:1280}.get(M)
    if reference_grid is None:
        raise ValueError("Published variable grids are 64,128,256")
    loads = D.test_loads()
    point_mode=args.mode in ('point','jcp-point')
    jcp_mode=args.mode in ('jcp-load','jcp-point')
    archive=pd.read_csv(ROOT/'data/published/cp6'/('e3_kgnetv_sources_persource.csv' if point_mode else 'e2_kgnetv_loads_perload.csv'))
    rows=[]
    for coef in coefs:
        solver.set_coefficient(coef)
        count=args.count or (1000 if point_mode else 10 if coef.meta["family"]=="H4" else 50)
        ref=SWReference(reference_grid).factor(coef)
        if point_mode:
            xi=D.JCP_SOURCES if jcp_mode else D.test_sources()[:count]
            exact=np.stack([ref.restrict(ref.solve_corrector(p),M) for p in xi])
            pred,it,rr=solver.solve_sources(xi,batch=min(100,len(xi)))
        elif jcp_mode:
            exact=ref.restrict(ref.solve_load(D.jcp_load),M)[None]
            values=D.jcp_load(solver.X)[None]
            pred,it,rr=solver.solve_loads(values)
        else:
            exact=np.stack([ref.restrict(ref.solve_load(lambda x,L=L:D.eval_load(L,x)),M) for L in loads[:count]])
            values=np.stack([D.eval_load(L,solver.X) for L in loads[:count]])
            pred,it,rr=solver.solve_loads(values)
        errors=relative(pred.cpu().numpy(),exact)
        if args.save_fields:
            np.savez_compressed(out/f'{coef.name}_M{M}_{"point" if point_mode else "load"}.npz',
                prediction=pred.cpu().numpy(),reference=exact,receivers=solver.X)
        # Original projected stopping is unchanged; apply the amended true-residual acceptance.
        threshold=pd.read_csv(ROOT/"data/published/cp6/R3_thresholds.csv")
        tau=float(threshold[(threshold.configuration==args.role)&(threshold.M==M)].iloc[0].tau)
        for i,(e,n,r) in enumerate(zip(errors,it.cpu().numpy(),rr.cpu().numpy())):
            prior=archive[(archive.configuration==args.role)&(archive.field==coef.name)&(archive.M==M)]
            prior=prior[prior['source_id' if point_mode else 'load_id']==i]
            if jcp_mode:prior=prior.iloc[:0]
            rho=float(prior.iloc[0]['rho_corrector' if point_mode else 'rho_load']) if len(prior) else np.nan
            row=dict(field=coef.name,configuration=args.role,M=M,query=i,error_raw=e,
                iterations=int(n),true_residual=float(r),accepted=bool(n>=0 and r<=tau),tau=tau,
                reference_M=reference_grid,resolution_status='same frozen reference metadata' if len(prior) else 'unchecked_new_run',
                rho=rho,error_resolved=bool(e>=2*rho) if np.isfinite(rho) else None,
                resolution_proxy=bool(prior.iloc[0].resolution_proxy) if len(prior) else None,
                method='M-V' if point_mode and args.case=='variable-classical' else 'B1-V' if args.case=='variable-classical' else 'KGNet-V',formal_timing=False)
            if point_mode:
                from cp6_kgnetv import masked_green_error
                row['masked_error_raw']=masked_green_error(pred[i].cpu().numpy(),exact[i],solver.X,xi[i],coef.s(solver.X),coef.s(xi[i:i+1])[0])
            rows.append(row)
        pd.DataFrame(rows).to_csv(out/"variable_loads.csv",index=False)
        print(coef.name,M,errors.mean(),flush=True)
    return rows


def classical(args,out):
    ns=runtime.recorded(out)
    cp=importlib.import_module("paper1_checkpoint2")
    if args.domain=="flower":
        args.case='variable-classical'
        return variable(args,out)
    M=args.M or 128
    if args.mode=='B2c':
        return extra.fdm_point(args,out)
    if args.mode in ("M","M+I"):
        domain=kgnet.domain(args.domain)
        _,_,points,mask,_=kgnet.core.cell_centered_grid(domain,M)
        X=points[np.asarray(mask).ravel()]
        source=kgnet.test_sources(args.domain,args.count or 1000)
        plan=cp.mfs_plan(ns,domain,args.Ns or 64,args.eta or 4.)
        plan['target']=torch.as_tensor(X,device=ns['DEVICE'],dtype=torch.float64)
        plan['basis']=torch.cat((cp.phi(plan['target'],plan['exterior']),torch.ones((len(X),1),device=ns['DEVICE'])),dim=1)
        prediction=cp.mfs_predict(plan,source,args.domain,mirrors=args.mode=="M+I").numpy()
        C=references.corrector(args.domain,X,source)
        exact=C+references.phi(X,source)
        errors=np.linalg.norm(prediction-exact,axis=1)/np.linalg.norm(C,axis=1)
    else:
        domain=kgnet.domain(args.domain)
        fac=ns["g47_mfs_factor"](cp.mfs_geometry(domain),args.Ns or 64,args.eta or 4.)
        plan=ns["g47_mfs_grid_plan"](domain,M,args.Ns or 64,args.eta or 4.,fac)
        data=kgnet.load_family(args.domain,M)
        mask=np.asarray(data["mask"],bool)
        prediction=ns["g47_mfs_predict"](data["f"][:args.count or 50],plan,domain).cpu().numpy()
        exact=data["u"][:args.count or 50].numpy()
        errors=relative(prediction[:,mask] if prediction.ndim==3 else prediction,exact[:,mask])
    pd.DataFrame({"query":np.arange(len(errors)),"relative_error":errors}).to_csv(out/"classical_errors.csv",index=False)
    return dict(mean=float(errors.mean()),median=float(np.median(errors)),p95=float(np.quantile(errors,.95)),method=args.mode,M=M,Ns=args.Ns,eta=args.eta,formal_timing=False)


def training(args,out):
    if not args.allow_training:
        raise ValueError("Training is opt-in: add --allow-training; Sun uses 30000 epochs")
    if not torch.cuda.is_available():
        raise RuntimeError("The archived neural training recipes require CUDA")
    extra.host_check(out)
    out=runtime.prepare(out)
    ns=runtime.recorded(out)
    if args.case=="neural-distributed":
        import paper1_cp5_neural as N
        width,modes={"circle":(32,16),"square":(32,20),"triangle":(64,16)}[args.domain]
        if args.method=="FNO":
            if args.domain!="square":raise ValueError("The published plain FNO is square only")
            width,modes=64,16
        return N.worker(out,dict(stage="E1" if args.method=="Geo-FNO" else "E2",method=args.method,
            domain=args.domain,M=args.M or 64,width=width,modes=modes,seed=args.seed or 20261009,offline_repeat=0))
    if args.case=="sun":
        vendor=ROOT/"external/SgEncd_Green_Function"
        if not vendor.exists():
            raise FileNotFoundError("Run python scripts/fetch_upstream.py --sun first")
        import paper1_cp5_sun as S
        S.VENDOR=vendor;S.ORIGINAL=vendor/"Exp_Poisson2D/SgEncd_Green_Poisson2D"
        S.TRAIN_DIR=S.ORIGINAL/"Train_SgEncd_Green_Poisson2D"
        S.SCRIPT=S.TRAIN_DIR/"train_SgEncd_Green_Poisson2D.py"
        S.AUTHOR_MODEL=S.ORIGINAL/"Data/Checkpoints/Poisson2D/simulation_0/model_best.pth.tar"
        S.AUTHOR_LOG=S.ORIGINAL/"Data/Checkpoints/Poisson2D/simulation_0/log.txt"
        return S.train_gate(out)
    raise ValueError("See docs/REPRODUCTION.md for the variable and point training entry points")


from . import extra

HANDLERS={"grid":grid,"points":points,"structural":structural,"solver":fixed_case,"fixed-map":fixed_case,
    "fd-monitor":fixed_case,"fixed-grid":fixed_case,"refit":revision_case,"compression":revision_case,
    "ranks":revision_case,"profile":extra.profile,"cube":cube,"backend":backend,"variable":variable,
    "classical":classical,"variable-classical":variable,"neural-distributed":training,"sun":training,
    "neural-point":extra.train_extra,"neural-flower":extra.train_extra,"sun-flower":extra.train_extra,
    "dirichlet":extra.dirichlet,"benchmark":extra.benchmark,"sun-evaluate":extra.sun_evaluate,
    "sun-flower-evaluate":extra.sun_flower_evaluate}
