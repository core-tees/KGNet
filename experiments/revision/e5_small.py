"""E5: archived-label audit, zero-online Sun bound, and operator estimates."""
from __future__ import annotations
import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator,svds
from threadpoolctl import threadpool_limits
import e1_plateau as E
from e2_profile import stop


def labels(root):
    root=Path(root);out=root/"E5";cfg=E.read(root/"config.json")
    if (out/"E5a_summary.json").exists():return
    prior=Path(cfg["CP5"]);cp4=Path(cfg["CP4"])
    ns=E.E0.scope(root)
    selected=pd.read_csv(prior/"e1_geofno_selected.csv")
    rows=[];records=[]
    for name in ("circle","square","triangle"):
        stop(root)
        model=selected[selected.domain.eq(name)].iloc[0]
        M=int(model.M)
        file=prior/"references"/f"neural_{name}_M{M}_labels.pt"
        data=torch.load(file,map_location="cpu",weights_only=False)
        parameters=E.read(prior/"config"/f"neural_{name}_M{M}_training_loads.json")
        params={k:np.asarray(v)[:100] for k,v in parameters["parameters"].items()}
        exact=ns["_evaluate_mms_family"](ns["DOMAINS"][name],M,params,output_dtype=np.float64)
        mask=np.asarray(data["mask"],bool)
        if not np.array_equal(mask,exact["mask"]):raise RuntimeError("Label/analytic receiver masks differ")
        active=mask.reshape(-1)
        reference=exact["u"].numpy().reshape(100,-1)[:,active]
        truth_f=exact["f"].numpy().reshape(100,-1)[:,active]
        stored_f=data["f_train"][:100].double().numpy()
        source_gap=np.linalg.norm(stored_f-truth_f)/np.linalg.norm(truth_f)
        if source_gap>2e-6:raise RuntimeError("Archived MMS parameters do not reproduce label inputs")
        label=data["u_train"][:100].double().numpy()
        error=np.linalg.norm(label-reference,axis=1)/np.linalg.norm(reference,axis=1)
        record=[dict(domain=name,M=M,training_index=i,label_rel_l2=float(e)) for i,e in enumerate(error)]
        records.extend(record)
        kg=next(r for r in E.read(Path(cfg["E1"])/"E1_FINAL_SUMMARY.json")["q_sweep"] if
                r["Domain"]==name and r["q"]==(1 if name=="square" else 16))
        ratio=float(error.mean()/float(model.E_mean))
        rows.append(dict(Domain=name,FD_grid=M,samples=100,Label_error_mean=float(error.mean()),
            Geo_FNO_test_error=float(model.E_mean),KGNet_E=kg["E"],KGNet_grid=256,
            KGNet_q=kg["q"],KGNet_K=kg["K"],Label_over_GeoFNO=ratio,above_0p3=ratio>=.3,
            stored_input_relative_gap=source_gap,label_dtype=str(data["u_train"].dtype),
            label_file=str(file),label_file_sha256=E.digest(file),
            reference="Analytic MMS at exactly the saved FNO output points; no interpolation"))
        del data,exact
    # Point Geo-FNO learns the corrector, not the singular full Green field.
    pointfile=cp4/"G9/point_addendum/references/geofno_point_labels_circle_M64.pt"
    data=torch.load(pointfile,map_location="cpu",weights_only=False)
    source=np.asarray(data["train_sources"][:100]);target=np.asarray(data["target"])
    domain=ns["DOMAINS"]["circle"]
    G=np.stack([ns["g47_reference_green"](domain,target,s) for s in source])
    free=-np.log(np.linalg.norm(target[None]-source[:,None],axis=-1))/(2*math.pi)
    C=G-free;lab=data["u_train"][:100].double().numpy()
    ec=np.linalg.norm(lab-C,axis=1)/np.linalg.norm(C,axis=1)
    far=np.linalg.norm(target[None]-source[:,None],axis=-1)>11.71875
    em=np.linalg.norm(np.where(far,lab-C,0),axis=1)/np.linalg.norm(np.where(far,G,0),axis=1)
    E.table(out/"E5a_point_circle_labels.csv",[dict(training_index=i,label_corrector_error=float(ec[i]),
            label_masked_green_error=float(em[i]),mask_radius=11.71875) for i in range(100)])
    E.table(out/"E5a_labels.csv",rows);E.table(out/"E5a_labels_per_sample.csv",records)
    E.write(out/"E5a_summary.json",dict(rows=rows,point_label_corrector_mean=float(ec.mean()),
          point_label_masked_green_mean=float(em.mean()),point_label_file=str(pointfile),
          point_label_sha256=E.digest(pointfile),new_training=False,
          KGNet_column_scope="Accepted q-sweep error at M256; explicitly not the FNO label grid",
          point_label_scope="SW corrector labels; reconstruct G by adding the analytic fundamental solution"))
    E.release()


def zero_online_bounds(root):
    root=Path(root);out=root/"E5";cfg=E.read(root/"config.json")
    if (out/"E5b_summary.json").exists():return
    cp5=Path(cfg["CP5"]);cp4=Path(cfg["CP4"]);cp6=Path(cfg["CP6"])
    sun=pd.read_csv(cp5/"e3_sun_timings.csv")
    lgnn=pd.read_csv(cp4/"wp1b_timings.csv")
    L=lgnn[lgnn.domain.eq("circle")&lgnn.method.eq("L")&lgnn.status.eq("ok")]
    rows=[]
    for M in (64,128):
        a=sun[sun.query_type.eq("point")&sun.M.eq(M)].iloc[0]
        b=L[L.M.eq(M)].iloc[-1]
        rows.append(dict(comparison="Point source, circle",M=M,A_Sun=float(a.A_s),A_KGNet=float(b.A_s),
            b_KGNet_s=float(b.b_s),Sun_online_assumed_s=0.,N_zero_online=(float(a.A_s)-float(b.A_s))/float(b.b_s),
            scope="Uses archived same-grid point timing; no comparable-error assertion implied",
            source_Sun=str(cp5/"e3_sun_timings.csv"),source_KGNet=str(cp4/"wp1b_timings.csv")))
    for kind,sfile,kfile in (("Distributed","e4_sun_loads.csv","e2_kgnetv_loads.csv"),
                            ("Point","e4_sun_sources.csv","e3_kgnetv_sources.csv")):
        a=pd.read_csv(cp6/"amendment2"/sfile);b=pd.read_csv(cp6/"amendment2"/kfile)
        for M in (64,128):
            S=a[a.field.eq("H1")&a.M.eq(M)].iloc[0]
            K=b[b.field.eq("H1")&b.M.eq(M)&b.configuration.eq("accurate")].iloc[0]
            rows.append(dict(comparison=f"{kind}, flower H1",M=M,A_Sun=float(S.A),A_KGNet=float(K.A),
                b_KGNet_s=float(K.b),Sun_online_assumed_s=0.,N_zero_online=(float(S.A)-float(K.A))/float(K.b),
                scope="Archived b already is batch wall time divided by query count; do not divide it twice",
                source_Sun=str(cp6/"amendment2"/sfile),source_KGNet=str(cp6/"amendment2"/kfile)))
    E.table(out/"E5b_zero_online_bounds.csv",rows)
    E.write(out/"E5b_summary.json",dict(rows=rows,
         formula="N0=(A_Sun-A_KGNet)/b_KGNet with Sun b set to zero; cost algebra, not an accuracy comparison",
         author_circle=E.read(cp5/"e3_sun/config.json"),author_flower=E.read(cp6/"e4_author_source_audit.json"),
         no_new_Sun_training=True))


class FineReference:
    """Coarse density -> refined SW solve -> bilinear coarse receivers, with exact adjoint."""
    def __init__(self,D,SWReference,M,factor):
        self.M=M;self.factor=factor
        point,mask,(hx,hy)=D.cell_grid(M);self.X=point[mask.reshape(-1)]
        self.area=hx*hy;self.active=np.flatnonzero(mask.reshape(-1));n=len(self.active)
        unit=D.Coefficient("unit_Laplace",lambda x:np.ones(x.shape[:-1]),lambda x:np.ones(x.shape[:-1]),
                           lambda x:np.zeros(x.shape[:-1]),dict(family="unit"))
        ref=SWReference(M*factor).factor(unit)
        self.ref=ref;fine=M*factor
        lookup=-np.ones(M*M,dtype=np.int64);lookup[self.active]=np.arange(n)
        xmin,_,ymin,_=D.BOX
        ix=np.floor((ref.xa[:,0]-xmin)/hx).astype(int).clip(0,M-1)
        iy=np.floor((ref.xa[:,1]-ymin)/hy).astype(int).clip(0,M-1)
        col=lookup[iy*M+ix];valid=(col>=0)&(~ref.collapsed)
        self.P=coo_matrix((np.ones(valid.sum()),(np.flatnonzero(valid),col[valid])),shape=(len(ref.active),n)).tocsr()
        fine_lookup=-np.ones(fine*fine,dtype=np.int64);fine_lookup[ref.active]=np.arange(len(ref.active))
        x=(self.X[:,0]-xmin)/ref.hx-.5;y=(self.X[:,1]-ymin)/ref.hy-.5
        x0=np.floor(x).astype(int);y0=np.floor(y).astype(int);tx=x-x0;ty=y-y0
        rr=[];cc=[];vv=[]
        for dx,dy,w in ((0,0,(1-tx)*(1-ty)),(1,0,tx*(1-ty)),(0,1,(1-tx)*ty),(1,1,tx*ty)):
            xx=x0+dx;yy=y0+dy;inside=(xx>=0)&(xx<fine)&(yy>=0)&(yy<fine)
            c=-np.ones(n,dtype=np.int64);c[inside]=fine_lookup[yy[inside]*fine+xx[inside]]
            ok=c>=0;rr.extend(np.flatnonzero(ok));cc.extend(c[ok]);vv.extend(w[ok])
        self.R=coo_matrix((vv,(rr,cc)),shape=(n,len(ref.active))).tocsr()
        self.shape=(n,n)
        self.partial_receiver_rows=int(np.count_nonzero(np.asarray(self.R.sum(axis=1)).ravel()<1-1e-12))

    def matvec(self,x):
        return np.asarray(self.R@self.ref.lu.solve(np.asarray(self.P@np.asarray(x).reshape(-1)))).reshape(-1)

    def rmatvec(self,x):
        return np.asarray(self.P.T@self.ref.lu.solve(np.asarray(self.R.T@np.asarray(x).reshape(-1)),trans="T")).reshape(-1)


def minimum_singular(reference,V,root,field):
    calls=[0]
    def apply(x):
        stop(root);x=np.asarray(x).reshape(-1);calls[0]+=1
        if calls[0]%100==0:E.progress(root,"E5c_singular",status="running",field=field,matvecs=calls[0])
        return x+reference.matvec(V*x)
    def adjoint(x):
        stop(root);x=np.asarray(x).reshape(-1)
        return x+V*reference.rmatvec(x)
    op=LinearOperator(reference.shape,matvec=apply,rmatvec=adjoint,dtype=np.float64)
    rng=np.random.default_rng(20261022);u=rng.normal(size=len(V));v=rng.normal(size=len(V))
    gap=abs(u@apply(v)-adjoint(u)@v)/(np.linalg.norm(u)*np.linalg.norm(v))
    if gap>1e-10:raise RuntimeError("Non-symmetric SW adjoint check failed")
    left,s,right=svds(op,k=1,which="SM",solver="propack",tol=1e-4,maxiter=2000,random_state=20261022)
    sigma=float(s[0]);a=left[:,0];b=right[0]
    residual=max(np.linalg.norm(apply(b)-sigma*a),np.linalg.norm(adjoint(a)-sigma*b))
    if sigma<=0 or residual>5e-4*(1+sigma):raise RuntimeError("Smallest singular estimate did not meet its residual criterion")
    return dict(kappa_V=1/sigma,sigma_min=sigma,singular_residual=float(residual),
                adjoint_gap=float(gap),matvec_calls=calls[0],svds_solver="propack",svds_tol=1e-4)


def operator_estimates(root):
    root=Path(root);out=root/"E5";cfg=E.read(root/"config.json")
    if (out/"E5c_summary.json").exists():return
    cp6=Path(cfg["CP6"])
    sys.path.insert(0,str(E.WORKSPACE/"paper1_checkpoint6"))
    from cp6_driver import MATERIALS
    sys.path.insert(0,str(MATERIALS))
    import cp6_definitions as D
    from cp6_reference import SWReference
    from cp6_g0 import load_model
    from cp6_flower_runtime import FlowerAdapter,cleanup
    selected=E.read(cp6/"g0_selected.json");D.BOX=tuple(selected["box_bounds"])
    M=128
    with threadpool_limits(limits=8):
        E.progress(root,"E5c_reference",status="running",M=M,refinement=4)
        ref=FineReference(D,SWReference,M,4)
        rng=np.random.default_rng(20261022);z=rng.choice([-1.,1.],size=(30,ref.shape[0]))
        reference=np.stack([ref.matvec(v) for v in z])
        E.progress(root,"E5c_reference",status="running",M=M,refinement=6)
        check=FineReference(D,SWReference,M,6)
        refined=np.stack([check.matvec(v) for v in z])
        del check
        flower_ns,domain,model,_=load_model(cp6,selected["accurate"]["spec"])
        adapter=FlowerAdapter(model,domain,M)
        if not np.allclose(adapter.X,ref.X,rtol=0,atol=1e-14):raise RuntimeError("Operator receiver grids differ")
        with torch.inference_mode():prediction=adapter.S0_apply(torch.from_numpy(z)).cpu().numpy()
        squared=np.sum((prediction-reference)**2,axis=1)
        epsilon=float(np.sqrt(squared.mean()))
        upper=float(np.sqrt(squared.mean()+1.645*squared.std(ddof=1)/math.sqrt(30)))
        resolution=float(np.sqrt(np.mean(np.sum((reference-refined)**2,axis=1))))
        literal=float(np.sqrt(ref.area*squared.mean()))
        np.savez_compressed(out/"E5c_probes.npz",z=z,S_ref4_z=reference,S_ref6_z=refined,S_hat_z=prediction)
        cleanup();del adapter,model,flower_ns
        E.release()
        h4=D.h4_test_fields()
        fields=[D.H_poly(1),D.H_poly(64),D.H_osc(.6),
            next(c for c in h4 if c.meta["sigma"]==1. and c.meta["ell"]==.25),
            next(c for c in h4 if c.meta["sigma"]==2. and c.meta["ell"]==.1)]
        rows=[]
        for coef in fields:
            stop(root);path=out/"cases"/f"{coef.name}_singular.json"
            V=np.concatenate([coef.q(ref.X[i:i+8192]) for i in range(0,len(ref.X),8192)])
            vmax=float(np.max(np.abs(V)))
            if path.exists():info=E.read(path)
            else:
                E.progress(root,"E5c_singular",status="running",field=coef.name)
                try:info=dict(status="estimated",**minimum_singular(ref,V,root,coef.name))
                except E.PauseRequested:raise
                except Exception as error:info=dict(status="estimate_failed",error=str(error),kappa_V=None)
                E.write(path,info)
            product=info["kappa_V"]*epsilon*vmax if info["kappa_V"] is not None else None
            rows.append(dict(Field=coef.name,M=M,V_inf_over_Lambda1=vmax/D.LAMBDA1,V_inf=vmax,
                epsilon0_HS_estimate=epsilon,epsilon0_HS_upper95_approx=upper,reference_HS_change_4_to_6=resolution,
                kappa_V_estimate=info["kappa_V"],Product=product,Below1=product<1 if product is not None else None,
                Product_with_reference_change=info["kappa_V"]*(epsilon+resolution)*vmax if product is not None else None,
                literal_area_scaled_epsilon=literal,status=info["status"],parameters=str(coef.meta)))
            E.table(out/"E5c_proposition_estimates.csv",rows)
        E.write(out/"E5c_summary.json",dict(rows=rows,probes=30,seed=20261022,M=M,reference_refinements=[4,6],
            receiver_interpolation="Bilinear at identical coarse cell centres; outside-domain fine values are zero Dirichlet",
            density_prolongation="Piecewise constant coarse density on refined active cells; collapsed SW RHS rows set to zero",
            adjoint="Explicit P^T A_f^{-T} R^T, not an assumed symmetric inverse",
            coarse_cell_area=ref.area,partial_receiver_rows=ref.partial_receiver_rows,
            HS_normalization="S matrices already include source integration. For sign probes, mean ||(S_hat-S_ref)z||_2^2 estimates HS^2. Equivalently use z/sqrt(area) and multiply output squared norms by area.",
            literal_protocol_column="Also reports sqrt(area*mean squared norm) for unnormalized sign probes; this has an extra area factor and is not used to certify the operator bound.",
            caution="Stochastic HS, resolution and smallest-singular estimates do not certify the continuum theorem; below-one entries are estimates only.",
            all_estimates_succeeded=all(r["status"]=="estimated" for r in rows)))


def run(root):
    root=Path(root)
    if not (root/"E4/E4_FINAL_SUMMARY.json").exists():raise RuntimeError("Complete E4 before E5")
    for name,fn in (("labels",labels),("Sun_bounds",zero_online_bounds),("operator",operator_estimates)):
        stop(root);E.progress(root,"E5_"+name,status="running");fn(root)
    summary={key:E.read(root/"E5"/file) for key,file in
        (("E5a","E5a_summary.json"),("E5b","E5b_summary.json"),("E5c","E5c_summary.json"))}
    E.write(root/"E5/E5_FINAL_SUMMARY.json",summary)
    E.progress(root,"E5_complete",status="complete" if summary["E5c"]["all_estimates_succeeded"] else "complete_with_unresolved_estimates")
