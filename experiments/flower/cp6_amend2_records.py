"""Amendment 2 R1/R2: CPU-only record corrections, retaining every original column."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

from cp6_driver import ROOT, MATERIALS, prepare_run, read_json, write_json, sha256,refresh_manifest
sys.path.insert(0,str(MATERIALS))
import cp6_definitions as D

PROTOCOL='review-v8-paper1-cp6-amend2-20261017'
ITEMS=('R1','R2','R3','V1','E10a','E10b','E10c','E12')


def read(file):
    return pd.read_csv(file,float_precision='round_trip')


def prepare(directory=None):
    source=Path(directory or prepare_run())
    out=source/'amendment2'
    for name in ('code','tables','resolution','diagnostics','logs','e23_cases','v1_predictions'):
        (out/name).mkdir(parents=True,exist_ok=True)
    D.BOX=tuple(read_json(source/'g0_selected.json')['box_bounds'])
    for name in ('delivery_status.csv','file_manifest.csv'):
        copy=out/(Path(name).stem+'_v1.csv')
        if not copy.exists():shutil.copy2(source/name,copy)
    shutil.copy2(ROOT/'cp6/checkpoint6_amendment_2.md',out/'checkpoint6_amendment_2.md')
    if not (out/'protocol.json').exists():
        write_json(out/'protocol.json',dict(protocol=PROTOCOL,original_measurements_replaced=False,
            amendment_sha256=sha256(out/'checkpoint6_amendment_2.md'),GPU_training=False,
            proxy_load_rule='95th percentile of checked same-family/sigma/ell/M load resolutions; separate JCP load',
            proxy_source_rule='95th percentile in the same boundary-distance band and same family/sigma/ell/M',
            censor_case='e < 2*rho for that case',censor_statistic='report numerical statistic iff stat(e) > 2*stat(rho)',
            unknown_resolution='not replaced by zero; unknown flag retained',E12='not_run: optional, not authorized'))
    return source,out


def delivery(source,item,status,reason):
    frame=read(source/'delivery_status.csv')
    if item not in set(frame.item):
        frame=pd.concat([frame,pd.DataFrame([dict(item=item,status=status,reason=reason)])],ignore_index=True)
    else:frame.loc[frame.item.eq(item),['status','reason']]=[status,reason]
    frame.to_csv(source/'delivery_status.csv',index=False)


def save_version(out,name,frame,original=None):
    file=out/name
    file.parent.mkdir(parents=True,exist_ok=True)
    old=file.with_name(file.stem+'_v1'+file.suffix)
    if original is not None and Path(original).exists() and not old.exists():shutil.copy2(original,old)
    frame.to_csv(file,index=False)
    if original is not None and Path(original).exists():
        previous=read(original)
        pd.testing.assert_frame_equal(previous,read(file)[list(previous.columns)],check_dtype=False,check_exact=True)


def band_ids(distance):
    return np.clip(np.searchsorted(D.BANDS,distance,side='left')-1,0,len(D.BANDS)-2)


class Resolution:
    def __init__(self,source,out):
        self.source,self.out=Path(source),Path(out)
        self.coefficients={c.name:c for c in D.all_test_coefficients()}
        self.data={}

    def calculate(self,field,M):
        key=(field,int(M))
        if key in self.data:return self.data[key]
        file=self.out/'resolution'/f'{field}_M{M}.npz'
        if file.exists():
            with np.load(file) as data:self.data[key]={k:data[k] for k in data.files}
            return self.data[key]
        checked=self.source/'e1_references'/f'{field}_M{M}_check.npz'
        if not checked.exists():return None
        with np.load(checked) as check,np.load(self.source/'e1_references'/f'{field}_M{M}_reference.npz') as ref:
            X,xi=ref['receivers'],ref['source_coordinates']
            assert np.array_equal(X,check['receivers']) and np.array_equal(xi,check['source_coordinates'])
            rho_u=np.linalg.norm(ref['loads']-check['loads'],axis=1)/np.linalg.norm(ref['loads'],axis=1)
            rho_jcp=np.linalg.norm(ref['jcp_load']-check['jcp_load'])/np.linalg.norm(ref['jcp_load'])
            rC=np.empty(len(xi));rG=np.empty(len(xi));denom=np.empty(len(xi))
            C,Ccheck=ref['sources'],check['sources']
            coef=self.coefficients[field];sx=coef.s(X);sy=coef.s(xi)
            for j,p in enumerate(xi):
                diff=C[j]-Ccheck[j]
                rC[j]=np.linalg.norm(diff)/np.linalg.norm(C[j])
                far=np.linalg.norm(X-p,axis=1)>D.MASK_RADIUS
                G=C[j,far]+D.phi(X[far],p)/(sx[far]*sy[j])
                denom[j]=np.linalg.norm(G)
                rG[j]=np.linalg.norm(diff[far])/denom[j] if denom[j]>0 else np.inf
            dist=D.distance_to_boundary(xi) if len(xi) else np.empty(0)
            result=dict(rho_load=rho_u,rho_jcp=np.array(rho_jcp),rho_corrector=rC,rho_masked=rG,
                green_reference_norm_far=denom,xi=xi,distance=dist,band=band_ids(dist),labels=ref['source_labels'])
        np.savez(file,**result);self.data[key]=result
        print(f'[amend2 resolution] {field} M={M}: {len(rho_u)} loads, {len(xi)} sources',flush=True)
        return result

    def donors(self,field,M,need_sources=False):
        coef=self.coefficients[field]
        keys=('family','sigma','ell')
        candidates=[]
        for name,other in self.coefficients.items():
            if any(coef.meta.get(k)!=other.meta.get(k) for k in keys):continue
            result=self.calculate(name,M)
            if result is not None and (not need_sources or len(result['xi'])):candidates.append((name,result))
        if not candidates:raise ValueError(f'No prescribed resolution donor for {field}, M={M}')
        return candidates

    def load(self,field,M,index):
        direct=self.calculate(field,M)
        if direct is not None:return float(direct['rho_load'][int(index)] if index>=0 else direct['rho_jcp']),False,field
        donors=self.donors(field,M)
        values=np.concatenate([r['rho_load'] if index>=0 else np.atleast_1d(r['rho_jcp']) for _,r in donors])
        return float(np.quantile(values,.95)),True,';'.join(name for name,_ in donors)

    def point(self,field,M,index,distance,x,y):
        direct=self.calculate(field,M)
        if direct is not None and len(direct['xi']):
            # Prior CSV aggregation can lose the final binary digit; source IDs
            # and the original NPZ coordinates remain the authoritative pairing.
            assert np.allclose(direct['xi'][int(index)],np.array([x,y]),rtol=0,atol=2e-15)
            return float(direct['rho_corrector'][int(index)]),float(direct['rho_masked'][int(index)]),False,field
        band=int(band_ids(distance));donors=self.donors(field,M,True)
        cr=[];gr=[]
        for _,data in donors:
            select=(data['band']==band)&(data['labels']=='test')
            cr.extend(data['rho_corrector'][select]);gr.extend(data['rho_masked'][select])
        if not cr:raise ValueError(f'No source resolution samples in donor band {band}: {field}, M={M}')
        return float(np.quantile(cr,.95)),float(np.quantile(gr,.95)),True,';'.join(name for name,_ in donors)


def censored(error,rho):
    return bool(error<2*rho) if np.isfinite(rho) else (True if np.isinf(rho) else pd.NA)


def correct_loads(frame,res):
    values=[res.load(r.field,int(r.M),int(r.load_id)) for r in frame.itertuples()]
    out=frame.copy();out['rho_load']=[v[0] for v in values]
    out['resolution_proxy']=[v[1] for v in values];out['resolution_proxy_source']=[v[2] for v in values]
    error_column=next(k for k in ('err_raw','rel_l2_error','error_raw') if k in out)
    flags=[censored(e,r) for e,r in zip(out[error_column],out.rho_load)]
    out['below_reference_resolution_amend2']=pd.array(flags,dtype='boolean')
    out['load_below_reference_resolution_amend2']=out.below_reference_resolution_amend2
    out['error_amend2']=np.where(out.below_reference_resolution_amend2.to_numpy(dtype=bool,na_value=True),np.nan,out[error_column])
    return out


def correct_points(frame,res):
    out=frame.copy()
    values=[res.point(r.field,int(r.M),int(r.source_id),r.distance_to_boundary,r.x,r.y) for r in out.itertuples()]
    for col,index in (('rho_corrector',0),('rho_masked',1),('resolution_proxy',2),('resolution_proxy_source',3)):
        out[col]=[v[index] for v in values]
    for kind in ('corrector','masked'):
        flags=[censored(e,r) for e,r in zip(out[f'err_{kind}_raw'],out[f'rho_{kind}'])]
        out[f'{kind}_below_reference_resolution_amend2']=pd.array(flags,dtype='boolean')
        out[f'err_{kind}_amend2']=np.where(np.asarray(flags,dtype=bool),np.nan,out[f'err_{kind}_raw'])
    return out


FUNCTIONS={'mean':np.mean,'median':np.median,'max':np.max,'p95':lambda a:np.quantile(a,.95)}


def statistic(raw,rho,fun):
    rho_stat=float(fun(np.asarray(rho)))
    bound=2*rho_stat
    flag=bool(raw<=bound)
    return dict(value=np.nan if flag else float(raw),bound=bound,censored=flag,
        display=f'< {bound:.6e}' if flag else f'{raw:.6e}')


def add_stat(row,key,raw,rho,fun):
    result=statistic(raw,rho,fun)
    row[key+'_amend2']=result['value']
    row[key+'_bound_amend2']=result['bound']
    row[key+'_below_reference_resolution_amend2']=result['censored']
    row[key+'_display_amend2']=result['display']


def load_summary(original,details,selection,res=None):
    rows=[]
    for _,record in original.iterrows():
        row=record.to_dict();part=selection(record,details)
        for key,label in (('E_mean','mean'),('E_median','median'),('E_max','max')):
            raw=float(row.get(key+'_raw',row[key]));add_stat(row,key,raw,part[part.load_id.ge(0)].rho_load,FUNCTIONS[label])
        if 'E_jcp_load' in row:
            jcp=part[part.load_id.eq(-1)]
            rho=jcp.rho_load if len(jcp) else [res.load(row['field'],int(row['M']),-1)[0]] if res else None
            if rho is not None:add_stat(row,'E_jcp_load',float(row.get('E_jcp_load_raw',row['E_jcp_load'])),rho,np.mean)
        row['resolution_proxy']=bool(part.resolution_proxy.any())
        rows.append(row)
    return pd.DataFrame(rows)


def point_summary(original,details,selection):
    rows=[]
    for _,record in original.iterrows():
        row=record.to_dict();part=selection(record,details)
        part=part[part.source_type.eq('test')]
        for label,group in (('overall',part),('near',part[part.distance_to_boundary.lt(D.NEAR_DISTANCE)]),
                            ('far',part[part.distance_to_boundary.ge(D.NEAR_DISTANCE)])):
            for kind in ('corrector','masked'):
                for name,fun in FUNCTIONS.items():
                    key=f'err_{kind}_{label}_{name}'
                    raw=float(row[key+'_raw'])
                    add_stat(row,key,raw,group[f'rho_{kind}'],fun)
        row['resolution_proxy']=bool(part.resolution_proxy.any());rows.append(row)
    return pd.DataFrame(rows)


def run(directory=None):
    source,out=prepare(directory);res=Resolution(source,out)
    for file in sorted((source/'e1_references').glob('*_check.npz')):
        field,grid=file.stem.rsplit('_M',1)
        res.calculate(field,int(grid.split('_')[0]))
    bands=[]
    for (field,M),data in res.data.items():
        for i,(lo,hi) in enumerate(zip(D.BANDS[:-1],D.BANDS[1:])):
            select=(data['band']==i)&(data['labels']=='test')
            if not select.any():continue
            row=dict(field=field,M=M,band=i,distance_lower=lo,distance_upper=hi,n=int(select.sum()),resolution_proxy=False)
            for kind in ('corrector','masked'):
                for name in ('median','p95','max'):row[f'rho_{kind}_{name}']=float(FUNCTIONS[name](data[f'rho_{kind}'][select]))
            bands.append(row)
    pd.DataFrame(bands).to_csv(out/'R2_resolution_by_band.csv',index=False)

    load_original=read(source/'e2_kgnetv_loads_perload.csv')
    loads=correct_loads(load_original,res)
    save_version(out,'e2_kgnetv_loads_perload.csv',loads,source/'e2_kgnetv_loads_perload.csv')
    points=correct_points(read(source/'e3_kgnetv_sources_persource.csv'),res)
    save_version(out,'e3_kgnetv_sources_persource.csv',points,source/'e3_kgnetv_sources_persource.csv')
    save_version(out,'e3_jcp_sources.csv',points[points.source_type.eq('jcp')],source/'e3_jcp_sources.csv')
    select_kg=lambda r,d:d[d.configuration.eq(r.configuration)&d.field.eq(r.field)&d.M.eq(r.M)]
    load_cases=load_summary(read(source/'e2_kgnetv_loads.csv'),loads,select_kg,res)
    jcp_rows=[]
    for row in load_cases.itertuples():
        rho,proxy,donor=res.load(row.field,int(row.M),-1)
        flag=censored(row.E_jcp_load_raw,rho)
        jcp_rows.append(dict(configuration=row.configuration,field=row.field,family=row.family,M=row.M,
            load_id=-1,err_raw=row.E_jcp_load_raw,rho_load=rho,resolution_proxy=proxy,
            resolution_proxy_source=donor,below_reference_resolution_amend2=flag,
            error_amend2=np.nan if flag else row.E_jcp_load_raw))
    save_version(out,'e2_kgnetv_jcp_loads.csv',pd.DataFrame(jcp_rows))
    point_cases=point_summary(read(source/'e3_kgnetv_sources.csv'),points,select_kg)
    save_version(out,'e2_kgnetv_loads.csv',load_cases,source/'e2_kgnetv_loads.csv')
    save_version(out,'e3_kgnetv_sources.csv',point_cases,source/'e3_kgnetv_sources.csv')
    method_points=[points.assign(method='KGNet-V')]
    sun_loads=[];sun_points=[]
    for M in (64,128):
        with np.load(source/'remaining_cases'/f'E4_M{M}_fields.npz') as data:
            f=pd.DataFrame(dict(field='H1',M=M,load_id=list(range(50))+[-1],err_raw=data['load_errors']))
        sun_loads.append(correct_loads(f,res))
        old=read(source/f'e4_sun_sources_M{M}_persource.csv')
        p=correct_points(old.assign(field='H1',M=M),res)
        save_version(out,f'e4_sun_sources_M{M}_persource.csv',p,source/f'e4_sun_sources_M{M}_persource.csv')
        sun_points.append(p)
    sun_loads=pd.concat(sun_loads,ignore_index=True);sun_points=pd.concat(sun_points,ignore_index=True)
    save_version(out,'e4_sun_loads_perload.csv',sun_loads)
    method_points.append(sun_points.assign(method='Sun et al.',configuration=''))
    select_grid=lambda r,d:d[d.M.eq(r.M)]
    sun_load_cases=load_summary(read(source/'e4_sun_loads.csv'),sun_loads,select_grid)
    sun_point_cases=point_summary(read(source/'e4_sun_sources.csv'),sun_points,select_grid)
    save_version(out,'e4_sun_loads.csv',sun_load_cases,source/'e4_sun_loads.csv')
    save_version(out,'e4_sun_sources.csv',sun_point_cases,source/'e4_sun_sources.csv')

    geo_points=correct_points(read(source/'e6_geofno_sources_persource.csv').assign(field='H1',M=64),res)
    save_version(out,'e6_geofno_sources_persource.csv',geo_points,source/'e6_geofno_sources_persource.csv')
    geo_point_cases=point_summary(read(source/'e6_geofno_sources.csv'),geo_points,select_grid)
    save_version(out,'e6_geofno_sources.csv',geo_point_cases,source/'e6_geofno_sources.csv')
    method_points.append(geo_points.assign(method='Geo-FNO',configuration=''))
    geo_loads=[]
    for record in read(source/'e5_selected_seeds.csv').itertuples():
        tag=f'E5_w{record.width}_m{record.modes}_s{record.seed}'
        with np.load(source/'remaining_cases'/f'{tag}_fields.npz') as data:
            f=pd.DataFrame(dict(field='H1',M=64,seed=record.seed,load_id=list(range(50))+[-1],err_raw=data['errors']))
        geo_loads.append(correct_loads(f,res))
    geo_loads=pd.concat(geo_loads,ignore_index=True)
    save_version(out,'e5_geofno_loads_perload.csv',geo_loads)
    geo_load_cases=load_summary(read(source/'e5_geofno_loads.csv'),geo_loads,select_grid)
    save_version(out,'e5_geofno_loads.csv',geo_load_cases,source/'e5_geofno_loads.csv')

    across_loads=correct_loads(read(source/'e7_geofno_a_perload.csv').assign(M=64),res)
    save_version(out,'e7_geofno_a_perload.csv',across_loads,source/'e7_geofno_a_perload.csv')
    select_seed=lambda r,d:d[d.field.eq(r.field)&d.seed.eq(r.seed)]
    across_cases=load_summary(read(source/'e7_geofno_a_byfield_byseed.csv'),across_loads,select_seed)
    save_version(out,'e7_geofno_a_byfield_byseed.csv',across_cases,source/'e7_geofno_a_byfield_byseed.csv')
    across_groups=read(source/'e7_geofno_a.csv')
    rows=[]
    for _,record in across_groups.iterrows():
        row=record.to_dict();grp=across_loads[across_loads.family.eq(row['field_group'])]
        for key,name in (('E_mean','mean'),('E_median','median'),('E_max','max')):
            add_stat(row,key,row[key],grp.rho_load,FUNCTIONS[name])
        grp=loads[(loads.family==row['field_group'])&(loads.configuration=='accurate')&(loads.M==64)]
        for key,name in (('KGNet_E_mean','mean'),('KGNet_E_median','median'),('KGNet_E_max','max')):
            add_stat(row,key,row[key],grp.rho_load,FUNCTIONS[name])
        rows.append(row)
    across_groups=pd.DataFrame(rows)
    save_version(out,'e7_geofno_a.csv',across_groups,source/'e7_geofno_a.csv')

    all_points=pd.concat(method_points,ignore_index=True)
    correct_bands(source,out,all_points)
    regenerate_tables(source,out,load_cases,point_cases,sun_load_cases,sun_point_cases,geo_load_cases,geo_point_cases,
                      across_cases,across_groups,loads,points,res)
    for stage,frame in (('E2',load_cases),('E3',point_cases)):
        for _,row in frame.iterrows():
            key=f'{stage}_{row.configuration}_{row.field}_M{int(row.M)}'
            original=read_json(source/'e23_cases'/f'{key}.json')
            original.update({k:v for k,v in row.items() if k not in original})
            write_json(out/'e23_cases'/f'{key}.json',original)
    root_cause(source,out,res,points)
    for item in ITEMS:
        status='delivered' if item in ('R1','R2') else 'not_run'
        reason='Per-case resolution and corrected censoring; original columns preserved' if status=='delivered' else 'Awaiting R1-V1 stage completion' if item!='E12' else 'Optional Sun control; not authorized'
        delivery(source,item,status,reason)
    write_json(out/'progress.json',dict(protocol=PROTOCOL,status='records_complete_GPU_diagnostics_pending',
        completed=['R1','R2'],new_GPU_training=False,recorded_utc=datetime.now(timezone.utc).isoformat()))
    archive_records(source,out)
    return source,out


def archive_records(source,out):
    text=['# R2 record correction note','',
        'R1/R2 CPU corrections are complete. R3/V1 are separate actual-GPU diagnostics, not training. Do not treat the first stage as accepted until V1 has completed.',
        'All original numerical error/cost columns and flags are retained exactly. Corrected reports append _amend2 columns; original table versions are retained as _v1. Original experiment files are not overwritten, apart from the authorized addition of amendment items to delivery_status.csv.',
        'Corrected per-load records: E2 random loads and a separate JCP-load table; E4 and E5 random/JCP loads; E7 all coefficient-load test pairs. Corrected per-source records: E3, E4 (both grids), E6. Corrected bands and summary tables 02-07 are included.',
        'rho_corrector and rho_masked use distinct reference denominators at the same source. rho_load is per load. If no field check exists, source proxies use the same-family/sigma/ell/M boundary-band p95; load proxies use the matching load-set p95, with JCP treated separately. resolution_proxy and resolution_proxy_source identify every proxy.',
        'R2_resolution_by_band.csv stores checked-field band statistics. A resolution cache contains only reference/check comparisons, not a new reference solution. No check grid, model, or prediction was recomputed.']
    (out/'R2_NOTE_EN.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    for pattern in ('cp6_amend2*.py','build_amend2_notebook.py','test_cp6_amend2*.py','Paper1_Checkpoint6_Amendment2*.ipynb'):
        for file in ROOT.glob(pattern):shutil.copy2(file,out/'code'/file.name)
    shutil.copy2(source/'delivery_status.csv',out/'delivery_status_current.csv')
    refresh_manifest(out)


def correct_bands(source,out,points):
    old=read(source/'e3_bands.csv');rows=[]
    for _,record in old.iterrows():
        row=record.to_dict();field=row.get('field')
        if pd.isna(field):field='H1'
        M=int(row.get('M',row.get('evaluation_grid_M')))
        group=points[(points.method==row['method'])&(points.field==field)&(points.M==M)&points.source_type.eq('test')]
        config=row.get('configuration')
        if pd.notna(config):group=group[group.configuration.eq(config)]
        text=str(row['band']).strip('()[]');lo,hi=map(float,text.split(','))
        group=group[group.distance_to_boundary.gt(lo)&group.distance_to_boundary.le(hi)]
        assert len(group),f'Cannot match band row {row}'
        for kind in ('corrector','masked'):
            for name,fun in FUNCTIONS.items():
                key=f'err_{kind}_{name}';add_stat(row,key,float(fun(group[f'err_{kind}_raw'])),group[f'rho_{kind}'],fun)
        row['resolution_proxy']=bool(group.resolution_proxy.any());rows.append(row)
    save_version(out,'e3_bands.csv',pd.DataFrame(rows),source/'e3_bands.csv')


def regenerate_tables(source,out,kg,kp,sun,sp,geo,gp,across,groups,loads,points,res):
    directory=ROOT/'deliveries/20261017_checkpoint6_summary/tables'
    for old in sorted(directory.glob('0[2-7]_*.csv')):
        table=read(old);rows=[]
        for _,record in table.iterrows():
            row=record.to_dict();filename=old.name
            if filename.startswith(('02','03')):
                point=filename.startswith('03');method=row['method'];M=int(row['M'])
                if method.startswith('KGNet'):
                    case=(kp if point else kg);case=case[(case.field=='H1')&(case.M==M)&case.configuration.eq('accurate' if 'accurate' in method else 'cheap')]
                elif method.startswith('Sun'):case=(sp if point else sun);case=case[case.M==M]
                else:case=(gp if point else geo)
                r=case.iloc[0]
                mapping={'median_corrector':'err_corrector_overall_median','p95_corrector':'err_corrector_overall_p95',
                    'median_masked_Green':'err_masked_overall_median','p95_masked_Green':'err_masked_overall_p95',
                    'median_corrector_near':'err_corrector_near_median','median_corrector_far':'err_corrector_far_median'} if point else {'E_mean':'E_mean','E_median':'E_median','E_max':'E_max','E_JCP':'E_jcp_load'}
                for key,original in mapping.items():
                    for suffix in ('amend2','bound_amend2','below_reference_resolution_amend2','display_amend2'):
                        row[key+'_'+suffix]=r[original+'_'+suffix]
            elif filename.startswith(('04','05')):
                group=loads[(loads.configuration==row['configuration'])&(loads.M==row['M'])]
                if filename.startswith('04'):group=group[group.family.eq(row['family'])]
                else:
                    fields=[n for n,c in res.coefficients.items() if c.meta.get('sigma')==row['sigma'] and c.meta.get('ell')==row['ell']]
                    group=group[group.field.isin(fields)]
                for key,fun in (('E_mean',np.mean),('E_median',np.median),('E_max',np.max)):
                    add_stat(row,key,float(fun(group.err_raw)),group.rho_load,fun)
            elif filename.startswith('06'):
                r=kg[(kg.field==row['field'])&(kg.configuration=='accurate')&(kg.M==64)].iloc[0]
                for k,v in r.items():
                    if k.endswith('amend2'):row[k]=v
                group=across[across.field.eq(row['field'])]
                rho=loads[(loads.field==row['field'])&(loads.M==64)&loads.configuration.eq('accurate')].rho_load
                add_stat(row,'GeoFNO_a_mean',row['GeoFNO_a_mean_raw'],rho,np.mean)
            else:
                r=groups[(groups.field_group==row['field_group'])&(groups.test_set==row['test_set'])].iloc[0]
                for k,v in r.items():
                    if k.endswith('amend2'):row[k]=v
            rows.append(row)
        save_version(out,'tables/'+filename,pd.DataFrame(rows),old)


def root_cause(source,out,res,points):
    data=res.calculate('H1',128);j=int(np.argmax(data['rho_masked']))
    frame=points[(points.field=='H1')&(points.M==128)&points.configuration.eq('accurate')]
    before=float(frame.masked_below_reference_resolution.mean());after=float(frame.masked_below_reference_resolution_amend2.mean())
    summary=dict(old_masked_resolution_max=float(data['rho_masked'].max()),old_uniform_threshold=float(2*data['rho_masked'].max()),
        outlier_source_id=j,outlier_position=data['xi'][j].tolist(),outlier_boundary_distance=float(data['distance'][j]),
        outlier_Green_norm_far=float(data['green_reference_norm_far'][j]),old_censored_fraction=before,
        new_censored_fraction=after,new_rho_masked_median=float(np.median(data['rho_masked'])),new_rho_masked_p95=float(np.quantile(data['rho_masked'],.95)))
    write_json(out/'R1_root_cause.json',summary)
    lines=['# R1: masked-error censoring root cause','',
        'The observed cause was a computed global maximum, NOT a missing/undefined masked resolution.',
        'In cp6_e23.py line 320, res["masked"] is set to masked_errors(check, reference, ...).max(). Lines 336 and 342 apply that same value to each source through reported_value and store masked_below_reference_resolution. Line 332 applies it to every aggregate statistic. The Sun and Geo-FNO paths repeat this maximum reduction in cp6_sun_evaluation.py line 122 and cp6_neural.py line 195.',
        f'For H1 M128 the maximum is {summary["old_masked_resolution_max"]:.12g}; the uniform threshold is {summary["old_uniform_threshold"]:.12g}. The maximizer is source {j}, at {summary["outlier_position"]}, boundary distance {summary["outlier_boundary_distance"]:.9g}, with far-field Green reference norm {summary["outlier_Green_norm_far"]:.9g}.',
        'The far-field Green denominator becomes small for a source extremely close to the boundary. Its large relative reference/check discrepancy was incorrectly propagated to all unrelated sources. Corrector resolution and masked Green resolution also use different denominators; the corrector maximum is not a replacement for the masked resolution.',
        f'The stored original censored fraction was {before:.6%}; the per-source amendment-2 fraction is {after:.6%}. New per-source masked resolution median / p95: {summary["new_rho_masked_median"]:.9g} / {summary["new_rho_masked_p95"]:.9g}.',
        'The amendment computes rho_C and rho_G separately at each source on identical evaluation points and the fixed physical mask. Statistics compare stat(error) against 2*stat(rho), not against a maximum and not after removing censored cases.',
        'Original files, columns, raw errors and flags remain unchanged. Amended copies append *_amend2 columns and retain *_v1 copies. No model fit, scoring prediction or reference solve was repeated.',
        'For unchecked source fields, proxies use the checked same-family/sigma/ell/M boundary-band p95. Loads have no boundary-distance band: their proxy is the p95 across the checked matching load set, with the separate JCP load kept separate. Every such use has resolution_proxy=True and a donor field name. No new check grids were computed.']
    (out/'R1_ROOT_CAUSE_EN.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    run()
