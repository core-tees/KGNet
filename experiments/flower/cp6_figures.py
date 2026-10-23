"""CP6 E8: individual journal PNGs, a six-panel overview, companion data."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from cp6_driver import prepare_run
from cp6_remaining_common import D,setup,reference,update_delivery


def draw_field(ax,X,values,mask,cmap='jet',norm=None):
    full=np.full(mask.shape,np.nan);full[mask]=values
    pts,_,_=D.cell_grid(mask.shape[0])
    x=pts[:,0].reshape(mask.shape);y=pts[:,1].reshape(mask.shape)
    im=ax.pcolormesh(x,y,np.ma.masked_invalid(full),shading='nearest',cmap=cmap,norm=norm,rasterized=True)
    boundary=D.boundary_points(2000)[0]
    ax.plot(np.r_[boundary[:,0],boundary[0,0]],np.r_[boundary[:,1],boundary[0,1]],'k-',lw=.7)
    ax.set_aspect('equal');ax.set_xlabel('x');ax.set_ylabel('y');ax.grid(False)
    return im


def run(directory):
    directory=setup(directory)
    plt.rcParams.update({'font.family':'Times New Roman','font.size':11,'axes.grid':False,'mathtext.fontset':'stix'})
    output=directory/'figures'
    ref=reference(directory,D.H_poly(1.),128)
    with np.load(directory/'e23_predictions/E2_accurate_H1_M128.npz') as a:
        load=a['u_jcp']
    with np.load(directory/'e23_predictions/E3_accurate_H1_M128.npz') as a:
        index=np.flatnonzero(np.all(a['xi']==D.JCP_SOURCES[2],axis=1))[0]
        C=a['corrector'][index]
    with np.load(directory/'remaining_cases/E4_M128_fields.npz') as a:
        index_sun=np.flatnonzero(np.all(a['xi']==D.JCP_SOURCES[2],axis=1))[0]
        Csun=a['point_corrector'][index_sun]
    X=ref['receivers'];mask=ref['mask'];coefficient=D.H_poly(1.)
    idx=np.flatnonzero(np.all(ref['source_coordinates']==D.JCP_SOURCES[2],axis=1))[0]
    Cref=ref['sources'][idx]
    Gref=Cref+D.phi(X,D.JCP_SOURCES[2])/(coefficient.s(X)*coefficient.s(D.JCP_SOURCES[2][None])[0])
    values=[coefficient.a(X),ref['jcp_load'],np.abs(load-ref['jcp_load']),Gref,np.abs(C-Cref),np.abs(Csun-Cref)]
    names=['a_coefficient','b_reference_load','c_KGNet_load_absolute_error','d_reference_Green',
           'e_KGNet_corrector_absolute_error','f_Sun_corrector_absolute_error']
    joint=Normalize(vmin=0,vmax=max(float(values[4].max()),float(values[5].max())))
    np.savez_compressed(directory/'F8_panels.npz',receivers=X,mask=mask,box=np.array(D.BOX),source=D.JCP_SOURCES[2],
                        **{name:value for name,value in zip(names,values)})
    for i,(name,value) in enumerate(zip(names,values)):
        fig,ax=plt.subplots(figsize=(5.4,4.6))
        im=draw_field(ax,X,value,mask,'inferno' if i in (2,4,5) else 'jet',joint if i in (4,5) else None)
        fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(output/f'F8_{name}.png',dpi=600,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(15,8.7))
    for i,(ax,value) in enumerate(zip(axes.ravel(),values)):
        im=draw_field(ax,X,value,mask,'inferno' if i in (2,4,5) else 'jet',joint if i in (4,5) else None)
        fig.colorbar(im,ax=ax)
    fig.tight_layout();fig.savefig(output/'F8_overview.png',dpi=600,bbox_inches='tight');plt.close(fig)
    kg=pd.read_csv(directory/'e2_kgnetv_loads.csv')
    table=kg[kg.configuration.eq('accurate')&kg.M.isin([64,128])].copy()
    geo=pd.read_csv(directory/'e7_geofno_a_byfield_byseed.csv')
    coefficients={c.name:c for c in D.all_test_coefficients()}
    table['stress']=[coefficients[f].meta.get('ell')==.1 for f in table.field]
    colors={64:'#1f77b4',128:'#d62728'};markers={'H1':'o','H2':'s','H3':'^','H4':'D'}
    fig,ax=plt.subplots(figsize=(6.2,4.7))
    for M in (64,128):
        for family in ('H1','H2','H3','H4'):
            subset=table[(table.M==M)&table.family.eq(family)]
            ax.scatter(subset.contrast,subset.E_mean_raw,marker=markers[family],s=34,
                edgecolors=colors[M],facecolors=[('none' if v else colors[M]) for v in subset.stress],
                label=f'KGNet-V M={M}, {family}')
    means=geo.groupby('field').E_mean.mean()
    geo_rows=[]
    for field,value in means.items():
        c=coefficients[field];row=table[(table.field==field)&table.M.eq(64)].iloc[0]
        ax.scatter(row.contrast,value,c='#228833',marker='x',s=35)
        geo_rows.append(dict(method='Geo-FNO-a',field=field,family=c.meta['family'],M=64,
            contrast=row.contrast,q_inf_over_lambda1=row.q_inf_over_lambda1,
            E_mean=value,E_mean_raw=float(geo.loc[geo.field.eq(field),'E_mean_raw'].mean()),
            stress=c.meta.get('ell')==.1,gmres_iterations_median=np.nan))
    ax.plot([],[],color='#228833',marker='x',linestyle='none',label='Geo-FNO-a M=64')
    ax.set_xscale('log');ax.set_yscale('log');ax.set_xlabel('Coefficient contrast');ax.set_ylabel('Mean relative $L_2$ error')
    ax.grid(False);ax.legend(fontsize=7,loc='best',ncol=2);fig.tight_layout()
    fig.savefig(output/'F9a_error_vs_contrast.png',dpi=600,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.2,4.7))
    for M in (64,128):
        s=table[table.M==M]
        ax.scatter(s.q_inf_over_lambda1,s.gmres_iterations_median,label=f'M={M}',s=35,color=colors[M])
    ax.axvline(1.,ls='--',lw=1,color='black');ax.set_xscale('log')
    ax.set_xlabel(r'$\|q\|_\infty/\lambda_1$');ax.set_ylabel('GMRES iterations');ax.grid(False);ax.legend()
    fig.tight_layout();fig.savefig(output/'F9b_iterations.png',dpi=600,bbox_inches='tight');plt.close(fig)
    table['method']='KGNet-V'
    pd.concat([table,pd.DataFrame(geo_rows)],ignore_index=True).to_csv(directory/'F9_plot.csv',index=False)
    for item in ('E8','F8','F9'):
        update_delivery(directory,item,'delivered','600-dpi PNGs, data and readable plotting script saved; strict residual flags retained')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--directory');a=p.parse_args()
    run(Path(a.directory) if a.directory else prepare_run())
