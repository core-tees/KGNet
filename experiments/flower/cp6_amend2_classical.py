"""E10 GPU port of the supplied B1/MFS Laplace callables, not an FDM method.

The supplied geometry, fold-over check, column scaling and SVD cut are retained.
No field-specific inverse or source-load solution matrix is precomputed.
"""
from __future__ import annotations

import sys
import time
import numpy as np
from scipy.fft import next_fast_len
import torch

from cp6_driver import MATERIALS
sys.path.insert(0,str(MATERIALS))
import cp6_definitions as D
import b1_standin_vc_core as V


class InvalidSourceLayout(ValueError):
    pass


def trace_stencil(points,box,hx,hy,M):
    """Exactly the tensor 4x4 Lagrange stencil of V.trace_matrix, anisotropic."""
    P=int(M)+4;axes=[]
    for axis,(origin,h) in enumerate(((box[0],hx),(box[2],hy))):
        pos=(points[:,axis]-origin)/h-.5+2
        left=np.clip(np.floor(pos).astype(np.int64)-1,0,P-4)
        nodes=left[:,None]+np.arange(4)[None]
        weights=np.ones((len(points),4))
        for j in range(4):
            for k in range(4):
                if j!=k:weights[:,j]*=(pos-nodes[:,k])/(j-k)
        axes.append((nodes,weights))
    (nx,wx),(ny,wy)=axes
    indices=np.stack([ny[:,iy]*P+nx[:,ix] for iy in range(4) for ix in range(4)],axis=1)
    weights=np.stack([wy[:,iy]*wx[:,ix] for iy in range(4) for ix in range(4)],axis=1)
    return indices,weights


class ClassicalLaplace:
    def __init__(self,M,Ns,eta,box=None,device='cuda'):
        self.device=torch.device(device);self.dtype=torch.float64
        self.M=int(M);self.Ns=int(Ns);self.eta=float(eta)
        self.box=tuple(D.BOX if box is None else box)
        start=time.perf_counter()
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        z=V.mfs_exterior(self.Ns,self.eta)
        if z is None:raise InvalidSourceLayout(f'Fold-over/exterior check failed: Ns={Ns}, eta={eta}')
        xb,_=V.curve(4*self.Ns,shift=.5)
        points,mask,(self.hx,self.hy)=D.cell_grid(self.M,box=self.box)
        active=np.flatnonzero(mask.ravel());self.X=points[active]
        self.active=torch.as_tensor(active,device=self.device,dtype=torch.long)
        self.z=self.t(z);self.boundary=self.t(xb)
        A=torch.cat([self.phi(self.boundary,self.z),self.t(np.ones((len(xb),1)))],dim=1)
        scales=torch.linalg.vector_norm(A,dim=0)
        U,s,Vh=torch.linalg.svd(A/scales[None],full_matrices=False)
        keep=s/s[0]>1e-12
        self.Pinv=((Vh[keep].T/s[keep][None])/scales[:,None])@U[:,keep].T
        self.rank=int(keep.sum())
        self.cond=float(s[0]/s[-1]);self.effective_cond=float(s[0]/s[keep][-1])
        self.basis=self.field_basis(self.t(self.X))
        self.P=self.M+4
        self.pad=next_fast_len(2*self.P,real=True)
        index=torch.arange(self.pad,dtype=self.dtype,device=self.device)
        lag=torch.where(index<=self.pad//2,index,index-self.pad)
        radius=torch.sqrt((lag[:,None]*self.hy)**2+(lag[None,:]*self.hx)**2)
        # Evaluate only nonzero radii before filling the exact self-cell mean.
        safe=radius.clone();safe[0,0]=1.
        kernel=-torch.log(safe)/(2*np.pi)
        self.self_value=float(D.phi_cell_mean(np.zeros(2),self.hx,self.hy,np.zeros(2))[0])
        kernel[0,0]=self.self_value
        self.kernel_hat=torch.fft.rfft2(kernel)
        trace_indices,trace_weights=trace_stencil(xb,self.box,self.hx,self.hy,self.M)
        self.trace_indices=torch.as_tensor(trace_indices,dtype=torch.long,device=self.device)
        self.trace_weights=self.t(trace_weights)
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        self.build_wall_s=time.perf_counter()-start
        persistent=(self.active,self.z,self.boundary,self.Pinv,self.basis,self.kernel_hat,self.trace_indices,self.trace_weights)
        self.persistent_bytes=sum(t.numel()*t.element_size() for t in persistent)

    def t(self,value):
        return torch.as_tensor(value,device=self.device,dtype=self.dtype)

    @staticmethod
    def phi(x,z):
        radius=torch.sqrt(torch.sum((x[:,None]-z[None])**2,dim=-1))
        if bool((radius<=0).any()):raise ValueError('Coincident target and exterior MFS source')
        return -torch.log(radius)/(2*np.pi)

    def field_basis(self,X):
        return torch.cat([self.phi(X,self.z),torch.ones((len(X),1),device=self.device,dtype=self.dtype)],dim=1)

    @torch.no_grad()
    def newton(self,g):
        g=self.t(g)
        if g.ndim==1:g=g[None]
        full=torch.zeros((len(g),self.M*self.M),device=self.device,dtype=self.dtype)
        full[:,self.active]=g
        pad=torch.zeros((len(g),self.pad,self.pad),device=self.device,dtype=self.dtype)
        pad[:,2:2+self.M,2:2+self.M]=full.reshape(len(g),self.M,self.M)
        potential=torch.fft.irfft2(torch.fft.rfft2(pad)*self.kernel_hat[None],s=(self.pad,self.pad))
        return potential[:,:self.P,:self.P]*(self.hx*self.hy)

    @torch.no_grad()
    def S0_apply(self,g):
        """Batch host/device density -> free-space FFT + fresh boundary correction."""
        potential=self.newton(g)
        trace=(potential.reshape(len(potential),-1)[:,self.trace_indices]*self.trace_weights[None]).sum(-1)
        weights=-(trace@self.Pinv.T)
        inner=potential[:,2:2+self.M,2:2+self.M].reshape(len(potential),-1)[:,self.active]
        return inner+weights@self.basis.T

    @torch.no_grad()
    def corrector0(self,xi,X):
        """Fixed-source MFS Green corrector: coefficients are solved for each xi."""
        sources=self.t(np.asarray(xi))
        rhs=-self.phi(self.boundary,sources).T
        weights=rhs@self.Pinv.T
        basis=self.basis if np.array_equal(np.asarray(X),self.X) else self.field_basis(self.t(X))
        # The unchanged supplied KGNetV.t uses np.asarray. Match the KGNet
        # adapter's host-return contract; this transfer stays in online timing.
        return (weights@basis.T).cpu().numpy()

    def description(self):
        return dict(M=self.M,N_s=self.Ns,eta=self.eta,box=self.box,valid_layout=True,
            collocation_points=4*self.Ns,retained_rank=self.rank,condition_scaled_full=self.cond,
            condition_scaled_retained=self.effective_cond,svd_cutoff=1e-12,
            ghost_cells_each_side=2,trace_rule='tensor 4x4 Lagrange',kernel_rule='anisotropic lags + exact rectangular self mean',
            device=str(self.device),precision='float64',persistent_bytes=self.persistent_bytes,
            build_wall_s=self.build_wall_s,finite_difference_method=False,field_specific_inverse_cached=False)
