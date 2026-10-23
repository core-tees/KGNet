"""Pinned official Geo-FNO topology, exact shared-geometry evaluation."""
from pathlib import Path
import importlib.util
import math

import torch
from torch import nn
from torch.nn import functional as F

FILE=Path(__file__).resolve().parent/'vendor/geofno_official.py'
spec=importlib.util.spec_from_file_location('cp6_geo_official',FILE)
official=importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)


def basis(layer,mapped,inverse=False):
    p=mapped[0]
    phase=p[:,0,None,None]*layer.k_x1+p[:,1,None,None]*layer.k_x2
    return torch.exp((2j if inverse else -2j)*math.pi*phase)


class GeoOperator(nn.Module):
    """A shared geometric transform per batch, with all gradients retained.

    Input channels are [f,x,y] or [f,log(a),x,y]. Splitting the linear
    lifting before the NUFFT is algebraically identical to official forward.
    Nothing is cached across optimizer updates or inference calls.
    """
    def __init__(self,width,modes,dependent_channels=1,M=64):
        super().__init__()
        self.backbone=official.FNO2d(modes,modes,width,dependent_channels+2,1,s1=M,s2=M)
        self.iphi=official.IPHI(width=width)

    def forward(self,fields,coords):
        model=self.backbone
        B=fields.shape[0]
        mapped=self.iphi(coords[None])
        forward=basis(model.conv0,mapped)
        dep=fields.shape[-1]
        dynamic_modes=torch.einsum('bnc,nxy->bcxy',fields.to(torch.complex64),forward)
        lifted=torch.einsum('bcxy,wc->bwxy',dynamic_modes,model.fc0.weight[:,:dep].to(torch.complex64))
        static=F.linear(coords,model.fc0.weight[:,dep:],model.fc0.bias)
        lifted=lifted+torch.einsum('nw,nxy->wxy',static.to(torch.complex64),forward)[None]
        layer=model.conv0
        f1=layer.compl_mul2d(lifted[:,:,:layer.modes1,:layer.modes2],layer.weights1)
        f2=layer.compl_mul2d(lifted[:,:,-layer.modes1:,:layer.modes2],layer.weights2)
        latent=torch.zeros(B,layer.out_channels,layer.s1,layer.s2//2+1,device=fields.device,dtype=torch.complex64)
        latent[:,:,:layer.modes1,:layer.modes2]=f1
        latent[:,:,-layer.modes1:,:layer.modes2]=f2
        grid=model.get_grid(B,fields.device,fields.dtype).permute(0,3,1,2)
        hidden=F.gelu(torch.fft.irfft2(latent,s=(layer.s1,layer.s2))+model.b0(grid))
        for i in (1,2,3):
            hidden=F.gelu(getattr(model,f'conv{i}')(hidden)+getattr(model,f'w{i}')(hidden)+getattr(model,f'b{i}')(grid))
        layer=model.conv4
        spectrum=torch.fft.rfft2(hidden)
        f1=layer.compl_mul2d(spectrum[:,:,:layer.modes1,:layer.modes2],layer.weights1)
        f2=layer.compl_mul2d(spectrum[:,:,-layer.modes1:,:layer.modes2],layer.weights2)
        compact=torch.cat([f1,f2],dim=-2)
        full=torch.cat([compact,compact[...,1:].flip(-1,-2).conj()],dim=-1)
        output=torch.einsum('bcxy,nxy->bcn',full,basis(layer,mapped,inverse=True)).real
        output=output+model.b4(coords.T[None].expand(B,-1,-1))
        return model.fc2(F.gelu(model.fc1(output.permute(0,2,1)))).squeeze(-1)

    def official_forward(self,fields,coords):
        points=coords[None].expand(len(fields),-1,-1)
        return self.backbone(torch.cat([fields,points],dim=-1),x_in=points,x_out=points,iphi=self.iphi).squeeze(-1)
