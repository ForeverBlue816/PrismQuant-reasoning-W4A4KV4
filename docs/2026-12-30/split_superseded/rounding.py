"""Control, not required by the main sampler. Systematic coupled rounding.
Inputs u[...,g] are normalized and already clipped to [0,15]. Shared row U
has shape [...,1], uniform on [0,1), independent of the current group's inputs.
"""
import torch

def coupled(u,U,band=None):
    x=u.double()
    if not torch.isfinite(x).all() or not ((x>=0)&(x<=15)).all():raise ValueError('check clipped input')
    U=U.double()
    if U.shape!=x.shape[:-1]+(1,) or not ((U>=0)&(U<1)).all():raise ValueError('one phase/group')
    k=x.floor();f=x-k
    use=torch.ones_like(f,dtype=torch.bool) if band is None else (f-.5).abs()<=band
    c=(f*use).cumsum(-1)
    prev=torch.cat([torch.zeros_like(c[...,:1]),c[...,:-1]],-1)
    def assign(v):
        b=(c+v).floor()-(prev+v).floor()
        return torch.where(use,k+b,x.round()).clamp(0,15)
    return assign(U),assign((U+.5)%1)

def dc_offset(x,scale,code):
    # Optional, changes the offset and usually loses exactness when stored in FP16.
    return (x.double()-scale.double()*code.double()).mean(-1,keepdim=True)
