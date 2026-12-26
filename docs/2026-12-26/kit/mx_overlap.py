"""Independent E2M1/E8M0 reference encoder. Last axis = reduction dimension K.
Not a fused CUDA kernel. Returns raw unsigned exponent bytes and E2M1 nibbles.
No rotations, project imports or prior calibration. Use finite values within the
ordinary BF16 activation range. NumPy performs QDQ math in fp64.
Pass BF16 inputs to NumPy via x.float().cpu().numpy().
"""
import numpy as np

MAG=np.array([0.,.5,1.,1.5,2.,3.,4.,6.])
CUT=np.array([.25,.75,1.25,1.75,2.5,3.5,5.])
N=32

def _rne(x):
    # All ties select the even nibble; at 5 the value 4 wins.
    ix=np.searchsorted(CUT,x)
    return (ix+((ix%2==1)&(CUT[np.minimum(ix,6)]==x))).astype(np.uint8)

def _blocks(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim<1 or x.size==0 or x.shape[-1]%32 or not np.all(np.isfinite(x)):
        raise ValueError('finite input and nonempty K divisible by 32 required')
    return x.reshape(*x.shape[:-1],x.shape[-1]//N,N)

def _exponent(a,mode):
    frac,exp=np.frexp(a)
    if mode=='ceil6': up=frac>.75
    elif mode=='stats8': up=np.zeros_like(frac,dtype=bool)
    else: up=frac>=.875
    return np.clip(np.where(a==0,-127,exp-3+up),-127,127).astype(np.int32)

def encode(x,mode='ordered',lo=6.,hi=6.75):
    """mode: ceil6, stats8, mid7, overlap, ordered, lane, or mse3.
    ordered and lane assign at most one switch per BF16 bin during
    a fixed-peer sweep from 6 to 7. lane = no sorting, ordered = min SSE.
    mse3 is best of 3 nearby exponents under block SSE, not an oracle.
    overlap is a non-RNE encoder into the same representable MXFP4 format.
    """
    if mode not in ('ceil6','stats8','mid7','overlap','ordered','lane','mse3'):raise ValueError(mode)
    if not (6.<=lo<hi<7.):raise ValueError('use 6 <= lo < hi < 7')
    x=np.asarray(x)
    y=_blocks(x)
    v=abs(y)
    a=v.max(-1)
    e=_exponent(a,mode)
    r=np.ldexp(v,-e[...,None])
    code=_rne(r)
    if mode=='mse3':
        e0=e.copy()
        loss=np.sum((np.ldexp(MAG[code],e[...,None])-v)**2,axis=-1)
        for offset in (-1,1):
            ec=np.clip(e0+offset,-127,127)
            sel=_rne(np.ldexp(v,-ec[...,None]))
            alt=np.sum((np.ldexp(MAG[sel],ec[...,None])-v)**2,axis=-1)
            take=alt<loss
            e=np.where(take,ec,e)
            code=np.where(take[...,None],sel,code)
            loss=np.minimum(loss,alt)
    if mode in ('overlap','ordered','lane'):
        # Under 7, 2*coarse rne is one of 0,1,2,3,4,6. Only codes 1,3
        # can differ from ordinary fine rounding. Others are left unchanged.
        m=np.ldexp(a,-e)
        changed=((code==1)|(code==3)) & ((m>=6.)&(m<7.))[...,None]
        if mode=='overlap':
            lam=np.clip((m-lo)/(hi-lo),0.,1.)
            replace=changed & (np.abs(r-MAG[code]) >= (.25*(1-lam))[...,None])
        else:
            j=np.floor(np.clip(32*(m-6),0.,31.)).astype(np.int32)
            k=np.maximum(0,changed.sum(-1)+j-31)
            if mode=='ordered':
                cost=np.where(changed,.25-np.abs(r-MAG[code]),np.inf)
                order=np.argsort(cost,axis=-1,kind='stable')
                rank=np.argsort(order,axis=-1)
            else:
                rank=np.cumsum(changed,axis=-1)-1
            replace=changed & (rank<k[...,None])
        coarse=np.where(r<=.5,0,np.where(r<1.5,2,4))
        code=np.where(replace,coarse,code).astype(np.uint8)
    codes=(code.astype(np.uint8)|(np.signbit(y).astype(np.uint8)<<3)).reshape(x.shape)
    return codes,(e+127).astype(np.uint8)

def decode(codes,scales):
    c=np.asarray(codes)
    b=np.asarray(scales)
    if (c.dtype!=np.uint8 or b.dtype!=np.uint8 or c.ndim==0 or c.shape[-1]%N
        or b.shape!=c.shape[:-1]+(c.shape[-1]//N,) or (c>15).any() or (b==255).any()):
        raise ValueError('invalid MX codes or exponent')
    v=np.where((c&8)!=0,-1.,1.)*MAG[c&7]
    return np.ldexp(v.reshape(*b.shape,N),b.astype(np.int32)[...,None]-127).reshape(c.shape)

def pack(codes):
    c=np.asarray(codes)
    if c.dtype!=np.uint8 or c.shape[-1]%N or (c>15).any():raise ValueError("bad nibbles")
    return c[...,::2]|(c[...,1::2]<<4)

def unpack(packed):
    p=np.asarray(packed)
    if p.dtype!=np.uint8 or p.shape[-1]%16:raise ValueError("bad byte array")
    return np.stack((p&15,p>>4),axis=-1).reshape(*p.shape[:-1],p.shape[-1]*2)

def qdq(x,mode='ordered',**kwargs):
    return decode(*encode(x,mode,**kwargs))

def torch_qdq(x,mode='ordered',lo=6.,hi=6.75):
    """Unfused simulation only. No STE or autograd guarantee."""
    import torch
    if mode not in ('mid7','ceil6','overlap','ordered','lane','stats8','mse3') or not (6<=lo<hi<7):raise ValueError(mode)
    if x.shape[-1]%32 or not x.numel():raise ValueError('K must be a multiple of 32')
    y=x.to(torch.float64).reshape(*x.shape[:-1],-1,N)
    v=y.abs()
    a=v.amax(-1)
    f,e=torch.frexp(a)
    up=f>.75 if mode=='ceil6' else (f>=.875 if mode!='stats8' else torch.zeros_like(f,dtype=torch.bool))
    e=torch.where(a==0,-127,e-3+up.int()).clamp(-127,127)
    s=torch.ldexp(torch.ones_like(a),e).unsqueeze(-1)
    r=v/s
    def nearest(t):
        return torch.where(t<2,torch.round(2*t)/2,torch.where(t<4,torch.round(t),torch.where(t<=5,4.,6.)))
    u=nearest(r)
    if mode=='mse3':
        best=s*u
        loss=(best-v).square().sum(-1,keepdim=True)
        for offset in (-1,1):
            se=torch.ldexp(torch.ones_like(a),(e+offset).clamp(-127,127)).unsqueeze(-1)
            cand=se*nearest(v/se)
            score=(cand-v).square().sum(-1,keepdim=True)
            best=torch.where(score<loss,cand,best)
            loss=torch.minimum(loss,score)
        return torch.copysign(best,y).reshape_as(x).to(x.dtype)
    if mode in ('overlap','ordered','lane'):
        m=a[...,None]/s
        changed=((u==.5)|(u==1.5)) & (m>=6.) & (m<7.)
        if mode=='overlap':
            lam=((m-lo)/(hi-lo)).clamp(0.,1.)
            replace=changed&((r-u).abs()>=.25*(1-lam))
        else:
            j=torch.floor((32*(m-6)).clamp(0.,31.)).long()
            k=(changed.sum(-1,keepdim=True)+j-31).clamp_min(0)
            if mode=='ordered':
                cost=torch.where(changed,.25-(r-u).abs(),torch.inf)
                rank=torch.argsort(torch.argsort(cost,dim=-1,stable=True),dim=-1)
            else:
                rank=torch.cumsum(changed,dim=-1)-1
            replace=changed & (rank<k)
        u=torch.where(replace,torch.round(r),u)
    return torch.copysign(s*u,y).reshape_as(x).to(x.dtype)
