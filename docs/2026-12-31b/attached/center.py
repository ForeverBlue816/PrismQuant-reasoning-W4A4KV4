"""NumPy reference for paired group-mean correction and a rank-constrained surrogate.
All hidden vectors are rows for data arrays. Basis B is d by rank. Rotation R maps columns from native to quantizer coordinates.
"""
import numpy as np

def grouped(a,g):
    a=np.asarray(a,dtype=np.float64)
    assert a.shape[-1]%g==0
    return a.reshape(*a.shape[:-1],-1,g)

def project(a,g):
    u=grouped(a,g)
    return np.broadcast_to(u.mean(-1,keepdims=True),u.shape).reshape(a.shape)

def affine(a,g,bits=4,center=True,meta16=False):
    """Synthetic min/max RTN only. For GPTQ supply its existing codes and scales to fixed_codes()."""
    u=grouped(a,g)
    z=u.min(-1,keepdims=True)
    s=(u.max(-1,keepdims=True)-z)/(2**bits-1)
    s=np.where(s>0,s,1.)
    q=np.clip(np.rint((u-z)/s),0,2**bits-1)
    if meta16:
        s=s.astype(np.float16).astype(float)
    if center:
        z=(u-q*s).mean(-1,keepdims=True)
    if meta16:
        z=z.astype(np.float16).astype(float)
    return (q*s+z).reshape(a.shape)

def fixed_codes(a,q,s,g,meta16=False):
    """Return new float offsets and reconstructed tensor. s is the stored scale, shaped (..., groups, 1)."""
    u=grouped(a,g)
    sq=grouped(q,g)*np.asarray(s,dtype=np.float64)
    z=(u-sq).mean(-1,keepdims=True)
    if meta16:
        z=z.astype(np.float16).astype(float)
    return z,(sq+z).reshape(a.shape)

def top(A,k):
    return np.linalg.eigh((A+A.T)/2)[1][:,-k:]

def objective(X,H,w,B):
    rx=np.maximum(0,np.sum(X*X,axis=1)-np.sum((X@B)**2,axis=1))
    rh=np.maximum(0,np.sum(H*H,axis=1)-np.sum((H@B)**2,axis=1))
    return float(w@(rx*rh)),rx,rh

def spectral(X,H,w,B,steps=8):
    """Decrease sum_i w_i ||X_i (I-P)||^2 ||H_i (I-P)||^2. Local, not global."""
    X,H,w,B=[np.asarray(v,dtype=np.float64) for v in (X,H,w,B)]
    assert X.shape==H.shape and X.shape[0]==len(w) and np.all(w>=0)
    assert np.allclose(B.T@B,np.eye(B.shape[1]),atol=1e-8)
    val,rx,rh=objective(X,H,w,B)
    path=[val]
    if val<=0:return B,path
    for _ in range(steps):
        M=X.T@((w*rh)[:,None]*X)+H.T@((w*rx)[:,None]*H)
        P=B@B.T
        L=0.
        for trial in range(64):
            C=top(M+2*L*P,B.shape[1])
            nxt,ex,eh=objective(X,H,w,C)
            remainder=float(w@((ex-rx)*(eh-rh)))
            if remainder<=L*np.linalg.norm(C@C.T-P)**2+1e-12*max(1.,val) and nxt<=val:
                break
            L=max(2*L,1e-7*np.trace(M)/B.shape[1])
        else:break
        B,val,rx,rh=C,nxt,ex,eh
        path.append(val)
        if path[-2]-val<=1e-10*max(1.,path[0]):break
    return B,path

if __name__=='__main__':
    rng=np.random.default_rng(123)
    d,g=1536,128
    W=rng.normal(size=(128,d))/np.sqrt(d)
    x=rng.normal(size=(192,d))
    u=project(rng.normal(size=x.shape),g)*np.sqrt(g)
    v=rng.normal(size=x.shape)
    v-=project(v,g)
    u*=np.linalg.norm(v)/np.linalg.norm(u)
    for bits in [4,2]:
        w=affine(W,g,bits)
        a=affine(x,g)
        assert np.allclose(project(w,g),project(W,g))
        assert np.allclose(project(a,g),project(x,g))
        assert np.allclose(a@w.T,project(x,g)@project(W,g).T+(a-project(a,g))@(w-project(w,g)).T)
        q=rng.integers(0,2**bits,size=W.shape)
        _,ww=fixed_codes(W,q,np.full((len(W),d//g,1),.04),g)
        assert np.allclose(project(ww,g),project(W,g))
        for eta in [0.,.01,.1,1.]:
            dx=.1*(np.sqrt(1-eta)*u+np.sqrt(eta)*v)
            ref=dx@W.T
            vals=[]
            for cw,ca,f in [(False,False,False),(True,False,False),(True,True,False),(True,True,True)]:
                pred=(affine(x+dx,g,4,ca,f)-affine(x,g,4,ca,f))@affine(W,g,bits,cw,f).T
                vals.append(np.linalg.norm(pred-ref)/np.linalg.norm(ref))
            if eta==0:assert max(vals[1:3])<1e-12
            print('W bits',bits,'off-space energy',eta,'plain,W-only,both,both-FP16',np.round(vals,6))
    X=rng.normal(size=(280,64))
    H=rng.normal(size=(280,64))
    H[:,0]*=6.
    w=np.ones(len(X))/len(X)
    B,path=spectral(X,H,w,top(X.T@X,4))
    print('Synthetic objective',np.round(path,4))
    assert np.all(np.diff(path)<=0) and len(path)>1
