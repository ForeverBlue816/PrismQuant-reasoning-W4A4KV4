"""Research reference, not an inference kernel. Float64, column-vector math.
X arrays use rows of samples. R maps model -> quantizer, hence apply X@R.T.
The optional metadata cast happens after the ideal codes and grid are chosen.
"""
import numpy as np
from itertools import product


def symmetric(x):
    return (x+x.T)*0.5


def group_grid(x, group=128):
    """Unclipped, real-offset 4-bit min/max. Input ends in the channel axis."""
    x = np.asarray(x, np.float64)
    if x.shape[-1] % group or group < 2 or not np.isfinite(x).all():
        raise ValueError("invalid input or group size")
    a = x.reshape(*x.shape[:-1], -1, group)
    b = a.min(-1, keepdims=True)
    s = (a.max(-1, keepdims=True)-b)/15.
    k = np.rint(np.divide(a-b, s, out=np.zeros_like(a), where=s>0)).clip(0, 15)
    q = b + s*k
    z = q-q.mean(-1, keepdims=True)
    z2 = (z*z).sum(-1, keepdims=True)
    num = ((a-a.mean(-1, keepdims=True))*z).sum(-1, keepdims=True)
    gain = np.divide(num, z2, out=np.ones_like(num), where=z2>0)
    return k.astype(np.uint8), s, b, gain


def reconstruct(grid, t=1., meta=None):
    """t is one static scalar per site class; +1 original, 0 LS, -1 mirror."""
    k,s,b,ls = grid
    if not -1 <= t <= 1:
        raise ValueError('outside the equal-or-lower distortion interval')
    gamma = ls + t*(1-ls) if t!=1 else np.ones_like(ls)
    if np.any(gamma<=0):
        raise ValueError("need to check gain for other block sizes or grids")
    b2 = b+(1-gamma)*s*k.mean(-1,keepdims=True)
    s2 = gamma*s
    if meta is not None:
        b2=b2.astype(meta).astype(float)
        s2=s2.astype(meta).astype(float)
    q = b2+s2*k
    return q.reshape(*q.shape[:-2],-1), s2, b2


def moments(d, group=128, n=4096, seed=20261228):
    """Independent spherical samples in the group-centered subspace."""
    if d % group:
        raise ValueError("d must be divisible by group")
    rng=np.random.default_rng(seed)
    stats={t:[] for t in (1,0,-1)}
    for off in range(0,n,128):
        v=rng.normal(size=(min(n-off,128),d//group,group))
        v-=v.mean(axis=-1,keepdims=True)
        v=v.reshape(len(v),d)
        v/=np.linalg.norm(v,axis=1,keepdims=True)
        grid=group_grid(v,group)
        for t in stats:
            err=reconstruct(grid,t)[0]-v
            stats[t].append(np.stack(((err*v).sum(1),(err*err).sum(1)),axis=1))
    result={}
    for t,parts in stats.items():
        arr=np.concatenate(parts)
        result[t]=dict(mu=float(arr[:,0].mean()),nu=float(arr[:,1].mean()),
                       se_mu=float(arr[:,0].std(ddof=1)/np.sqrt(n)))
    return result


def trajectory_stats(x, s, weight):
    """Partial raw sums for ONE trajectory/site family. No per-token averaging.
    x pre-gamma input rows; s rows of d log P(trajectory) / d additive injection.
    weight is the trajectory utility minus leave-one-out baseline.
    Aggregate full returns per question, then average across questions.
    """
    return x.T@x, weight*symmetric(x.T@s)


def solve(C, B, mu, group=128, penalty=0.):
    """Global optimum of linearized expected utility minus a fixed residual proxy.
    C PSD [d,d]. B [n_families,d,d] signed matrices. mu[+1], mu[-1] scalar.
    penalty>=0 multiplies tr((I-P)C). Full constants across branches included.
    """
    C=symmetric(np.asarray(C,float))
    B=np.asarray([symmetric(h) for h in B])
    d=C.shape[0]
    if d%group or penalty<0 or C.shape!=(d,d) or B.shape[1:]!=(d,d):
        raise ValueError('invalid input')
    rank=d//group
    best=None
    for signs in product([1,-1],repeat=len(B)):
        L=sum(mu[t]*b for t,b in zip(signs,B))
        M=penalty*C-L
        eig,U=np.linalg.eigh(M)
        U=U[:,-rank:]
        value=float(eig[-rank:].sum()-np.trace(M))
        if best is None or value>best['value']:
            best=dict(value=value,U=U,signs=signs,gap=float(eig[-rank]-eig[-rank-1]))
    return best


def orthogonal(n,rng):
    q,r=np.linalg.qr(rng.normal(size=(n,n)))
    return q*np.where(np.diag(r)<0,-1.,1.)


def completion(U, group=128, seed=123):
    """One conditional Haar draw; attach the whole rank-d/group subspace."""
    d,m=U.shape
    if d!=m*group or not np.allclose(U.T@U,np.eye(m),atol=1e-9):
        raise ValueError('U must be an orthonormal basis of the required rank')
    D=np.repeat(np.eye(m),group,axis=0)/np.sqrt(group)
    V=np.linalg.qr(U,mode='complete')[0][:,m:]
    F=np.linalg.qr(D,mode='complete')[0][:,m:]
    rng=np.random.default_rng(seed)
    return D@orthogonal(m,rng)@U.T + F@orthogonal(d-m,rng)@V.T


def refine_mean_basis(R, U, X, G, group=128, anchor=0.):
    """Exact fixed-complement optimization. X, G are rows of pre-gamma activations
    and signed gradients. G already contains averaging weights. Assumes the ideal grid.
    Allows ridge/anchor toward the incoming orientation (anchor>=0).
    """
    d,m=U.shape
    D=np.repeat(np.eye(m),group,axis=0)/np.sqrt(group)
    O0=D.T@R@U
    if d!=m*group or anchor<0 or not np.allclose(R.T@D,U@O0.T,atol=1e-8):
        raise ValueError("basis/rotation mismatch")
    W=R-D@O0@U.T
    Z=X@W.T
    # All branches preserve the decoded group means. No t is needed here.
    decoded=reconstruct(group_grid(Z,group),1.)[0]
    A=(decoded-Z)@D
    K=A.T@(G@U)+anchor*O0
    left,_,right=np.linalg.svd(K,full_matrices=False)
    return W+D@(left@right)@U.T


def finite_solve(R,U,X,G,site,group=128,anchor=0.):
    """Optimize free DC orientation and one t per deployment class.
    site is a vector of integer class IDs; G must include all loss weights.
    Coupled objective is local. This is not an empirical accuracy guarantee.
    """
    Rc=refine_mean_basis(R,U,X,G,group,anchor)
    grid=group_grid(X@R.T,group)
    delta=(reconstruct(grid,1)[0]-reconstruct(grid,-1)[0])/2.
    vals=((G@R.T)*delta).sum(1)
    site=np.asarray(site)
    if site.shape!=(X.shape[0],):
        raise ValueError('one site class per sample')
    signs={int(j):1 if vals[site==j].sum()>=0 else -1 for j in np.unique(site)}
    return Rc, signs
