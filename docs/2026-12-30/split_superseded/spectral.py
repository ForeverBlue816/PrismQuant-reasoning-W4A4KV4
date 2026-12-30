"""Optional structural control for a smooth, finite-dimensional intervention.
Samples in A, B, probability estimates and Hessian must use independent splits
where products require it. No claim of an exact derivative through hard A4.
"""
import numpy as np

def sym(x):return (x+x.swapaxes(-2,-1))/2

def matrix(Ga,Gb,p_holdout,H):
    """Ga,Gb: [questions,d]; p_holdout: [questions]; H: [questions,d,d]."""
    a,b,p,h=map(lambda t:np.asarray(t,np.float64),(Ga,Gb,p_holdout,H))
    n,d=a.shape
    if b.shape!=a.shape or p.shape!=(n,) or h.shape!=(n,d,d) or not np.all((p>=0)&(p<=1)):
        raise ValueError('shape or probability')
    g=sym(a.T@b)/n
    loss=-sym(((1-p)[:,None,None]*h).mean(0))
    return g,loss,g-loss

def solve(net,metric=None):
    """Max v^T net v subject to v^T metric v <= 1. Can choose zero."""
    A=sym(np.asarray(net,dtype=np.float64))
    B=np.eye(len(A)) if metric is None else sym(np.asarray(metric,dtype=np.float64))
    L=np.linalg.cholesky(B) # fails on a non-positive metric by design
    Z=np.linalg.solve(L,A)
    X=sym(np.linalg.solve(L,Z.T).T)
    w,V=np.linalg.eigh(X)
    return float(w[-1]),np.linalg.solve(L.T,V[:,-1]) if w[-1]>0 else np.zeros(len(A))
