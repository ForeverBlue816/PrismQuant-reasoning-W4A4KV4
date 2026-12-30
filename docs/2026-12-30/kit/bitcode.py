import numpy as np
from itertools import combinations

# KV and activations stay on device in production. This NumPy version checks the math.
def kt_length(hist, previous, current):
    """hist: 16x16 counts from earlier steps of this one row, initially zeros."""
    old = np.asarray(previous, dtype=int).ravel()
    new = np.asarray(current, dtype=int).ravel()
    assert old.shape == new.shape and old.size and hist.shape == (16,16)
    assert min(old.min(),new.min()) >= 0 and max(old.max(),new.max()) < 16
    counts = np.bincount(16*old+new, minlength=256).reshape(16,16)
    prob = (hist+0.5)/(hist.sum(axis=1, keepdims=True)+8.)
    length = -(counts*np.log2(prob)).sum()/old.size
    hist += counts
    return length

def book():
    # Fix the global sign; changing both signs only swaps the two paths.
    W = -np.ones((70,8))
    for i,J in enumerate(combinations(range(8),4)):
        W[i,list(J)] = 1.
    return np.array([np.r_[a,b] for a in W if a[0]==1 for b in W])

def atoms(p):
    """p sorted decreasingly, ties in token-id order. A[a,j] is interval overlap."""
    p=np.asarray(p,float)
    assert p.ndim==1 and p.size and (p>=0).all() and abs(p.sum()-1)<1e-6
    edges=np.r_[0.,np.cumsum(p/p.sum())]
    edges[-1]=1.
    u=np.arange(9)/8
    return np.maximum(0.,np.minimum(edges[1:,None],u[None,1:])-
                         np.maximum(edges[:-1,None],u[None,:-1]))

def feature(A,c,index):
    v=np.zeros(16)
    assert c in (0,1) and A[index].sum()>0
    v[c*8:c*8+8]=A[index]/A[index].sum()-1./8
    return v

def sample_law(A,c,code,branch):
    s=code[8*c:8*c+8]
    assert np.all(np.abs(s)==1) and s.sum()==0 and branch in (-1,1)
    return A@(1+branch*s)

def moments(Z,Y,L,center=.5):
    # Z[question,replicate,16]. Y is already zero on truncation or late failure.
    # L is time to natural completion or +inf if no valid termination in budget.
    Z,Y,L=np.asarray(Z,float),np.asarray(Y,float),np.asarray(L,float)
    n,k,d=Z.shape
    assert k>=2 and (n,k)==Y.shape==L.shape and d==16
    assert np.all((Y==0)|(Y==1)) and np.all(np.isfinite(L)|(Y==0))
    V=Z*(Y-center)[...,None]
    S=V.sum(axis=1)
    M=(np.einsum('ni,nj->nij',S,S)-np.einsum('nki,nkj->nij',V,V))/(k*(k-1))
    # Symmetric first-finish payoff. Ties broken by a fair coin.
    x,y=L[:,:,None],L[:,None,:]
    a,b=Y[:,:,None],Y[:,None,:]
    R=np.where(x<y,a,np.where(x>y,b,.5*(a+b)))
    R=(R-center)*(1-np.eye(k))
    F=-np.einsum('nki,nkl,nlj->nij',Z,R,Z)/(k*(k-1))
    return M,F

def choose(M):
    C=book()
    scores=np.einsum('bi,ij,bj->b',C,M.mean(0),C)
    return C[np.argmax(scores)].copy()

def evaluate(C,M):
    return np.einsum('i,nij,j->n',C,M,C)

if __name__=='__main__':
    C=book()
    assert C.shape==(2450,16)
    p=np.array([.43,.26,.20,.08,.03])
    A=atoms(p)
    z=np.stack([feature(A,1,i) for i in range(len(p))])
    assert np.allclose(p@z,0)
    for branch in (-1,1):
        mass=p[None,:]*(1+branch*(C@z.T))
        assert np.allclose(mass.sum(1),1) and mass.min()>-1.e-12
        assert np.allclose(mass[0],sample_law(A,1,C[0],branch))
    # Enumerate every ordered pair, not a random sample.
    I,J=np.indices((5,5)); ij=np.array([I.ravel(),J.ravel()]).T
    prob=p[ij].prod(1)
    success=np.array([0.,1.,1.,0.,0.])
    times=np.array([1.,2.,3.,4.,np.inf])
    M,F=moments(z[ij],success[ij],times[ij])
    plus=sample_law(A,1,C[0],1); minus=sample_law(A,1,C[0],-1)
    first=np.where(times[:,None]<times,success[:,None],
            np.where(times[:,None]>times,success,.5*(success[:,None]+success)))
    exact=((np.outer(plus,minus)-np.outer(p,p))*first).sum()
    assert np.isclose(prob@evaluate(C[0],F),exact)
    assert np.isclose(prob@evaluate(C[0],M),((plus-minus)@success/2)**2)
    best=choose(M*prob[:,None,None])
    assert np.isclose(prob@evaluate(best,M),np.max(((C@(z.T@(p*success)))**2)))
    hist=np.zeros((16,16),dtype=np.int64)
    assert kt_length(hist,[1,2],[3,4])==4.
    print('OK: 2450 codes, exact distribution, Pass@2 and first-finish identities')
