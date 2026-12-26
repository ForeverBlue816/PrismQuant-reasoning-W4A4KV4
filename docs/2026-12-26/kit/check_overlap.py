"""Reproducible CPU tests and synthetic stress checks, never runs LLMs."""
import argparse,json
import numpy as np
from mx_overlap import MAG,N,encode,pack,unpack,decode,qdq,torch_qdq
MODES=['ceil6','mid7','ordered','lane','overlap','stats8','mse3']

def rng():return np.random.default_rng(20261226)

def tests(use_torch):
    r=rng()
    n=10000
    x=r.normal(size=(n,N))*np.exp2(r.uniform(-28,28,(n,1)))
    x[0]=0
    x[1,:]=np.tile([0.,-.0,.25,.75,1.25,1.75,2.5,3.5,5.,6.,.5,1.5,1.,2.,3.,4.],2)
    x[2:11,0]=[5.999,6,6.00001,6.125,6.375,6.75,6.999,7.,7.01]
    x[2:11,1:]=np.linspace(0.,5.,31)
    mses={}; max_error={}
    for mode in MODES:
        c,s=encode(x,mode)
        p=pack(c)
        assert p.nbytes+s.nbytes==17*n and np.array_equal(unpack(p),c)
        val=decode(unpack(p),s)
        assert np.array_equal(qdq(val,mode),val)
        assert np.array_equal(qdq(x*8,mode),8*val)
        mses[mode]=(x-val)**2
        if use_torch:
            import torch
            tv=torch_qdq(torch.from_numpy(x),mode).numpy()
            max_error[mode]=float(np.max(abs(tv-val)))
            assert np.array_equal(tv,val)
    for m in ['overlap','lane','ordered']:
        assert np.all(mses['mid7']<=mses[m]) and np.all(mses[m]<=mses['ceil6'])
    assert np.all(mses['ordered'].sum(1) <= mses['lane'].sum(1)+1e-12*np.maximum(1.,mses['lane'].sum(1)))
    # Direct enumeration of all 8 magnitudes with the switch penalty.
    m=r.uniform(6.,7.,(8192,1)); z=np.c_[m,r.uniform(0.,1.,(len(m),31))*m]
    lam=np.clip((m-6.)/.75,0.,1.)
    cost=(z[...,None]-MAG)**2+.25*lam[...,None]*np.isin(MAG,[.5,1.5])
    calc=qdq(z,'overlap')
    got=(z-calc)**2+.25*lam*np.isin(calc,[.5,1.5])
    assert np.max(abs(got-cost.min(-1)))<1e-14
    # Counterexample at exactly 6, winner changes infinitesimally.
    g=np.array([[6.-1e-6]+[.4]*31,[6.+1e-6]+[.4]*31])
    assert np.sum(qdq(g,'ceil6')[0]!=qdq(g,'ceil6')[1])==31
    assert np.array_equal(qdq(g)[0],qdq(g)[1])
    # All possible n, including identical values. At most one peer changes
    # between adjacent BF16 points. The 7.0 transition affects no peer.
    for size in range(32):
        toy=np.repeat(np.array([[6.]+[.4]*size+[2.]*(31-size)]),33,axis=0)
        toy[:,0]+=np.arange(33)/32
        for mode in ['ordered','lane']:
            diff=np.diff(qdq(toy,mode)[:,1:],axis=0)
            f=np.count_nonzero(diff,axis=1)
            assert (f<=1).all() and f[-1]==0 and f.sum()==size
            assert np.array_equal(f.cumsum()[:-1],np.maximum(0,np.arange(1,32)+size-31))
    # Enumerate every subset with n=8 and check constrained optimum.
    from itertools import combinations
    cases=0
    for i in range(32):
        b=r.uniform(.26,.74,8)
        for k in range(9):
            q=qdq(np.r_[6+(31-8+k)/32,b,np.full(23,2.)])
            score=((q[1:9]-b)**2).sum()
            costs=[np.sum((b-np.where(np.isin(np.arange(8),ix),np.rint(b),.5))**2) for ix in combinations(range(8),k)]
            assert abs(score-min(costs))<1e-12
            cases+=1
    return dict(blocks=n,all_peer_counts_tested=True,constrained_cases=cases,brute_force_scalars=int(z.size),torch_max_abs=max_error,
                packed_bytes_per_block=17,sse_sandwich=True)

def stats(v):
    return {t:float(u) for t,u in zip(('mean','p99','p999','max'),[v.mean(),*np.quantile(v,[.99,.999]),v.max()])}
def to_bf16(x):
    """Nearest BF16 grid for finite, normal-range synthetic inputs, in fp64."""
    _,e=np.frexp(x)
    return np.ldexp(np.rint(np.ldexp(x,8-e)),e-8)

def sweep():
    # Cover switches at 6, 7 AND 8. Increase ONLY the maximum in BF16 steps.
    r=rng()
    n=4096
    fixed=to_bf16(r.uniform(-3.,3.,size=(n,31)))
    out={}
    for mode in MODES:
        prev=None
        energy=[]
        for a in np.r_[np.arange(5.875,8.,1/32),np.arange(8.,12.,1/16)]:
            z=qdq(np.c_[np.full(n,a),fixed],mode)[:,1:]
            if prev is not None: energy.append(np.square(z-prev).sum(1))
            prev=z
        h=np.stack(energy)
        if mode in ('ordered','lane'):
            assert h.max()<=.25 and np.array_equal(h.sum(0),ref)
        if mode=='ceil6':ref=h.sum(0)
        out[mode]=dict(peak_collateral_energy=stats(h.max(0)),
                       integrated_collateral_energy=stats(h.sum(0)))
    return out

def natural(noise=.01,n=65536):
    # Independent Gaussian synthetic blocks, not real activations.
    r=rng(); x=r.normal(size=(n,32)); v=noise*r.normal(size=x.shape)
    x2=to_bf16(x+v)
    x=to_bf16(x)
    v=x2-x
    out={}
    for mode in MODES:
        a,b=qdq(x,mode),qdq(x2,mode)
        out[mode]=dict(mse=float(np.mean((x-a)**2)),
              finite_difference_sse=stats(np.square(b-a-v).sum(1)))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--torch',action='store_true')
    opt=p.parse_args()
    print(json.dumps(dict(synthetic_only=True,tests=tests(opt.torch),max_sweep=sweep(),gaussian_bf16_1pct=natural()),indent=2))
