"""Offline, per-layer and per-KV-head MXFP4 sign selection. NumPy only.
See README.md for calibration inputs and limits of the first-order objective.
"""
import argparse
import json
import numpy as np
import PrismQuant_MXFP4_V as mx


def hadamard(n=32):
    h = np.ones((1, 1), np.int8)
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    return h


H = hadamard()
N = len(H)
# Candidate 0 is RNE. Candidate 1 uses the all-positive row. 2..32 are
# zero-sum signed directions. None of the masks need to be saved with V.
def encode(x, ids, eps=0.01):
    x = np.asarray(x)
    ids = np.asarray(ids)
    if ids.dtype.kind not in 'ui' or ids.shape != (x.shape[-1]//N,) or np.any((ids<0)|(ids>N)):
        raise ValueError("Expected one integer candidate ID per block in [0,32].")
    ids = ids.astype(np.int64)
    signs = H[np.maximum(ids-1,0)].reshape(-1)
    p, scale = mx.quantize(x, eps, signs)
    if (ids == 0).any():
        r, _ = mx.quantize(x)
        j = np.repeat(ids == 0, N//2)
        p[...,j] = r[...,j]
    return p, scale


def validate(data):
    v,g,q,event,age = [np.asarray(data[k]) for k in ('v','g','qid','event','age')]
    if v.ndim != 2 or g.shape != v.shape or v.shape[-1]%N or v.size == 0:
        raise ValueError("v and g need equal, nonempty [n,32*b] shape")
    if not np.isfinite(g).all() or not np.isfinite(v).all():
        raise ValueError("V and gradient must be finite")
    if any(a.shape!=(len(v),) for a in [q,event,age]) or age.dtype.kind not in 'iu' or np.min(age)<32:
        raise ValueError("Supply one qid, event and integer age >= 32 per eligible row")
    if any(a.dtype.kind not in 'iuUS' for a in (q,event)):
        raise ValueError("Use integer or string qid/event arrays")
    return v.astype(float),g.astype(float),q.astype(str),event.astype(str)


def contributions(data, eps):
    # Sum contributions across all retained source tokens of each decision
    # BEFORE squaring. Each question receives equal weight across its events.
    v,g,qs,events = validate(data)
    pairs, index = np.unique(np.stack((qs,events),axis=1),axis=0,return_inverse=True)
    index = index.reshape(-1)
    _, qix, counts = np.unique(pairs[:,0],return_inverse=True,return_counts=True)
    weight = 1.0 / (len(counts)*counts[qix])
    b = v.shape[-1]//N
    out = np.zeros((len(pairs),b,N+1))
    for k in range(N+1):
        q = mx.dequantize(*encode(v,[k]*b,eps))
        per_token = ((q-v)*g).reshape(len(v),b,N).sum(-1)
        np.add.at(out[:,:,k], index, per_token)
    return out, weight


def objective(c, w, ids):
    shift = c[:,np.arange(len(ids)),ids].sum(axis=1)
    return float(w @ (shift*shift))


def fit(c, w):
    # Greedy coordinate updates. Global optimality is not claimed.
    b = c.shape[1]
    best = np.zeros(b,dtype=int)
    for init in (0,1):
        ids = np.full(b,init)
        for _ in range(4):
            old = ids.copy()
            for j in range(b):
                other = c[:,np.arange(b),ids].copy()
                other[:,j] = 0
                losses = w @ ((other.sum(axis=1,keepdims=True)+c[:,j,:])**2)
                ids[j] = np.argmin(losses)
            if np.array_equal(ids,old):
                break
        if objective(c,w,ids)<objective(c,w,best):
            best = ids.copy()
    return best


def run(train, test, eps=.01):
    if not (0 <= eps < np.inf):
        raise ValueError("Use a finite nonnegative SSE allowance")
    a = validate(train)
    b = validate(test)
    if set(a[2]) & set(b[2]):
        raise ValueError("Split by question before fitting")
    if a[0].shape[-1]!=b[0].shape[-1]:
        raise ValueError("Head dimensions differ")
    cal, wc = contributions(train,eps)
    ids = fit(cal,wc)
    if objective(cal,wc,ids)>objective(cal,wc,[0]*len(ids))+1e-10:
        raise AssertionError("Search failed on calibration loss")
    ct, wt = contributions(test,eps)
    rng = np.random.default_rng(901)
    ks = {"RNE":[0]*len(ids),"DC":[1]*len(ids),
          "random_Walsh":rng.integers(2,N+1,len(ids)).tolist(),"fitted":ids.tolist()}
    results = {}
    for name, k in ks.items():
        p,s = encode(b[0],k,eps)
        vhat = mx.dequantize(p,s)
        vref = mx.dequantize(*mx.quantize(b[0]))
        err = ((vhat-b[0])**2).reshape(-1,N).sum(axis=1)
        base = ((vref-b[0])**2).reshape(-1,N).sum(axis=1)
        assert np.all(err <= (1+eps+1e-10)*base+1e-15)
        # Independently verify selected blocks in a mixed call.
        _,ind = np.unique(np.stack(b[2:],axis=1),axis=0,return_inverse=True)
        actual = np.bincount(ind.reshape(-1),weights=((vhat-b[0])*b[1]).sum(1))
        assert np.isclose(wt@(actual**2),objective(ct,wt,k),rtol=1e-8,atol=1e-14)
        results[name] = dict(ids=k, heldout_proxy_mse=objective(ct,wt,k),
                             heldout_v_mse=float(np.mean((vhat-b[0])**2)))
    return dict(eps=eps,train_questions=len(set(a[2])),test_questions=len(set(b[2])),
                results=results)


def synth(seed, offset, kind):
    rng = np.random.default_rng(seed)
    n,d = 256,128
    v = rng.normal(size=(n,d))
    g = rng.normal(size=(n,d))
    if kind=="aligned":
        g = .1*g + H[[3,7,11,18]].reshape(-1)*rng.normal(size=(n,4)).repeat(N,axis=1)
    return dict(v=v,g=g,qid=np.arange(n)//4+offset,event=np.arange(n)//2,
                age=rng.integers(32,1024,n))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train")
    parser.add_argument("--test")
    parser.add_argument("--eps",type=float,default=.01)
    args=parser.parse_args()
    if bool(args.train)!=bool(args.test):
        parser.error("Supply both splits or neither")
    if args.train:
        with np.load(args.train,allow_pickle=False) as train, np.load(args.test,allow_pickle=False) as test:
            print(json.dumps(run(train,test,args.eps),indent=2))
    else:
        assert np.array_equal(H@H.T,32*np.eye(N))
        output={"scope":"synthetic gradients only, no model evaluation"}
        for name in ("aligned","isotropic"):
            output[name]=run(synth(10,0,name),synth(11,1000,name),args.eps)
        print(json.dumps(output,indent=2))
