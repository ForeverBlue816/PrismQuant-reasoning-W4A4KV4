"""CPU oracles for the DAR / MXFP4 pilot. NumPy only, no model or cluster access.

Run python dar_mx_checks.py for synthetic checks. The MX oracle uses the
project's ceiling rule, round-to-nearest-even, signed zero, and low nibble
first. Inputs are finite, unpadded and already in the rotated coordinates.
This is not a production kernel, RL optimizer, or speed benchmark.
"""
import numpy as np

MAG = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])


def mx_encode(x):
    """Quantize over contiguous 32-element blocks on the last (K) axis."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 0 or x.shape[-1] == 0 or x.shape[-1] % 32 or not np.isfinite(x).all():
        raise ValueError("finite array with positive K divisible by 32 required")
    block = x.reshape(-1, 32)
    mx = np.max(np.abs(block), axis=1)
    frac, exp = np.frexp(mx)
    # ceil(log2(mx/6)), stable at exact powers and their neighbours
    e = np.where(mx == 0, -127, exp - 3 + (frac > .75)).clip(-127,127).astype(int)
    val = np.ldexp(np.abs(block), -e[:,None])
    # Search over the 8 positive magnitudes, even mantissa wins at a tie.
    mid = (MAG[1:] + MAG[:-1])/2
    idx = np.searchsorted(mid, val, side="left")
    ties = (idx < 7) & (val == mid[np.minimum(idx,6)])
    idx += ties & ((idx % 2) == 1)
    code = idx.astype(np.uint8) | (np.signbit(block).astype(np.uint8) << 3)
    p = code[:,0::2] | (code[:,1::2] << 4)
    return (p.reshape(x.shape[:-1]+(x.shape[-1]//2,)),
            (e+127).astype(np.uint8).reshape(x.shape[:-1]+(x.shape[-1]//32,)))


def mx_decode(p, scales):
    p, sf = np.asarray(p,np.uint8), np.asarray(scales,np.uint8)
    if p.shape[:-1] != sf.shape[:-1] or p.shape[-1] != sf.shape[-1]*16 or (sf == 255).any():
        raise ValueError("bad MX shapes or non-finite scale")
    code = np.stack([p & 15, p >> 4],axis=-1).reshape(-1,32)
    val = np.where(code < 8,1.,-1.)*MAG[code & 7]
    return np.ldexp(val,sf.reshape(-1,1).astype(int)-127).reshape(p.shape[:-1]+(2*p.shape[-1],))


def mx_qdq(x):
    return mx_decode(*mx_encode(x))


def lite(x, theta):
    """Post-rotate an R1 output in zero-mean Walsh planes, one angle vector
    shared across all groups and layers. The inverse uses -theta.
    Calling code must transform rotated weights consistently.
    """
    x = np.asarray(x,float)
    theta = np.asarray(theta,float)
    if x.shape[-1] % 128 or theta.ndim!=1 or not 1 <= theta.size <= 63:
        raise ValueError("need whole 128-wide groups and 1..63 angles")
    F = np.ones((1,1))
    for _ in range(7):
        F = np.block([[F,F],[F,-F]])
    a,b = np.split(F[1:1+2*len(theta)]/np.sqrt(128.),2)
    z = x.reshape(-1,128)
    u,v = z@a.T,z@b.T
    cs,sn = np.cos(theta)-1.,np.sin(theta)
    return (z + (u*cs-v*sn)@a + (u*sn+v*cs)@b).reshape(x.shape)


def paired_scores(dot, nout):
    """Single trajectory window. dot[p,i] = paired g_pi dot delta_i.
    All sites i for a single p must share the same output sample vector.
    Gradients are of a SUM across output positions. No time normalization
    in the input. Do not combine independently seeded per-layer probes.
    """
    z = np.asarray(dot,float)
    if z.ndim!=2 or min(z.shape)==0 or not np.isfinite(z).all() or nout < 1:
        raise ValueError("invalid probe array or denominator")
    diag = np.mean((z*z).sum(1))/(2*nout)
    joint = np.mean(z.sum(1)**2)/(2*nout)
    return dict(diag=float(diag),joint=float(joint),cross=float(joint-diag))


def r1_moment(x, probe, row_weight, chunk=2048):
    """Return unnormalized sum w_i tr(G_i) x_i x_i^T, and row scores.
    x [rows,d], probe [rows,P,d] in the SAME pre-gamma coordinates.
    probe includes current + future already, not an average along time.
    Supply the row weights externally for equal-question weighting. Accumulate
    partial sums over all layers and both entries before calling anchors.
    """
    x,probe,w = map(np.asarray,(x,probe,row_weight))
    if (x.ndim!=2 or probe.ndim!=3 or probe.shape[0]!=len(x)
        or probe.shape[2]!=x.shape[1] or probe.shape[1]<1 or w.shape!=(len(x),)
        or np.any(w<0) or chunk<1):
        raise ValueError("bad dimensions or weights")
    M=np.zeros((x.shape[-1],)*2)
    tr=np.zeros(len(x))
    for i in range(0,len(x),chunk):
        sl=slice(i,i+chunk)
        g=probe[sl].astype(float)
        tr[sl]=np.einsum('npd,npd->n',g,g)/probe.shape[1]
        a=x[sl].astype(float)*np.sqrt(w[sl]*tr[sl])[:,None]
        M+=a.T@a
    if not np.isfinite(M).all():
        raise ValueError("nonfinite moment")
    return M,tr


def anchors(M, rank):
    if not 1<=rank<=len(M):
        raise ValueError("invalid rank")
    return np.linalg.eigh((M+M.T)*.5)[1][:,-rank:][:,::-1]


def area(length, correct, budgets=(2048,4096,8192,12288,16384,24576,32768)):
    """Per-answer normalized trapezoid area vs log2 budget in [0,1]."""
    b = np.asarray(budgets,float)
    if b.ndim!=1 or len(b)<2 or np.any(b<=0) or np.any(np.diff(b)<=0):
        raise ValueError("invalid budget list")
    width = np.diff(np.log2(b))
    ok = np.asarray(correct,bool)[...,None] & (np.asarray(length)[...,None] <= b)
    return ((ok[...,:-1].astype(float) + ok[...,1:].astype(float))*width).sum(-1)/(2*width.sum())


def rollout_reward(length, correct, ended):
    """Training only. Correct requires the same verified final-answer grader."""
    n = np.asarray(length)
    valid = np.asarray(ended,bool) & np.asarray(correct,bool) & (n>0) & (n<=8192)
    return valid*(.8+.2*area(n, valid, (2048,4096,8192)))


def loo_advantages(rewards):
    """Leave-one-out baseline, last axis is independent rollouts of one prompt."""
    r = np.asarray(rewards,float)
    if r.ndim<1 or r.shape[-1]<2 or not np.isfinite(r).all():
        raise ValueError("need groups with at least two finite rewards")
    return (r-r.mean(axis=-1,keepdims=True))*(r.shape[-1]/(r.shape[-1]-1))


def check():
    rng = np.random.default_rng(20261222)
    z = np.tile([.25,.75,1.25,1.75,2.5,3.5,5.,6.],4)
    z[16:] *= -1
    expected = np.tile([0.,1.,1.,2.,2.,4.,4.,6.],4)
    expected[16:] *= -1
    v = mx_qdq(z)
    assert np.array_equal(v,expected) and np.array_equal(np.signbit(v),np.signbit(expected))
    a = np.array([0.,2.**-127, 1.,3.,6.,np.nextafter(6.,np.inf),12.,2.**127])
    _,sf = mx_encode(np.repeat(a[:,None],32,axis=1))
    assert sf.ravel().tolist()==[0,0,125,126,127,128,128,252]
    x = rng.normal(size=(17,1536))
    w = rng.normal(size=(12,1536))
    p,s = mx_encode(x)
    assert p.nbytes+s.nbytes == x.size//32*17
    assert np.array_equal(mx_qdq(2*x),2*mx_qdq(x))
    assert not np.allclose(mx_qdq(x+1.),mx_qdq(x)+1.)
    # A fixed rotation must preserve the full-precision function.
    angle = rng.uniform(-.10,.10,8)
    rot = lite(x,angle)
    np.testing.assert_allclose(lite(rot,-angle),x,atol=1e-12)
    np.testing.assert_allclose(rot@lite(w,angle).T,x@w.T,atol=1e-11)
    np.testing.assert_allclose(rot.reshape(-1,128).mean(1),x.reshape(-1,128).mean(1),atol=1e-14)
    # Exact two-point check of the signed cross term, same probe at both sites.
    assert paired_scores([[1,-1],[-1,1]],1)==dict(diag=1.,joint=0.,cross=-1.)
    assert paired_scores([[1,1],[-1,-1]],1)==dict(diag=1.,joint=2.,cross=1.)
    # Enumerate all 3^3 independently sampled softmax scores on a tiny sequence.
    from itertools import product
    J = rng.normal(size=(3,3,4,5))  # output, class, site, coordinate
    prob = rng.dirichlet(np.ones(3),size=3)
    e = rng.normal(size=(4,5))
    contributions = np.einsum('tkid,id->tki',J,e)
    F = np.array([np.diag(v)-np.outer(v,v) for v in prob])
    C = np.einsum('tki,tkl,tlj->ij',contributions,F,contributions)
    M = np.zeros_like(C)
    for y in product(range(3), repeat=3):
        score = np.eye(3)[list(y)]-prob
        signed = np.einsum('tk,tki->i',score,contributions)
        M += np.prod(prob[np.arange(3),list(y)])*np.outer(signed,signed)
    np.testing.assert_allclose(C,M,atol=1e-12)
    g=rng.normal(size=(17,4,12))
    X=rng.normal(size=(17,12))
    w=rng.uniform(size=17)
    T,weights=r1_moment(X,g,w,chunk=5)
    Tref=sum(float(w[i])*np.square(g[i]).sum()/4*np.outer(xi,xi)
             for i,xi in enumerate(X))
    np.testing.assert_allclose(T,Tref,atol=1e-12)
    U=anchors(T,3)
    np.testing.assert_allclose(U.T@U,np.eye(3),atol=1e-12)
    np.testing.assert_allclose(rollout_reward([2048,2049,4097,8192,800,8193],
                               [1,1,1,1,0,1],[1,1,1,0,1,1]),[1.,.95,.85,0.,0.,0.])
    np.testing.assert_allclose(loo_advantages([[1,1,1,1],[1,0,0,0]]),
                               [[0,0,0,0],[1,-1/3,-1/3,-1/3]])
    B = [2048,4096,8192,12288,16384,24576,32768]
    for count,target in [([0,0,10,29,54,77,84],21.95),([0,1,6,22,38,70,81],18.24)]:
        L = np.repeat(B,np.diff([0]+count))
        assert abs(100*area(L,True).sum()/120-target)<.005
    print("PASS: MX rounding/packing, Lite rotations, paired Fisher, R1 moment, reward, AUC")


if __name__=="__main__":
    check()

