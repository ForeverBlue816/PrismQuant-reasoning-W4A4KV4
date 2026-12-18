"""PrismQuant V • CPU reference for 32-channel MXFP4. Python 3 + NumPy.
Run: python PrismQuant_MXFP4_V.py
Real tensors: python PrismQuant_MXFP4_V.py rotated_v.npy
Input: finite float V[..., head_dim] AFTER R2, BEFORE V-QDQ, unpadded, eligible
for quantization. Each final dimension is a multiple of 32. No token-window
logic is applied here. Pass ONLY the V rows being quantized at that step.

A = quantize(x, None)               # nearest, ties to even (RNE)
B = quantize(x, 0.01)               # joint rounding with +1% block SSE budget
C = quantize(x, 0.01, fixed_signs)  # matched random-sign control
xhat = dequantize(*B)
np.inf instead of 0.01 = minimize projected error without an SSE cap.
The bounded version includes RNE among its feasible solutions. Optimization
covers only adjacent representable neighbors; exact codebook hits stay fixed.
No affine offset. Logical packing is linear, not a hardware-specific swizzle.
Only the E2M1 nibbles and E8M0 scale bytes are needed to decode, even for C.
References: https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
https://docs.nvidia.com/cudnn/operations/BlockScaling/batch_invariant_mx_quantize
The scale is the ideal real-number ceil(amax/6) to a power of two, not a
claim of byte identity at every FP32 library boundary. Use as an oracle
for local replay, not to estimate GPU throughput or end-to-end memory.

For the agent: keep the existing INT4 study frozen. Reuse the same V slices
for A/B/C and for an unrounded V* reference. Do not alter K, R2, W, A or
the last-32-token window. The 32-channel MX blocks have a different axis
from that window. Preserve the full 128-dimensional head for projection
metrics. Compare the real o_proj output including A4 and answer NLL. Do
not reuse the uniform INT4 rho threshold. Report packed bytes separately
from QDQ runtime. Nothing here changes the repository or launches a job.
"""
import sys
import numpy as np

# All grid values are expressed in ticks of one half, before applying the scale.
LEVEL = np.array([-12,-8,-6,-4,-3,-2,-1,0,1,2,3,4,6,8,12], dtype=np.int16)
MAG = LEVEL[7:]
N = 32

def _prepare(x):
    a = np.max(np.abs(x), axis=-1)
    # frexp(amax) = f * 2**k. 6 * 2**(k-3) is the breakpoint f=0.75.
    f, k = np.frexp(a)
    e = np.where(a == 0, -127, k - 3 + (f > .75))
    e = np.clip(e, -127, 127).astype(np.int32)
    sf = (e + 127).astype(np.uint8)
    y = np.ldexp(x, 1-e[:,None])
    h = np.searchsorted(LEVEL, y, side="left").clip(0, len(LEVEL)-1)
    l = np.where((h == 0) | (LEVEL[h] <= y), h, h-1)
    lo, hi = LEVEL[l], LEVEL[h]
    dl, dh = np.abs(y-lo), np.abs(hi-y)
    # parity of the encoding's mantissa, including on the negative half
    nearest = np.where((dl < dh) | ((dl == dh) & (np.abs(l-7)%2 == 0)), lo, hi)
    return sf, y, lo, hi, nearest

def _solve(y, lo, hi, nearest, eps):
    """DP on total increments. At most 4*32+1 reachable tick indices."""
    diff = hi-lo
    n = len(y)
    width = int(diff.sum(axis=1).max()) + 1
    j = np.arange(width, dtype=np.int32)[None,:]
    row = np.arange(n)
    cost = np.full((n, width), np.inf)
    cost[:,0] = 0.
    take = np.empty((N, n, width), dtype=bool)
    for i in range(N):
        prev = j-diff[:,i,None]
        down = cost + (lo[:,i,None]-y[:,i,None])**2
        up = cost[row[:,None], np.maximum(0,prev)] + (hi[:,i,None]-y[:,i,None])**2
        up[prev<0] = np.inf
        take[i] = up < down
        cost = np.minimum(up, down)
    baseline = (nearest-lo).sum(axis=1)
    feasible = np.isfinite(cost)
    if np.isfinite(eps):
        feasible &= cost <= (1.+eps)*cost[row,baseline,None]
    err = np.abs(j-(y-lo).sum(axis=1, keepdims=True))
    err[~feasible] = np.inf
    # smallest projected error, then SSE, then prefer original codes if tied
    good = err == err.min(axis=1, keepdims=True)
    sse = np.where(good, cost, np.inf)
    idx = sse.argmin(axis=1)
    keep = sse[row,baseline] == sse[row,idx]
    q = lo.copy()
    for i in reversed(range(N)):
        use = take[i,row,idx]
        q[:,i] += use*diff[:,i]
        idx -= use*diff[:,i]
    assert np.all(idx == 0)
    q[keep] = nearest[keep]
    return q

def quantize(x, eps=None, signs=None):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim < 1 or not x.size or x.shape[-1]%N or not np.isfinite(x).all():
        raise ValueError("Expected finite nonempty array with 32-channel groups")
    if np.max(np.abs(x)) > np.finfo(np.float32).max:
        raise ValueError("Only the finite float32 input range is supported")
    if eps is not None and not (eps >= 0):
        raise ValueError("Invalid relative block SSE allowance")
    if signs is None:
        signs = np.ones(x.shape[-1], dtype=np.int8)
    signs = np.broadcast_to(signs,x.shape)
    if not np.all((signs==1)|(signs==-1)):
        raise ValueError("Sign entries must be -1 or 1")
    blocks = x.reshape(-1,N)
    signs = signs.reshape(-1,N)
    packed = np.empty((len(blocks),N//2), dtype=np.uint8)
    scales = np.empty(len(blocks), dtype=np.uint8)
    for start in range(0,len(blocks),512):
        sl = slice(start,start+512)
        sg = signs[sl]
        sf, y, lo, hi, near = _prepare(blocks[sl]*sg)
        q = near if eps is None else _solve(y,lo,hi,near,eps)
        q = q*sg
        neg = (q<0) | ((q==0)&np.signbit(blocks[sl]))
        code = np.searchsorted(MAG,np.abs(q)).astype(np.uint8) | (neg.astype(np.uint8)<<3)
        packed[sl] = code[:,0::2] | (code[:,1::2]<<4)
        scales[sl] = sf
    return (packed.reshape(x.shape[:-1]+(x.shape[-1]//2,)),
            scales.reshape(x.shape[:-1]+(x.shape[-1]//N,)))

def dequantize(packed, sf):
    packed, sf = np.asarray(packed, np.uint8), np.asarray(sf, np.uint8)
    if packed.shape[:-1]!=sf.shape[:-1] or packed.shape[-1]!=16*sf.shape[-1] or (sf==255).any():
        raise ValueError("Bad shapes or E8M0 NaN")
    code = np.stack([packed&15,packed>>4],axis=-1).reshape(-1,N)
    q = MAG[code&7]*np.where((code&8)!=0,-1.,1.)
    x = np.ldexp(q, sf.reshape(-1,1).astype(np.int32)-128)
    return x.reshape(sf.shape[:-1]+(N*sf.shape[-1],))

def check():
    from itertools import product
    rng = np.random.default_rng(124)
    # Packed nibble order, full E2M1 grid, midpoint ties, E8M0, signed zero.
    p = np.tile(np.arange(0,16,2,dtype=np.uint8) | (np.arange(1,16,2,dtype=np.uint8)<<4),2)
    v = dequantize(p, [127])
    assert np.array_equal(quantize(v)[0],p)
    edge = np.array([.25,.75,1.25,1.75,2.5,3.5,5.,6.])
    x = np.tile(np.r_[edge,-edge],2)
    expect = np.array([0.,1.,1.,2.,2.,4.,4.,6.])
    assert np.array_equal(dequantize(*quantize(x)),np.tile(np.r_[expect,-expect],2))
    for a in (0.,1e-40,1.,3.,6.,6.00001,12.,1000.):
        x = np.full(32,a)
        p,sf=quantize(x)
        assert abs(dequantize(p,sf)[0]-a) <= 2.**(int(sf[0])-127)
    # Compare to independent exhaustive search over 8 varying entries.
    mask = np.array(list(product([0,1],repeat=8)))
    for _ in range(35):
        x = np.zeros(N)
        x[:8] = rng.uniform(-6,6,8)
        x[-1] = 6.
        sg = rng.choice([-1,1],size=N)
        grid = LEVEL/2.
        upper = np.searchsorted(grid, x[:8])
        choices = grid[upper-1+mask]
        delta = choices-x[:8]
        cost = (delta**2).sum(1)
        err = np.abs(delta@sg[:8])
        for eps in (0.,.01,.05,np.inf):
            y = dequantize(*quantize(x,eps,sg))
            ok = cost <= cost.min()*(1+eps)
            best = np.lexsort((cost,np.where(ok,err,np.inf)))[0]
            assert abs(np.abs((y-x)@sg)-err[best]) < 1e-10
            assert abs(((y-x)**2).sum()-cost[best]) < 1e-10
    print("PASS: packing, ties, scales, 140 brute-force comparisons")

def demo(x):
    x = np.asarray(x,dtype=np.float64)
    a,sa = quantize(x)
    xn = dequantize(a,sa)
    def error(z):
        e = (z-x).reshape(-1,N)
        return np.column_stack([(e**2).sum(1),e.sum(1)**2/N])
    ref = error(xn)
    if not np.all(ref.sum(0)>0):
        print("Zero baseline denominator; ratio omitted.")
        return
    print("blocks",len(ref),"payload bytes",a.nbytes+sa.nbytes)
    for eps in (.01,.05,np.inf):
        p,sf = quantize(x,eps)
        assert np.array_equal(sa,sf)
        y = dequantize(p,sf)
        actual = error(y)
        assert np.all(actual[:,1] <= ref[:,1]+1e-10*(1+ref[:,0]))
        if np.isfinite(eps):
            assert np.all(actual[:,0] <= ref[:,0]*(1+eps+1e-10))
        ratios = actual.sum(0)/ref.sum(0)
        print(f"cap {eps}: total SSE ratio {ratios[0]:.6f}, block DC SSE ratio {ratios[1]:.6f}, "
              f"codes changed {np.mean(y!=xn):.3%}")

        full = (y-x).sum(axis=-1)
        full_ref = (xn-x).sum(axis=-1)
        if np.square(full_ref).sum() > 0:
            ratio = np.square(full).sum()/np.square(full_ref).sum()
            worse = np.mean(np.abs(full)>np.abs(full_ref)+1e-12)
            print(f"  whole-head DC SSE ratio {ratio:.6f}, fraction with higher abs. DC error {worse:.3%}")

if __name__ == "__main__":
    check()
    if len(sys.argv)>1:
        demo(np.load(sys.argv[1],allow_pickle=False))
    else:
        print("Synthetic Gaussian values only. No model evaluated.")
        demo(np.random.default_rng(20261215).standard_normal((4096,128)))
