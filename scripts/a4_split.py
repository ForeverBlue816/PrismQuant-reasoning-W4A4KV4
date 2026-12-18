"""Split the real A4 projected SSE. No model loading. Works with
NumPy arrays or torch tensors. Use aligned matrices [queries, d_out].
L = (x_j-x_ref) @ W.T, F = (Q_refgrid(x_j)-Q_refgrid(x_ref)) @ W.T,
D = (Q_dynamic(x_j)-Q_dynamic(x_ref)) @ W.T. No bias differences.
Pass actual outputs from the same replay. See README.md for controls.
"""
import numpy as np

def reference_grid(base, vr, star, group):
    """Grid for current asymmetric g128 implementation. Stop on any mismatch.
    vr is scripts/pq_vround.py, base is nar.experiment from the pinned runtime."""
    import torch
    nearest,info=vr.v_qdq(base,star,group,"nearest",detail=True)
    grid=(base,group,info["scale"],info["zero"])
    actual=base.dynamic_asym_int4(star,group)[0]
    if not torch.equal(nearest,actual) or not torch.equal(fixed_qdq(star,grid),actual):
        raise RuntimeError("Frozen grid disagrees with real A4 at reference")
    return grid

def fixed_qdq(x,grid):
    import torch
    base,group,scale,zero=grid
    xg=base.group_view(x.float(),group)
    if xg.shape[:-1]!=scale.shape[:-1] or xg.shape[-1]!=group:
        raise ValueError("Reference group shape changed")
    codes=torch.round((xg-zero)/scale).clamp(0,15)
    return (codes*scale+zero).reshape_as(x).to(x.dtype)

def terms(L, F, D):
    """Return one row of additive metrics per measured query. Do not
    average ratios across chunks. Group by prompt and sum first."""
    if L.ndim != 2 or L.shape != F.shape or L.shape != D.shape:
        raise ValueError("All inputs must have the same shape [queries, output_dim]")
    is_numpy = isinstance(L, np.ndarray)
    l, f, d = [(x.astype(np.float64) if is_numpy else x.detach().double()) for x in (L, F, D)]
    h, r = f-l, d-f
    def dot(u,v):
        return (u*v).sum(1)
    columns = {
        "linear":dot(l,l), "fixed":dot(f,f), "dynamic":dot(d,d),
        "grid_sq":dot(h,h), "grid_cross":2*dot(l,h),
        "regrid_sq":dot(r,r), "regrid_cross":2*dot(f,r),
    }
    if is_numpy:
        return columns
    import torch
    data = torch.stack(list(columns.values()), 1).cpu().numpy()
    return dict(zip(columns, data.T))

def check(t):
    if not all(np.isfinite(v).all() for v in t.values()):
        raise ValueError("Non-finite diagnostic")
    fixed = t["linear"] + t["grid_sq"] + t["grid_cross"]
    dyn = t["fixed"] + t["regrid_sq"] + t["regrid_cross"]
    for a,b in ((fixed,t["fixed"]), (dyn,t["dynamic"])):
        np.testing.assert_allclose(a,b,rtol=1.e-8,atol=1.e-10)

def excess(A,B):
    """Signed B-minus-A effect per query in SSE units. Subtract after
    computing both decompositions. Check query order before calling."""
    check(A)
    check(B)
    if set(A)!=set(B) or any(np.shape(A[k])!=np.shape(B[k]) for k in A):
        raise ValueError("Mismatched rows or columns")
    return dict(linear=B["linear"]-A["linear"],
                fixed_increment=(B["fixed"]-B["linear"])-(A["fixed"]-A["linear"]),
                dynamic_increment=(B["dynamic"]-B["fixed"])-(A["dynamic"]-A["fixed"]),
                total=B["dynamic"]-A["dynamic"])

if __name__ == "__main__":
    rng=np.random.default_rng(20261218)
    # Synthetic counterfactual. This is NOT the PrismQuant quantizer.
    x=rng.normal(size=(24,128))
    w=rng.normal(size=(32,128))
    def mock(y,grid):
        z=grid.min(axis=1,keepdims=True)
        step=np.maximum(np.ptp(grid,axis=1,keepdims=True)/15.,1.e-9)
        return np.clip(np.rint((y-z)/step),0,15)*step+z
    def mock_replay(y):
        L=(y-x)@w.T
        F=(mock(y,x)-mock(x,x))@w.T
        D=(mock(y,y)-mock(x,x))@w.T
        return terms(L,F,D)
    ref=mock_replay(x)
    assert max(ref["dynamic"])==0
    A,B=[mock_replay(x+0.05*rng.normal(size=x.shape)) for _ in range(2)]
    v=excess(A,B)
    np.testing.assert_allclose(v["linear"]+v["fixed_increment"]+v["dynamic_increment"],v["total"])
    print("PASS NumPy synthetic identity and paired excess, 24 queries")
