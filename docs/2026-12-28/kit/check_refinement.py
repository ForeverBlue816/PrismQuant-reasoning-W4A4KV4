from reflected_int4 import *
import json
rng=np.random.default_rng(321)
d=1536
m=12
g=128
U=np.linalg.qr(rng.normal(size=(d,m)),mode="reduced")[0]
D=np.repeat(np.eye(m),g,axis=0)/np.sqrt(g)
X=rng.normal(size=(64,d))
G=rng.normal(size=(64,d))
R=completion(U,g)
R1=refine_mean_basis(R,U,X,G,g)
p=group_grid(X@R.T,g)
q=group_grid(X@R1.T,g)
same=int(np.count_nonzero(p[0]!=q[0]))
assert same==0
assert np.allclose(R1.T@R1,np.eye(d))
assert np.allclose(R1.T@D@D.T@R1,U@U.T)
results={'input':'synthetic normal activations and independent random signed directions','d':d,'changed_codes':same}
increments=[]
for t in [1,0,-1]:
    e=reconstruct(p,t)[0]@R-X
    f=reconstruct(q,t)[0]@R1-X
    diff=(e*e).sum(1)-(f*f).sum(1)
    assert np.allclose(diff,0)
    increments.append(float(((f-e)*G).sum()))
    assert increments[-1]>=-1.e-10
    results[t]=dict(max_abs_sse_gap=float(abs(diff).max()),linear_surrogate_change=increments[-1])
assert np.allclose(increments,increments[0])
site=np.arange(len(X))%2
Rc,ts=finite_solve(R,U,X,G,site)
vals={}
for a,b in product([1,0,-1],repeat=2):
    v=np.where((site==0)[:,None],reconstruct(q,a)[0],reconstruct(q,b)[0])@Rc-X
    vals[a,b]=float((G*v).sum())
assert abs(max(vals.values())-vals[ts[0],ts[1]])<1e-9
results["joint_signs"]=ts
results["joint_optimum_gap"]=max(vals.values())-vals[ts[0],ts[1]]
print(json.dumps(results,indent=2))
