from reflected_int4 import *
import json
rng=np.random.default_rng(128)
info={}
x=rng.standard_t(4,size=(512,1536))
x[0,:128]=2.75
grid=group_grid(x)
def err(t,meta=None):
    return reconstruct(grid,t,meta)[0]-x
def sse(t,meta=None):
    return (err(t,meta).reshape(-1,128)**2).sum(1)
v,w,l=sse(1),sse(-1),sse(0)
assert np.allclose(v,w,atol=1e-11) and (v>=l-1e-11).all()
for t in [-.8,-.25,.75]:
    assert np.allclose(sse(t),l+t*t*(v-l))
assert np.allclose(err(1).reshape(-1,128).mean(1),err(-1).reshape(-1,128).mean(1))
info['synthetic_groups']=dict(n=len(v),max_abs_sse_gap=float(abs(v-w).max()),
    rel_sse_gap=float(abs(v-w).max()/v.mean()),
    fraction_of_groups_changing_reconstruction=float(np.mean(np.max(abs(err(1)-err(-1)).reshape(-1,128),axis=1)>1e-11)),
    fp16_metadata_median_rel_gap=float(np.median(abs(sse(1,np.float16)-sse(-1,np.float16))/np.maximum(sse(1,np.float16),1e-12))),
    fp16_metadata_p99_rel_gap=float(np.quantile(abs(sse(1,np.float16)-sse(-1,np.float16))/np.maximum(sse(1,np.float16),1e-12),.99)))
for d in [1536,2560]:
    ms=moments(d,n=10000)
    assert np.isclose(ms[1]['nu'],ms[-1]['nu'],rtol=1e-12)
    assert abs(ms[1]['mu']+ms[-1]['mu']-2*ms[0]['mu'])<1e-14
    info['haar_'+str(d)]=ms

# Test full R and real recoding under conditional Haar completion at small dimension.
d=12; g=6
U=orthogonal(d,rng)[:,:2]
P=U@U.T
H=np.eye(d)-P
D=np.repeat(np.eye(2),g,axis=0)/np.sqrt(g)
X=rng.standard_normal((3,d)); r=X@H
ms=moments(d,g,n=30000)
data=[]
for i in range(2400):
    R=completion(U,g,seed=i)
    assert np.allclose(R.T@R,np.eye(d)) and np.allclose(R.T@D@D.T@R,P)
    z=group_grid(X@R.T,g)
    E=reconstruct(z,-1)[0]@R-X
    data.append([(E*r).sum()/(r*r).sum(),(E*E).sum()/(r*r).sum()])
m,se=np.mean(data,axis=0),np.std(data,axis=0)/np.sqrt(len(data))
target=np.array([ms[-1]['mu'],ms[-1]['nu']])
assert np.all(abs(m-target)<6*se+1.e-5)
info['conditional_haar']={'mu_nu':m.tolist(),'sample_se':se.tolist(),'prediction':target.tolist()}

# Nontrivial signed two-family toy; compare complete angular grid and endpoints.
C=np.array([[2.,.2],[.2,1.]])
B=np.array([[[1.,-2.],[-2.,.4]],[[-.8,1.5],[1.5,-.3]]])
mu={1:.0004,-1:-.020}
lam=.01
s=solve(C,B,mu,group=2,penalty=lam)
theta=np.linspace(0,np.pi,100001)
v=np.stack([np.cos(theta),np.sin(theta)])
brute=-np.inf
for i,j in product([1,0,-1],repeat=2):
    A=sum((mu[t] if t else np.mean(list(mu.values())))*b for t,b in zip((i,j),B))-lam*C
    brute=max(brute,float(np.trace(A)-((A@v)*v).sum(0).min()))
assert -1.e-12<s['value']-brute<1.e-8
info['spectral_vs_grid']={'optimum':s['value'],'grid':brute,'signs':s['signs'],'gap':s['value']-brute}
print(json.dumps(info,indent=2))
