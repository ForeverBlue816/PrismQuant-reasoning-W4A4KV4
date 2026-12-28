"""A tiny on-policy tree. Check the signed gradient AND the Haar reduction.
Each path has two actions; the first changes the second input. Utility is fixed
per leaf and distinguishes correct-fast, correct-late, and incorrect. Not LLM data.
"""
import numpy as np
from reflected_int4 import completion,group_grid,reconstruct,moments,solve,symmetric
import json
rng=np.random.default_rng(126)
d=12
g=6
X=rng.normal(size=(3,d))
V=rng.normal(size=(3,d))*.34
offset=np.array([-.1,.25,-.17])
def sig(y):
    return 1/(1+np.exp(-y))
def policy(x):
    return sig((x*V).sum(axis=-1)+offset)
# Log2-trapezoid weights on same budgets as the real experiments.
b=np.array([2,4,8,12,16,24,32])*1024
w=np.diff(np.log2(b))/8
weight=np.r_[w,0]+np.r_[0,w]
lengths=np.array([[7000,22000],[3000,14000]])
ok=np.array([[1,1],[0,1]])
reward=ok*((lengths[...,None]<=b)@weight)
def J(x):
    a,f,h=np.moveaxis(policy(x),-1,0)
    return (1-a)*((1-f)*reward[0,0]+f*reward[0,1])+a*((1-h)*reward[1,0]+h*reward[1,1])
p=policy(X)
G=np.zeros_like(X)
for i in range(2):
    for j in range(2):
        mass=(p[0] if i else 1-p[0])*(p[1+i] if j else 1-p[1+i])
        returns=mass*(reward[i,j]-J(X))
        G[0]+=returns*(i-p[0])*V[0]
        G[1+i]+=returns*(j-p[1+i])*V[1+i]
B=[symmetric(X[:1].T@G[:1]),symmetric(X[1:].T@G[1:])]
C=X.T@np.diag([1,1-p[0],p[0]])@X
mu={t:v['mu'] for t,v in moments(d,g,50000,2345).items()}
penalty=.0001
opt=solve(C,B,mu,group=g,penalty=penalty)
t0,t1=opt['signs']
H=np.eye(d)-opt['U']@opt['U'].T
pred=np.trace(H@(mu[t0]*B[0]+mu[t1]*B[1]))
assert abs(pred-penalty*np.trace(H@C)-opt['value'])<1e-11
E=[]
for k in range(5000):
    R=completion(opt['U'],g,k+6400)
    encoded=X@R.T
    q=np.vstack([reconstruct(group_grid(encoded[:1],g),t0)[0],reconstruct(group_grid(encoded[1:],g),t1)[0]])
    E.append(q@R-X)
E=np.array(E)
directions=(E*G).sum((1,2))
h=1e-4
fd=(J(X+h*E)-J(X-h*E))/(2*h)
err=float(abs(directions-fd).max())
se=directions.std()/np.sqrt(len(directions))
assert err<1.e-9 and abs(directions.mean()-pred)<6*se+2.e-5
print(json.dumps(dict(source='synthetic two-step tree',signs=opt['signs'],
    max_local_derivative_error=err,predicted_mean_slope=pred,
    measured_mean_slope=directions.mean(),monte_carlo_se=se,
    finite_endpoint_change_mean=(J(X+E)-J(X)).mean(),
    fraction_opposite_direction=float(np.mean((J(X+E)-J(X))*pred<0))),indent=2))
