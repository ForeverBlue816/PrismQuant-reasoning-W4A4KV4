import itertools,types
import torch
import torch.nn as nn
import numpy as np
from split import distribution,transition,Decoder,swap_split
from rounding import coupled,dc_offset
from spectral import matrix,solve
from probe import LastMLP,adapter
torch.set_num_threads(1)
torch.manual_seed(1729)
def tree(temps):
    # Exhaust every length-3 binary path. Last level can also be an absorbing EOS.
    out=[]
    def rec(i,n,p0,p1,plus,minus,w):
        if n==3:
            out.append([p0,p1,plus,minus]);return
        z=torch.tensor([[.11*(i%3)-.08,.21-.03*i]],dtype=torch.double)
        p,q=(distribution(z,t,1,0) for t in temps)
        b=(p0*p+p1*q)/(p0+p1)
        v=torch.tensor([[1.,-1.]])*(-1)**i
        pp,r=transition(b,v,w,torch.ones((1,1),dtype=torch.bool),.7)
        mm,_=transition(b,v,w,torch.zeros((1,1),dtype=torch.bool),.7)
        for j in (0,1):
            rec(2*i+1+j,n+1,p0*p[0,j].item(),p1*q[0,j].item(),plus*pp[0,j].item(),minus*mm[0,j].item(),r[:,j:j+1])
    rec(0,0,1.,1.,1.,1.,torch.tensor([[.5]],dtype=torch.double))
    a,b,x,y=np.array(out).T
    assert np.allclose([a.sum(),b.sum(),x.sum(),y.sum()],1)
    residual=np.max(np.abs((a+b-x-y)*.5))
    assert residual<1e-13
    events=np.array(list(itertools.product([0.,1.],repeat=8)))
    A,B,X,Y=[events@u for u in [a,b,x,y]]
    gain=(1-A)*(1-B)-(1-X)*(1-Y)
    theory=((X-Y)**2-(A-B)**2)/4
    assert np.max(abs(gain-theory))<1e-13
    if temps[0]==temps[1]:assert gain.min()>-1e-13
    print('tree',temps,'events',len(events),'law err %.2g'%residual,
          'min/max Pass@2 gain %.6g / %.6g'%(gain.min(),gain.max()))
    # Naively repeat a 50/50 split at every step, even after the prefix posterior changed.
    p=torch.tensor([[.5,.5]],dtype=torch.double)
    plus,_=transition(p,torch.tensor([[1.,0.]]),torch.tensor([[.5]]),torch.tensor([[True]]))
    assert abs(float(plus[0,0])**2/2-.25)>.24

def witness():
    # Rank-3 is the only correct outcome in this synthetic one-step task.
    logits=torch.tensor([[.12,.06,0.]],dtype=torch.double)
    p=distribution(logits,.6,.95)
    plus,_=transition(p,torch.tensor([[0.,.2,1.]]),torch.tensor([[.5]]),torch.tensor([[True]]))
    assert float(plus[0,2])>5/9
    for ww in (.06,.5,.93):
        w=torch.tensor([[ww]],dtype=torch.double)
        s=torch.tensor([[0.,-.1,.2]])
        qp,r,ok=swap_split(p,logits,s,w,torch.tensor([[True]]),1.)
        qm,_,_=swap_split(p,logits,s,w,torch.tensor([[False]]),1.)
        assert bool(ok) and torch.allclose(qp*w+qm*(1-w),p)
        assert float(qp.min())>=-1.e-12 and torch.allclose(qp.sum(),torch.tensor(1.,dtype=torch.double))
        assert not bool(swap_split(p,logits,3*logits+1,w,torch.tensor([[True]]))[2])
        if ww==.5: assert float(qp[0,2])>5/9
    print('rank-3 witness' ,float(p[0,2]),float(plus[0,2]),'independent T bound',5/9)
    # Two outcomes, fast wrong and slow right. Splitting improves coverage but hurts FFS.
    print('FFS counterexample: iid pass .75 FFS .25; split pass 1 FFS 0')

def round_test():
    # 1024 phases integrate these dyadic fractional parts exactly
    n=1024
    u=(torch.randint(0,15*32,(1,128)).double()/32).expand(n,-1)
    a,b=coupled(u,(torch.arange(n,dtype=torch.double)[:,None]+.5)/n)
    assert torch.equal(a.mean(0),u[0]) and torch.equal(b.mean(0),u[0])
    assert (a-u).sum(1).abs().max()<1 and (b-u).sum(1).abs().max()<1
    f=u[0]%1
    assert torch.allclose(((a-u)*(b-u)).mean(0),-torch.minimum(f,1-f)**2)
    assert (a-b).sum(1).abs().max()<=1
    offset=dc_offset(u,torch.tensor(1.),a)
    assert torch.max(torch.abs((a+offset-u).mean(1)))<1e-12
    print('rounding passed 128 coordinates x 1024 phases; max absolute group sum error',float((a-u).sum(1).abs().max()))

def controls():
    ga=np.array([[1.,-1.],[.5,.5]])
    g,l,M=matrix(ga,ga,np.array([.3,.5]),np.array([np.eye(2),-np.diag([2.,0.])]))
    B=np.diag([1.,2.]); w,v=solve(M,B)
    assert np.allclose(M@v,w*B@v)
    assert np.allclose(v@B@v,1)
    assert np.all(solve(-np.eye(2))[1]==0)
    try:solve(g,l)
    except np.linalg.LinAlgError:pass
    else:raise AssertionError('indefinite loss matrix used as constraint')
    print('spectral checks passed')

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj=nn.Linear(8,12)
        self.up_proj=nn.Linear(8,12)
        self.down_proj=nn.Linear(12,8)
        for lin in (self.gate_proj,self.up_proj):
            lin.register_forward_pre_hook(lambda m,a: (a[0].round(),))
    def forward(self,x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x))*self.up_proj(x))

def runtime():
    mlp=MLP()
    norm=nn.LayerNorm(8)
    model=types.SimpleNamespace(model=types.SimpleNamespace(layers=[types.SimpleNamespace(mlp=mlp)],norm=norm),lm_head=nn.Linear(8,11))
    x=torch.randn(4,5,8)
    def fwd(x):return model.lm_head(norm(x+mlp(x)))[:,-1]
    orig=fwd(x)
    with LastMLP(model) as probe:
        z=fwd(x)
        assert torch.allclose(z,orig)
        assert torch.allclose(probe(False),orig,atol=1e-6)
        alt=probe()
        assert not torch.allclose(alt,orig)
        with torch.no_grad():
            raw=mlp.down_proj(torch.nn.functional.silu(nn.functional.linear(x,mlp.gate_proj.weight,mlp.gate_proj.bias))*nn.functional.linear(x,mlp.up_proj.weight,mlp.up_proj.bias))
            assert torch.allclose(alt,model.lm_head(norm(x+raw))[:,-1],atol=1e-6)
    assert torch.allclose(fwd(x),orig)
    for mode in ['quant','confidence','shuffled','iid','swap','swap_random']:
        for t in [(.6,.6),(.6,.85)]:
            dec=Decoder([1,-1,1,-1],t,mode,threshold=1)
            dec.sample(orig,torch.rand(4,dtype=torch.double),lambda:alt)
            dec.select(torch.tensor([1,3]))
            for _ in range(5):
                dec.sample(orig[[1,3]],torch.rand(2,dtype=torch.double),lambda:alt[[1,3]])
            assert all(d['max_law_error']<1e-12 for d in dec.diag)
    rq=types.SimpleNamespace(_select_side=lambda net,index:None,_sample=lambda *args:None)
    def testbatch(net,tok,prompts):
        z=fwd(x)
        rq._sample(z,torch.rand(4,dtype=torch.double),.6,.95,0)
        rq._select_side(net,torch.tensor([1,2]))
        return rq._sample(fwd(x[1:3]),torch.rand(2,dtype=torch.double),.6,.95,0)
    rq.generate_batch=testbatch
    with adapter(rq,model,'quant',1,(.6,.6),.95,0,dict(threshold=1.)) as events:
        assert rq.generate_batch(model,None,[1,2,3,4]).shape==(2,)
    assert rq.generate_batch==testbatch and events[0]['steps']==2
    print('mock Qwen-shaped MLP, scoped hooks, posterior update and batch compaction passed')
if __name__=='__main__':
    tree((.6,.6));tree((.6,.85));witness();round_test();controls();runtime()
