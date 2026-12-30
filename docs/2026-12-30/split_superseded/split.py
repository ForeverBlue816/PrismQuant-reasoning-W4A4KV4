"""PyTorch reference. Common trajectory law preserved by a sequential posterior split.
A row stores its own posteriors. There is no message from its sibling.
"""
import torch

def distribution(logits, temperature, top_p=.95, top_k=0):
    if temperature<=0 or not 0<top_p<=1 or top_k<0:
        raise ValueError('bad temperature or filter')
    z=logits/temperature
    if top_k:
        cut=z.topk(top_k,dim=-1).values[...,-1:]
        z=z.masked_fill(z<cut,-torch.inf)
    p=torch.softmax(z.double(),-1)
    sorted_p,ids=p.sort(-1,descending=True)
    active=(sorted_p.cumsum(-1)-sorted_p)<top_p
    m=sorted_p*active
    return torch.zeros_like(p).scatter(-1,ids,m/m.sum(-1,keepdim=True))

def mass_split(p,score,w,strength=1.):
    """Return P(+ | h,a). w shape [batch,1]. Scores only order atoms.
    Maximize E[r(a)*score(a)] over 0<=r<=1, E_p r=w for strength 1.
    """
    if not 0<=strength<=1:raise ValueError('strength outside [0,1]')
    ids=score.argsort(-1,descending=True)
    x=p.gather(-1,ids)
    cum=x.cumsum(-1)
    left=torch.cat((torch.zeros_like(x[:,:1]),cum[:,:-1]),1)
    share=((w-left)/x.clamp_min(torch.finfo(p.dtype).tiny)).clamp(0,1)
    r=torch.zeros_like(p).scatter(-1,ids,share)
    return w+strength*(r-w)

def swap_split(p,z,shadow,w,positive,strength=.5,scramble=None):
    """Move conditional stratum mass only across a genuine rank inversion.
    Select the most transferable inverted pair at current posterior among top 8
    base atoms. For the control, orient by fixed token IDs and cap the
    transferred mass equally in both directions. No top-p support expansion.
    """
    vals,ids=p.topk(min(8,p.shape[1]),dim=-1)
    a=z.gather(1,ids).double()
    b=shadow.gather(1,ids).double()
    i,j=vals[:,:,None],vals[:,None,:]
    ok=((a[:,:,None]<a[:,None,:])&(b[:,:,None]>b[:,None,:])&(i>0)&(j>0))
    cap=torch.minimum(w,1-w).unsqueeze(-1)*torch.minimum(i,j)
    best,index=(cap*ok).flatten(1).max(-1,keepdim=True)
    n=vals.shape[1]
    hi=ids.gather(1,index//n)
    lo=ids.gather(1,index%n)
    mass=strength*best
    if scramble is not None:
        # Fixed random ordering on token IDs in this step. Same rule on both arms.
        mass=mass*torch.where(scramble.gather(1,hi)>scramble.gather(1,lo),1.,-1.)
    r=w.expand_as(p).clone()
    tiny=torch.finfo(p.dtype).tiny
    r.scatter_add_(1,hi,mass/p.gather(1,hi).clamp_min(tiny))
    r.scatter_add_(1,lo,-mass/p.gather(1,lo).clamp_min(tiny))
    denom=torch.where(positive,w,1-w)
    law=p*torch.where(positive,r,1-r)/torch.where(denom>0,denom,torch.ones_like(denom))
    return law,r,best>0

def draw(p,u):
    mass,ids=p.sort(-1,descending=True)
    cdf=mass.cumsum(-1)
    cdf=cdf/cdf[:,-1:]
    j=torch.searchsorted(cdf,u.reshape(-1,1).contiguous(),right=True)
    return ids.gather(-1,j.clamp(max=p.shape[1]-1)).squeeze(-1)

def transition(p,score,w,positive,strength=1.):
    """p is the conditional BASE law at this history; positive = [B,1] bool."""
    r=mass_split(p,score,w,strength)
    denom=torch.where(positive,w,1-w)
    # Impossible states are never sampled. Never clamp a reachable w to 1/2.
    k=torch.where(positive,r,1-r)
    law=p*k/torch.where(denom>0,denom,torch.ones_like(denom))
    return law,r

class Decoder:
    """Supports one fixed temperature or a mixture of two *whole trajectory* laws.
    The probe returns a [batch,vocab] logit array without mutating the real history.
    Modes: iid, quant, confidence, shuffled. No gold labels. After probes, revert
    to the base conditional, still updating the mixture-temperature posterior.
    """
    def __init__(self,arms,temperatures=(.6,.6),mode='quant',top_p=.95,top_k=0,
                 strength=.5,window=128,limit=4,max_probes=16,threshold=.75,perm_seed=24271):
        if mode not in ('iid','quant','confidence','shuffled','swap','swap_random'):raise ValueError(mode)
        if len(temperatures)!=2 or min(temperatures)<=0:raise ValueError('two base temperatures required')
        if not all(i in (-1,1) for i in arms):raise ValueError('arms should be -1 or 1')
        if not 0<=strength<=1:raise ValueError("strength")
        self.arms=arms;self.temps=temperatures;self.mode=mode
        self.p=top_p;self.k=top_k;self.strength=strength;self.window=window
        self.limit=limit;self.max_probes=max_probes;self.threshold=threshold
        self.perm_seed=perm_seed;self.step=0;self.w=None;self.diag=[]
    def _init(self,z):
        if z.shape[0]!=len(self.arms):raise ValueError('arm count')
        self.pos=(torch.as_tensor(self.arms,device=z.device)[:,None]>0)
        self.w=torch.full_like(self.pos,.5,dtype=torch.float64)
        self.beta=self.w.clone()
        self.triggers=torch.zeros_like(self.pos,dtype=torch.long)
        self.probes=torch.zeros_like(self.triggers)
    def select(self,index):
        if self.w is None:return
        for attr in ('w','pos','beta','triggers','probes'):
            a=getattr(self,attr)
            setattr(self,attr,a.index_select(0,index.to(a.device)))
    @torch.inference_mode()
    def sample(self,logits,u,probe=None):
        if self.w is None:self._init(logits)
        if self.w.size(0)!=logits.size(0):raise ValueError('call select when compacting rows')
        ta,tb=self.temps
        a=distribution(logits,ta,self.p,self.k)
        if ta==tb:
            base=a
        else:
            b=distribution(logits,tb,self.p,self.k)
            base=self.beta*a+(1-self.beta)*b
        law=base
        if self.mode!='iid' and self.step<self.window:
            can=(self.triggers<self.limit)&(self.probes<self.max_probes)&(base.amax(-1,keepdim=True)<=self.threshold)&(self.w>0)&(self.w<1)
            if bool(can.any()):
                # This reference probes the full active batch if any lane is eligible.
                # It uses the actual probe result only on eligible rows.
                if probe is None: raise ValueError('supply read-only alternative logits')
                za=probe().to(logits.device).double()
                self.probes+=can.long()
                shift=(za-logits.double())
                h=shift-(shift*base).sum(-1,keepdim=True)
                h=h.masked_fill(base<=0,-torch.inf)
                use=can & ((h.amax(-1,keepdim=True)-h.masked_fill(base<=0,torch.inf).amin(-1,keepdim=True))>1e-8)
                if self.mode=='confidence':
                    score=logits.double()
                elif self.mode=='shuffled':
                    # Same set of supported tokens, shared fixed ordering by token ID.
                    gen=torch.Generator(device='cpu').manual_seed(self.perm_seed+self.step)
                    score=torch.rand((1,h.shape[1]),generator=gen,dtype=torch.float64).to(h.device).expand_as(h)
                else:
                    score=h
                if self.mode in ('swap','swap_random'):
                    scr=None
                    if self.mode=='swap_random':
                        gen=torch.Generator(device='cpu').manual_seed(self.perm_seed+self.step)
                        scr=torch.rand((1,h.shape[1]),generator=gen,dtype=torch.float64).to(h.device).expand_as(h)
                    new,r,inv=swap_split(base,logits,za,self.w,self.pos,self.strength,scr)
                    use=can&inv
                else:
                    new,r=transition(base,score,self.w,self.pos,self.strength)
                law=torch.where(use,new,base)
                self.triggers+=use.long()
                self.diag.append(dict(step=self.step,applied=int(use.sum()),
                    balance_error=float(abs((base*r).sum(-1,keepdim=True)-self.w).max()),
                    max_law_error=float(abs(law.sum(-1)-1).max()),
                    local_reranks=int((use.squeeze(1)&(logits.argmax(-1)!=za.argmax(-1))).sum())))
                if self.diag[-1]['max_law_error']>1e-7:raise RuntimeError('posterior drift')
                tok=draw(law,u)
                self.w=torch.where(use,r.gather(-1,tok[:,None]),self.w)
            else:tok=draw(base,u)
        else:tok=draw(base,u)
        if ta!=tb:
            self.beta=(self.beta*a.gather(-1,tok[:,None])/base.gather(-1,tok[:,None])).clamp(0,1)
        self.step+=1
        return tok
