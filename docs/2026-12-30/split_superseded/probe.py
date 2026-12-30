"""Adapter for the research runtime at 3839a4f, single-process/single-thread.
Install AFTER C0 quantizer hooks. The probe only replays the last MLP and head.
It never advances a cache. Keep the center model's original activations.
"""
from contextlib import contextmanager
import torch
from split import Decoder

class LastMLP:
    def __init__(self,model):
        self.model=model
        self.mlp=model.model.layers[-1].mlp
        self.norm=model.model.norm
        self.handles=[]
        self.busy=False
        self.enabled=True
    def _capture(self,mod,args,out):
        if self.enabled and not self.busy:
            self.x=args[0][:,-1:,:].detach().clone()
            self.y=out[:,-1:,:].detach().clone()
    def _capture_h(self,mod,args):
        if self.enabled and not self.busy:
            self.h=args[0][:,-1:,:].detach().clone()
    def __enter__(self):
        self.handles.append(self.mlp.register_forward_hook(self._capture))
        self.handles.append(self.norm.register_forward_pre_hook(self._capture_h))
        return self
    def __exit__(self,*_):
        for h in self.handles: h.remove()
        self.handles=[]
    @torch.inference_mode()
    def __call__(self,bypass=True):
        self.busy=True
        handles=[]
        # Qwen MLP's shared input is already in R1 coordinates. Pre-hooks added
        # last replace only the post-A4 data seen by these two linear layers.
        def raw(m,args):
            if args[0].shape!=self.x.shape: raise RuntimeError("unexpected MLP layout")
            return (self.x.to(args[0]),)+tuple(args[1:])
        try:
            if bypass:
                for mod in (self.mlp.gate_proj,self.mlp.up_proj):
                    handles.append(mod.register_forward_pre_hook(raw))
            y2=self.mlp(self.x)
            h2=self.h+(y2-self.y).to(self.h)
            last=self.norm(h2)[:,-1,:]
            head=self.model.lm_head
            return head(last.to(head.weight.device)).float()
        finally:
            for h in handles: h.remove()
            self.busy=False

@contextmanager
def adapter(rq,model,mode,sign,temps,top_p,top_k,options=None):
    """Temporarily use the same research generate_batch, streams and compaction.
    sign is +1 or -1 for this run. Run each arm with a separate token RNG seed.
    Baseline ordinary IID with equal temperatures delegates to original sampling.
    """
    from functools import wraps
    gen,select,base=rq.generate_batch,rq._select_side,rq._sample
    info=[]
    if mode=='iid' and temps[0]==temps[1]:
        yield info
        return
    with LastMLP(model) as shadow:
        active=None
        @wraps(gen)
        def batch(*args,**kwargs):
            nonlocal active
            prompts=args[2] if len(args)>=3 else kwargs['prompts']
            active=Decoder([sign]*len(prompts),temps,mode,top_p,top_k,**(options or {}))
            shadow.enabled=mode!='iid'
            out=gen(*args,**kwargs)
            info.append(dict(n=len(prompts),steps=active.step,events=active.diag))
            return out
        def compact(net,index):
            select(net,index)
            active.select(index)
        def sample(logits,uniforms,temperature,top_p,top_k):
            if active.step>=active.window and temps[0]==temps[1]:
                shadow.enabled=False
                active.step+=1
                return base(logits,uniforms,temps[0],top_p,top_k)
            tok=active.sample(logits,uniforms,probe=shadow)
            if active.step>=active.window: shadow.enabled=False
            return tok
        try:
            rq.generate_batch,rq._select_side,rq._sample=batch,compact,sample
            yield info
        finally:
            rq.generate_batch,rq._select_side,rq._sample=gen,select,base
