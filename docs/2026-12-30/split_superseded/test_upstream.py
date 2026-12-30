import sys
from pathlib import Path
if len(sys.argv)>1: sys.path.insert(0,str(Path(sys.argv[1]).resolve() / "scripts"))
import torch, json
import rq_common as rq
from types import SimpleNamespace as NS
from tests import MLP
from probe import adapter
import torch.nn as nn
class Cache:
    def batch_select_indices(self,i):pass
class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens=nn.Embedding(15,8)
        self.layers=nn.ModuleList([nn.Module()])
        self.layers[0].mlp=MLP()
        self.norm=nn.LayerNorm(8)
    def forward(self,input_ids,attention_mask,position_ids,past_key_values,use_cache):
        h=self.embed_tokens(input_ids)
        return NS(last_hidden_state=self.norm(h+self.layers[0].mlp(h)),past_key_values=past_key_values)
rq._new_cache=Cache
model=NS(model=Base(),lm_head=nn.Linear(8,15))
tok=NS(pad_token_id=0)
rows=[[1,2],[3],[2,1,3],[1,2,5]]
def trial(mode,sign,temps):
    done={}
    with adapter(rq,model,mode,sign,temps,.95,0,dict(threshold=1.,window=12)) as logs:
        rq.generate_batch(model,tok,rows,[(123,k) for k in range(4)],max_new_tokens=22,temperature=temps[0],
          top_p=.95,top_k=0,stop={1,2},on_done=lambda k,seq,hit:done.update({k:(seq,hit)}))
    assert len(done)==4 and not hasattr(rq,'_temp')
    for event in logs:
        assert max([s['balance_error'] for s in event['events']]+[0])<1e-7
    return done
k=0
for mode in ['swap','swap_random','quant','iid','confidence','shuffled']:
    for sign in [1,-1]:
        for t in [(.6,.6),(.6,.85)]:
            a=trial(mode,sign,t);b=trial(mode,sign,t)
            assert a==b
            k+=1
print('Upstream rq_common.generate_batch at 3839a4f + synthetic PyTorch model: %d deterministic paired rerun checks passed.'%k)
