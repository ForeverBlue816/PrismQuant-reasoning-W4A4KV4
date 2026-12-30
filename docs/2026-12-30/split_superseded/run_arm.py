"""Run one arm of a pilot on the cluster with the upstream research runtime.
Input: already disjoint JSONL items with unique nonnegative idx, problem, answer.
One new output directory per run, no editing the host repository required.
"""
import argparse,sys,json,hashlib
from pathlib import Path
from probe import adapter

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--items',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',choices=['m1','m2'],default='m1')
    p.add_argument('--tag',default='c0')
    p.add_argument('--mode',choices=['iid','quant','confidence','shuffled','swap','swap_random'],required=True)
    p.add_argument('--arm',type=int,choices=[-1,1],required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--temps',type=float,nargs=2,default=(.6,.6))
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--cap',type=int,default=16384)
    p.add_argument('--window',type=int,default=128)
    p.add_argument('--strength',type=float,default=.5)
    a=p.parse_args()
    sys.path.insert(0,str(a.repo.resolve()/'scripts'))
    import rq_common as rq, pq_pipeline as pq
    from transformers import AutoTokenizer
    items=[json.loads(x) for x in a.items.read_text().splitlines() if x.strip()]
    assert items and len(set(x['idx'] for x in items))==len(items)
    assert all(isinstance(x['idx'],int) and x['idx']>=0 and 'problem' in x and 'answer' in x for x in items)
    a.out.mkdir(parents=True,exist_ok=True)
    cfg={k:v for k,v in vars(a).items() if k not in ('repo','items','out')}
    cfg['items_hash']=hashlib.sha256(a.items.read_bytes()).hexdigest()
    conf=a.out/'config.json'
    blob=json.dumps(cfg,sort_keys=True)
    if conf.exists() and conf.read_text()!=blob: raise RuntimeError("different config, use a new directory")
    if not conf.exists() and list(a.out.glob("traces*.jsonl")): raise RuntimeError('untracked traces')
    conf.write_text(blob)
    c=rq.MODELS[a.model]
    tok=AutoTokenizer.from_pretrained(rq.snapshot_path(c['id']),local_files_only=True)
    net,hooks,meta=pq.load_runtime(a.model,a.tag)
    net._rq_hooks=hooks
    s=c['sampling']
    with adapter(rq,net,a.mode,a.arm,a.temps,s['top_p'],s['top_k'],
                 dict(strength=a.strength,window=a.window)) as events:
        rq.run_generation(net,tok,items,a.out/'traces.jsonl',seed=a.seed,batch_size=a.batch,
                          max_new_tokens=a.cap,temperature=a.temps[0],top_k=s['top_k'],top_p=s['top_p'],
                          extra={'mode':a.mode,'arm':a.arm,'temps':a.temps})
    with (a.out/'diagnostics.jsonl').open('a') as f:
        f.write(json.dumps(dict(events=events,model=meta),default=str)+'\n')
if __name__=='__main__':main()
