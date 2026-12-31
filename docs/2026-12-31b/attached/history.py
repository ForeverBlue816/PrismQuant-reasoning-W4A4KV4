"""Compare extension of a previously seen 4-token suffix. Requires Python 3 and NumPy.
python history.py bf16.jsonl c0.jsonl --output matched.json
Each UTF-8 JSONL record must have idx, correct, ids (list of generated token IDs, NO prompt), think_len (number before closing think marker; full length if absent).
Use the same tokenizer ID dictionary across files. Prefer native generated IDs.
"""
import argparse,json,gzip
from pathlib import Path
import numpy as np

def load(path):
    openf=gzip.open if str(path).endswith('.gz') else open
    rows={}
    with openf(path,'rt',encoding='utf8') as fh:
        for line in fh:
            x=json.loads(line)
            assert x['idx'] not in rows
            assert 0<=x['think_len']<=len(x['ids'])
            rows[x['idx']]=x
    return rows

def outcomes(y):
    # positions i,j are before the candidate continuation. j<=i-7.
    y=tuple(y)
    last={}
    tables=[{},{}]
    for i in range(11,len(y)):
        last[y[i-11:i-7]]=i-7
        ctx=y[i-4:i]
        j=last.get(ctx)
        if j is None:continue
        lag=i-j
        band=0 if lag<128 else (1 if lag<1024 else 2)
        key=(band,ctx,y[j])
        hit=int(y[i]==y[j])
        for tbl in tables:
            s=tbl.setdefault(key,[0,0])
            s[0]+=1
            s[1]+=hit
            if j>=5 and y[i-5]==y[j-5]:break
    return tables

def pair(x,y):
    n=min(x['think_len'],y['think_len'])
    a,b=outcomes(x['ids'][:n]),outcomes(y['ids'][:n])
    result=np.zeros((2,3,3))
    for i in range(2):
        for key in a[i].keys()&b[i].keys():
            na,ca=a[i][key]
            nb,cb=b[i][key]
            result[i,key[0]]+=[1,ca/na,cb/nb]
    return result

def report(pairs,seed=999):
    def difference(z):
        with np.errstate(divide='ignore',invalid='ignore'):
            return 100*(z[...,2]-z[...,1])/z[...,0]
    ret={}
    for t,tag in enumerate(['all','exclude_left_extension']):
        y=pairs[:,t]
        rng=np.random.default_rng(seed)
        estimates=[]
        for _ in range(50):
            v=y[rng.integers(len(y),size=(100,len(y)))].sum(1)
            estimates.append(difference(v))
        total=y.sum(0)
        ci=np.nanquantile(np.concatenate(estimates),[.025,.975],axis=0)
        ret[tag]={'questions':len(y),'shared_keys':total[:,0].tolist(),'delta_pp':difference(total).tolist(),'ci95':ci.tolist()}
    return ret

def run(b,q):
    assert b.keys()==q.keys()
    rows=[]; both=[]
    for i in sorted(b):
        if 'problem' in b[i] and 'problem' in q[i]:
            assert b[i]['problem']==q[i]['problem']
        rows.append(pair(b[i],q[i]))
        both.append(bool(b[i]['correct'] and q[i]['correct']))
    rows=np.array(rows)
    return {'bands':['7-127','128-1023','1024+'],'all':report(rows),
            'both_correct':report(rows[both]) if any(both) else None}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bf16'); p.add_argument('c0'); p.add_argument('--output',required=True)
    args=p.parse_args()
    result=run(load(args.bf16),load(args.c0))
    def clean(x):
        if isinstance(x,dict):return {k:clean(v)for k,v in x.items()}
        if isinstance(x,list):return [clean(v) for v in x]
        if isinstance(x,float) and not np.isfinite(x):return None
        return x
    Path(args.output).write_text(json.dumps(clean(result),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
