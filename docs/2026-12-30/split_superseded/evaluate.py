"""Read four independent, *completed*, graded traces in the upstream schema.
Use -a baseline1 baseline2 -b candidate1 candidate2. Natural finishes only;
equal-time ties use their expected score under unbiased random tie-breaking.
"""
from pathlib import Path
import argparse,json,gzip
import numpy as np

def read(p):
    with (gzip.open if str(p).endswith('.gz') else open)(p,'rt') as f:
        out={}
        for row in map(json.loads,f):
            i=row['idx']
            if i in out or not isinstance(row['correct'],bool) or not isinstance(row['hit_max_new_tokens'],bool):
                raise ValueError('duplicate idx or non-bool label')
            out[i]=(row['n_tokens'],row['correct'],row['hit_max_new_tokens'],row['seed'],row['problem'])
    return out

def pair(a,b,ids,budget):
    vals=[]
    for i in ids:
        t,y,c,seed,_=a[i];u,z,f,seed2,_=b[i]
        if seed==seed2:raise ValueError('within-pair token RNG streams must be independent')
        if (c and t<budget) or (f and u<budget):raise ValueError('trajectory cap too short')
        done1=t<=budget and not c
        done2=u<=budget and not f
        a1=float(done1 and y); b1=float(done2 and z)
        l=t if done1 else budget+1; r=u if done2 else budget+1
        first=a1 if l<r else b1 if r<l else (a1+b1)*.5
        vals.append([max(a1,b1),first,(a1+b1)/2,min(l,r,budget),min(t,budget)+min(u,budget),max(a1,b1)-first])
    return np.asarray(vals)

def compare(files,budget):
    a,b,c,d=[read(p) for p in files]
    ids=sorted(a)
    if not ids or any(set(q)!=set(ids) for q in (b,c,d)):raise ValueError('different or empty question sets')
    if any(len({q[i][-1] for q in (a,b,c,d)})>1 for i in ids):raise ValueError('prompt mismatch')
    base=pair(a,b,ids,budget);test=pair(c,d,ids,budget)
    diff=test-base
    rng=np.random.default_rng(20261230)
    quant=np.quantile(np.vstack([diff[rng.integers(0,len(ids),size=(200,len(ids)))].mean(1)
                      for _ in range(100)]),[.025,.975],axis=0)
    names=['pass2_pp','first_finish_pp','mean_single_pp','first_rounds','full_pair_tokens','pass_minus_first_pp']
    out={'questions':len(ids),'budget_per_arm':budget}
    for j,tag in enumerate(names):
        scale=100 if tag.endswith('_pp') else 1
        out[tag]=dict(base=scale*base[:,j].mean(),test=scale*test[:,j].mean(),delta=scale*diff[:,j].mean(),
                      ci95=(scale*quant[:,j]).tolist())
    return out
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('-a',nargs=2,type=Path,required=True)
    parser.add_argument('-b',nargs=2,type=Path,required=True)
    parser.add_argument('--budget',type=int,default=16384)
    c=parser.parse_args()
    print(json.dumps(compare(c.a+c.b,c.budget),indent=2))
