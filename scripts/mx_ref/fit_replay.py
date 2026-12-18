"""Choose one MXFP4 policy per layer from measurements AFTER real A4.
Inputs and loss are specified in README.md. No model training or GPU calls.
"""
import argparse
import json
import numpy as np

def catalog():
    # Same 10 candidates for both selection methods. One policy specifies
    # four 32-element blocks for each of the two KV heads of a 128-d layer.
    rng=np.random.default_rng(901)
    return np.concatenate([np.zeros((1,2,4),dtype=int),np.ones((1,2,4),dtype=int),
                           rng.integers(2,33,size=(8,2,4))])

def group(q,x):
    ids,inv,counts=np.unique(q,return_inverse=True,return_counts=True)
    out=np.zeros((len(ids),x.shape[1]))
    np.add.at(out,inv.reshape(-1),x)
    return ids,out/counts[:,None]

def read(data,allowed=None):
    q=np.asarray(data["qid"])
    if q.ndim!=1 or not q.size or q.dtype.kind not in "iuUS":
        raise ValueError("Use nonempty 1-D integer or string question IDs")
    q=q.astype(str)
    m,l,m0,l0=[np.asarray(data[k],dtype=float) for k in ("m","lm","m_ref","lm_ref")]
    k=len(catalog())
    if allowed is not None and "policy_ids" in data:
        classes=np.asarray(data["policy_ids"])
        if classes.ndim!=1 or classes.dtype.kind not in "iu" or len(classes)!=len(set(classes.tolist())) or set(classes.tolist())!=set(allowed):
            raise ValueError("Supply exactly the unique frozen indices when scoring a subset")
        k=len(classes)
    if m.shape!=(len(q),k) or l.shape!=m.shape or m0.shape!=q.shape or l0.shape!=q.shape:
        raise ValueError("Expected aligned m/lm [events,policies], m_ref/lm_ref [events]")
    if not all(np.isfinite(x).all() for x in (m,l,m0,l0)):
        raise ValueError("Non-finite measurements")
    ids,task=group(q,(m-m0[:,None])**2)
    _,lm=group(q,(l-l0[:,None])**2)
    if allowed is not None and "policy_ids" in data:
        expanded=np.full((len(ids),len(catalog())),np.nan)
        expanded[:,classes]=task
        task=expanded
    return ids,task,lm

def fit(data):
    ids,task,lm=read(data)
    choices=dict(RNE=0,DC=1,random=2,task=int(task.mean(0).argmin()),LM=int(lm.mean(0).argmin()))
    return dict(train_ids=ids.tolist(),catalog=catalog().tolist(),index=choices,
                task_train_mse=task.mean(0).tolist(),lm_train_mse=lm.mean(0).tolist())

def score(frozen,data):
    if frozen['catalog']!=catalog().tolist(): raise ValueError('Catalog changed')
    ids,task,lm=read(data,frozen['index'].values())
    if set(frozen['train_ids']) & set(ids.tolist()): raise ValueError('Train/test overlap')
    rng=np.random.default_rng(20261218)
    indices=frozen['index']
    out=dict(n_questions=len(ids),index=indices,margin_mse={},task_minus_control={})
    for label,j in indices.items():
        out['margin_mse'][label]=float(task[:,j].mean())
        if label=='task': continue
        d=task[:,indices['task']]-task[:,j]
        means=rng.choice(d,(20000,len(ids)),replace=True).mean(1)
        out['task_minus_control'][label]=[float(d.mean()),*np.quantile(means,[.025,.975]).tolist()]
    return out

def selftest():
    r=np.random.default_rng(413)
    def make(start):
        m,l=r.normal(size=(2,16,10))
        m[:,3]=0
        l[:,4]=0
        return dict(qid=np.arange(16)//2+start,m=m,lm=l,m_ref=np.zeros(16),lm_ref=np.zeros(16))
    a=make(0)
    fit_a=fit(a)
    assert fit_a['index']['task']==3 and fit_a['index']['LM']==4
    assert score(fit_a,make(10))['margin_mse']['task']==0
    b=make(12)
    keep=np.array([4,2,1,0,3])
    assert score(fit_a,b)==score(fit_a,dict(b,m=b["m"][:,keep],lm=b["lm"][:,keep],policy_ids=keep))
    try: score(fit_a,a)
    except ValueError as e: assert 'overlap' in str(e)
    else: raise AssertionError("overlap not caught")
    print("PASS synthetic selection, held-out scoring, and question split")

if __name__=='__main__':
    p=argparse.ArgumentParser()
    group_cli=p.add_mutually_exclusive_group(required=True)
    group_cli.add_argument('--fit')
    group_cli.add_argument('--score')
    group_cli.add_argument('--catalog',action='store_true')
    group_cli.add_argument('--selftest',action='store_true')
    p.add_argument('--frozen')
    a=p.parse_args()
    if a.selftest: selftest()
    elif a.catalog: print(json.dumps(catalog().tolist()))
    elif a.fit:
        with np.load(a.fit,allow_pickle=False) as data: print(json.dumps(fit(data),indent=2))
    else:
        if not a.frozen: p.error('Pass --frozen policy.json')
        with open(a.frozen) as f, np.load(a.score,allow_pickle=False) as data:
            print(json.dumps(score(json.load(f),data),indent=2))
