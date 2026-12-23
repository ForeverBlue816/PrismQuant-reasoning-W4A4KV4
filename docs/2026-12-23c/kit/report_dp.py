"""From the project root. Export a locked-model vs MX0 and BF16 report, no raw problems or answers."""
import argparse, gzip, json
from pathlib import Path
import numpy as np
from select_dp import read, digest, check, write_once

def load(path, n, kind, cfg):
    msgs=sorted(path.glob("meta*.json"))
    check(msgs, f"Missing evaluation meta: {path}")
    for meta in map(read,msgs):
        a=meta["args"]
        check(a["model"]=="m1" and a["seed"]==0 and a["max_new_tokens"]==32768 and
              meta["sampling"]==dict(temperature=.6,top_p=.95,top_k=0), f"Wrong settings: {path}")
        if kind=="BF16":
            check(a["backend"]=="bf16",f"Not BF16: {path}")
        else:
            check(a["backend"]=="prismquant" and a["checkpoint"]=="c0" and a["quant_config"]==cfg,
                  f"Wrong quantized model: {path}")
    summ=read(path/"summary.json")
    check(summ["complete"] and summ["n"]==n, f"Wrong count: {path}")
    with gzip.open(path/"graded_traces.jsonl.gz","rt") as f:
        rows=sorted(map(json.loads,f),key=lambda x:x["idx"])
    check(len(rows)==len({x["idx"] for x in rows})==n, "Missing or duplicated items")
    check(all(x["seed"]==0 and 0<x["n_tokens"]<=32768 for x in rows),"Wrong generations")
    keys=[(x["idx"],x["problem"],str(x["answer"])) for x in rows]
    y=np.array([x["correct"] for x in rows],dtype=np.int64)
    lens=np.array([x["n_tokens"] for x in rows])
    cap=np.array([x["hit_max_new_tokens"] for x in rows],dtype=bool)
    check(int(y.sum())==summ["correct"],"Wrong correct count")
    counts=[int(((lens<=b)&(y==1)&~cap).sum()) for b in (8192,16384,32768)]
    return keys,y,lens,dict(n=n,correct=int(y.sum()),accuracy_pct=100*float(y.mean()),
         completed_correct_by_8k_16k_32k=counts,mean_tokens=float(lens.mean()),
         median_tokens=float(np.median(lens)),cap_pct=100*float(cap.mean()))

def paired(delta,ind):
    lo,hi=np.quantile(delta[ind].mean(axis=1),[.025,.975])
    return dict(mean=float(delta.mean()),ci95=[float(lo),float(hi)])

def run(root,ds,bf,mx):
    lock=read(root/"LOCKED.json")
    check(digest(lock["file"])==lock["sha256"],"Changed deployed model")
    n={"aime120":120,"math500":500,"dev32":32}[ds]
    items,y,t,m=load(root/"final"/ds,n,"RL",lock["quant_config"])
    out=dict(dataset=ds,quant_config=lock["quant_config"],sha256=lock["sha256"],
          RL=m,paired_bootstrap={"resamples":10000,"seed":42,"unit":"problem","direction":"RL - baseline"})
    ind=np.random.default_rng(42).integers(n,size=(10000,n),dtype=np.int32)
    for name,base,config in (("BF16",bf,None),("MX0",mx,"mxwa_mx0")):
        ids,b,l,metrics=load(base,n,name,config)
        check(items==ids,"Unmatched problems or gold answers")
        out[name]=metrics
        out["vs_"+name]=dict(accuracy_pp=paired((y-b)*100,ind),tokens=paired(t-l,ind),
                   wins=int((y>b).sum()),losses=int((y<b).sum()))
    write_once(root/"final"/ds/"comparison.json",out)
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for field in ("root","bf16","mx0"):
        p.add_argument("--"+field,required=True,type=Path)
    p.add_argument("--set",required=True,choices=("dev32","aime120","math500"))
    a=p.parse_args()
    print(json.dumps(run(a.root,a.set,a.bf16,a.mx0),indent=2))
