"""Dev-64 monitoring and one-time model selection for the separate DP run. No formal labels are read."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import os
import re

def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def write_once(path, data):
    tmp=path.with_suffix(f".tmp-{os.getpid()}")
    try:
        with open(tmp,"x") as out:
            json.dump(data,out,indent=2,sort_keys=True)
            out.flush()
            os.fsync(out.fileno())
        try:
            os.link(tmp,path)
        except FileExistsError:
            check(read(path)==data, "Existing decision differs")
    finally:
        tmp.unlink(missing_ok=True)

def scores(path, expected, config):
    meta=read(path/"meta.json")
    a=meta["args"]
    check(a["quant_config"]==config and a["model"]=="m1" and a["checkpoint"]=="c0" and
          a["max_new_tokens"]==8192 and a["seed"]==0 and
          meta["sampling"]=={"temperature":.6,"top_p":.95,"top_k":0},"Wrong dev setup")
    check(read(path/"summary.json")["complete"],"Incomplete dev scores")
    with gzip.open(path/"graded_traces.jsonl.gz","rt") as f:
        rows=list(map(json.loads,f))
    check(len(rows)==64 and {r["idx"] for r in rows}==set(expected), "Dev IDs")
    counts=[0,0,0]
    for r in rows:
        gold=expected[r["idx"]]
        check(r["problem"]==gold["problem"] and str(r["answer"])==str(gold["answer"]),"Wrong dev input")
        pred=r["pred"]
        if (r["correct"] and not r["hit_max_new_tokens"] and isinstance(pred,str) and
            re.fullmatch("[0-9]+",pred.strip()) and int(pred)==int(gold["answer"])):
            for i,b in enumerate((2048,4096,8192)):
                counts[i]+=int(r["n_tokens"]<=b)
    return {"correct":counts[-1],"counts":counts,"area":100*(counts[0]+2*counts[1]+counts[2])/256}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",required=True)
    p.add_argument("--questions",type=int,required=True)
    a=p.parse_args()
    run=a.run
    check(re.fullmatch("dp_m1_g[48]_q"+str(a.questions)+"_01",run),"Invalid DP run name")
    root=Path("runs/dar/mx_scale")/run
    check(not (root/"FAULT").exists(),"Open fault")
    if (root/"LOCKED.json").exists():
        print((root/"LOCKED.json").read_text())
        return
    dev=Path("data/dar/mx_scale/m1_dev64.jsonl")
    record=read("configs/dar/mx_scale_pool_m1.json")
    check(digest(dev)==record["dev_sha256"],"Frozen dev set changed")
    check(read(root/"config.json")["pool_sha256"]==record["train_sha256"],"Frozen train set changed")
    expected={r["idx"]:r for r in map(json.loads,dev.read_text().splitlines())}
    check(len(expected)==64,"Wrong dev set size")
    label=lambda q:f"b{q//a.questions:03d}"
    check((root/("stage_"+label(512)+".DONE")).exists(),"Halfway stage not ready")
    base=scores(root/"dev/qmx0",expected,"mxwa_mx0")
    def assess(q):
        b=label(q)
        config="mxwa_"+run+"_"+b
        valid=read(root/("export_"+b)/"export.valid")
        check(valid["snapshot_sha256"]==read(root/"snapshots"/(b+".json"))["sha256"],"Wrong snapshot")
        rec=read("runs/quantize/m1_"+config+".json")
        check(valid["sha256"]==rec["sha256"] and valid["export"]==run+"_"+b,"Wrong export")
        values=scores(root/"dev"/f"q{q}",expected,config)
        return dict(values,questions=q,step=b,quant_config=config,sha256=rec["sha256"],file=rec["file"])
    records=[assess(q) for q in (64,256,512)]
    stop=all(r["correct"]<=base["correct"]-6 and r["area"]<base["area"] for r in records[1:])
    if not stop:
        write_once(root/"GO_SECOND_HALF.json",dict(baseline=base,candidates=records))
        if not (root/("stage_"+label(1024)+".DONE")).exists():
            print("GO_SECOND_HALF")
            return
        records.extend(assess(q) for q in (768,1024))
    else:
        check(not (root/"GO_SECOND_HALF.json").exists(),"Inconsistent prior decision")
    winner=min(records,key=lambda r:(-r["correct"],-r["area"],r["questions"]))
    check(digest(winner["file"])==winner["sha256"],"Bad winning weights")
    lock=dict(winner,baseline=base,candidates=records,stopped_halfway=stop)
    write_once(root/"LOCKED.json",lock)
    print(json.dumps(lock,indent=2))

if __name__=="__main__":
    main()
