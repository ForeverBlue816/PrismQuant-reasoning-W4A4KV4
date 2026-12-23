"""Isolated mock dev-64 selections. No project labels or weights are accessed."""
import tempfile, subprocess, sys, gzip, json, hashlib, os
from pathlib import Path
def write(path,val):
    p=Path(path)
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(val))
def mock(q,world,bad=False):
    run=f"dp_m1_g{world}_q{q}_01"
    root=Path("runs/dar/mx_scale")/run
    ds=[dict(idx=i,problem=f"mock {i}",answer=str(i)) for i in range(64)]
    dev=Path("data/dar/mx_scale/m1_dev64.jsonl")
    dev.parent.mkdir(parents=True)
    dev.write_text("".join(json.dumps(r)+"\n" for r in ds))
    write("configs/dar/mx_scale_pool_m1.json",dict(dev_sha256=hashlib.sha256(dev.read_bytes()).hexdigest(),train_sha256="x"))
    write(root/"config.json",dict(pool_sha256="x"))
    label=lambda count:f"b{count//q:03d}"
    def score(count,n):
        d=root/"dev"/f"q{count}"
        c="mxwa_mx0"
        if count!="mx0":
            b=label(count)
            c="mxwa_"+run+"_"+b
            w=root/(b+".test")
            w.write_text("mock")
            sha=hashlib.sha256(w.read_bytes()).hexdigest()
            write(root/"snapshots"/(b+".json"),dict(sha256="s"))
            write(root/("export_"+b)/"export.valid",dict(snapshot_sha256="s",sha256=sha,export=run+"_"+b))
            write("runs/quantize/m1_"+c+".json",dict(sha256=sha,file=str(w)))
        write(d/"meta.json",dict(args=dict(quant_config=c,model="m1",seed=0,max_new_tokens=8192,checkpoint="c0"),
                                  sampling=dict(temperature=.6,top_k=0,top_p=.95)))
        write(d/"summary.json",dict(complete=True))
        with gzip.open(d/"graded_traces.jsonl.gz","wt") as f:
            for r in ds:
                f.write(json.dumps(dict(r,pred=r["answer"],correct=r["idx"]<n,hit_max_new_tokens=False,n_tokens=1000))+"\n")
    def go():
        return subprocess.check_output([sys.executable,str(HERE/"select_dp.py"),"--run",run,"--questions",str(q)],text=True)
    score("mx0",40)
    score(64,39)
    score(256,32 if bad else 38)
    score(512,33 if bad else 40)
    write(root/("stage_"+label(512)+".DONE"),{})
    if not bad:
        assert go().strip()=="GO_SECOND_HALF" and not (root/"LOCKED.json").exists()
        score(768,42)
        score(1024,42)
        write(root/("stage_"+label(1024)+".DONE"),{})
    lock=json.loads(go())
    assert lock["questions"]==(64 if bad else 768) and lock["stopped_halfway"]==bad
    assert lock==json.loads(go())
if __name__=="__main__":
    HERE=Path(__file__).resolve().parent
    origin=Path.cwd()
    for q,world in ((4,4),(16,4),(16,8),(32,8)):
        for bad in (True,False):
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    os.chdir(tmp)
                    mock(q,world,bad)
                finally:
                    os.chdir(origin)
    print("PASS: 8 synthetic early-stop / complete / tie-break / lock cases")
