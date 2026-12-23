import tempfile, json, gzip
from pathlib import Path
from report_dp import run, digest
def write(file,data):
    file.write_text(json.dumps(data))
def create(path,kind,q,n,offset=0):
    path.mkdir(parents=True,exist_ok=True)
    write(path/"meta.json",dict(args=dict(backend=kind,checkpoint="c0",quant_config=q,
          max_new_tokens=32768,seed=0,model="m1"),sampling=dict(temperature=.6,top_p=.95,top_k=0)))
    write(path/"summary.json",dict(n=n,correct=n//2,complete=True))
    with gzip.open(path/"graded_traces.jsonl.gz","wt") as f:
        for k in range(n):
            print(json.dumps(dict(idx=k,problem=str(k+offset),answer="0",correct=k%2==1,
                  n_tokens=100+k,seed=0,hit_max_new_tokens=False)),file=f)
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    w=root/"dummy"
    w.write_text("test only")
    write(root/"LOCKED.json",dict(quant_config="mxwa_test",sha256=digest(w),file=str(w)))
    for s,n in (("aime120",120),("math500",500),("dev32",32)):
        p=root/"final"/s
        b,m=root/s/"bf",root/s/"mx"
        create(p,"prismquant","mxwa_test",n)
        create(b,"bf16",None,n)
        create(m,"prismquant","mxwa_mx0",n)
        r=run(root,s,b,m)
        assert r["vs_BF16"]["accuracy_pp"]["ci95"]==[0.,0.] and r["vs_MX0"]["wins"]==0
        create(m,"prismquant","mxwa_mx0",n,1)
        try: run(root,s,b,m)
        except RuntimeError as e: assert "Unmatched" in str(e)
        else: raise AssertionError("Mismatched problems accepted")
print("PASS: synthetic paired reports + problem mismatch rejection on three set sizes")
