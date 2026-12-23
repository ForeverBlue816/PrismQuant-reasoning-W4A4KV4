#!/usr/bin/env python3
"""CPU-only candidate list for a NEW PrismQuant MX-WA study. No training, no edits to the repository.
Input: local repo and HF datasets (or --offline exported JSONL / Parquet), fast local Qwen3 tokenizer for M2.
Output: 64 development rows, a nested 512/1024/2048 training schedule and reserves for audit.
No completions written. Review and freeze manifests before training.
"""
import argparse
import collections
import hashlib
import itertools
import json
from pathlib import Path
import re
import unicodedata

SKY = "Skywork/Skywork-OR1-RL-Data"
FRUGAL = "MBZUAI-Paris/Frugal-Thinking-RL-Data"
MODEL = "DeepSeek-R1-Distill-Qwen-1.5B"
RUNS = "rollouts_Qwen/Qwen3-4B-Thinking-2507"
SEED = "mxscale-20261223-v2"
UNIT = {"easy":16, "middle":40, "stretch":8}
def quotas(n):
    if n not in (512,1024,2048):
        raise ValueError("expected 512, 1024 or 2048 training questions")
    return {k:(1+n//64)*v for k,v in UNIT.items()}  # extra 64 for dev

EVAL = {"math500":("HuggingFaceH4/MATH-500","test",500),
        "aime26":("MathArena/aime_2026","train",30),
        "hmmt25":("MathArena/hmmt_nov_2025","train",30)}
BAD = re.compile(r'\b(?:aime|hmmt|amc\s*(?:8|10|12)|brumo|proof|prove|show that|diagram|pictured|figure|graph below|multiple choice|choose the correct|solution\s*:|answer\s*:|as shown)\b|\[asy\]|\\begin\{(?:tikzpicture|asy)\}|\(A\).{0,400}\(B\)|\\textbf\{\(A\)|<image>|[\u3400-\u9fff]', re.I|re.S)
def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def rows(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            yield from batch.to_pylist()
    else:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

def dump(p, items):
    b="".join(json.dumps(x,ensure_ascii=False,sort_keys=True)+"\n" for x in items)
    p.write_text(b, encoding="utf-8")
    return digest(b)

def norm(s):
    return re.sub(r"[^a-z0-9]+","",unicodedata.normalize("NFKC",s).lower())

def gram(s):
    return {s[i:i+5] for i in range(len(s)-4)}

class Screen:
    """Reject literal matches, number-swapped templates, and long shared fragments.
    This filter cannot certify semantic disjointness. Review shortlists separately.
    """
    def __init__(self):
        self.keys = set()
        self.inv = collections.defaultdict(list)
        self.sizes = []
    def match(self,s,insert=False):
        v=norm(s)
        key=re.sub(r"\d+", "#", v)
        g=gram(v)
        if insert:
            self.keys.update([v,key])
            for k in g:
                self.inv[k].append(len(self.sizes))
            self.sizes.append(len(g))
            return
        if v in self.keys or key in self.keys:
            return True
        c=collections.Counter(i for k in g for i in self.inv.get(k,()))
        for i,n in c.items():
            if n>=0.55*(len(g)+self.sizes[i]-n) or (n>=35 and n>=0.78*min(len(g),self.sizes[i])):
                return True
        return False

def integer(x, digits=3):
    if isinstance(x,str):
        x=x.strip()
        if x.startswith("["):
            try:
                x=json.loads(x)
            except ValueError:
                return None
    if isinstance(x,list):
        if len(x)!=1:
            return None
        x=x[0]
    x=str(x).strip().strip("$").strip()
    return str(int(x)) if 1<=len(x)<=digits and re.fullmatch(r"[0-9]+",x) else None

def unpack(r, digits=3):
    prompt = r.get("prompt")
    if isinstance(prompt,str):
        q = prompt
    elif isinstance(prompt,list):
        msgs=[m.get("content","") for m in prompt if m.get("role")=="user"]
        if len(msgs)!=1 or any(m.get("role")=="assistant" for m in prompt):
            return None
        q=msgs[0]
    else:
        return None
    q=q.strip()
    src=str(r.get("data_source") or "").strip()
    if not src or re.search(r"aime|hmmt|brumo|amc|(?:^|[^a-z])(?:test|eval)(?:$|[^a-z])",src,re.I):
        return None
    if len(norm(q))<40 or len(q)>1550 or BAD.search(q) or q.count("?")>1:
        return None
    key=(r.get("reward_model") or {}).get("ground_truth")
    vals=[integer(x,digits) for x in (r.get("ground_truth"),key) if x is not None]
    if not vals or None in vals or len(set(vals))!=1:
        return None
    return q, vals[0], src

def sky_bin(d):
    if isinstance(d,int) and not isinstance(d,bool):
        return "easy" if 2<=d<=4 else "middle" if 5<=d<=9 else "stretch" if 10<=d<=12 else None

def frugal_bin(row,tok,stat):
    r=row.get(RUNS)
    if not isinstance(r,list) or len(r)!=16 or row.get("total_rollouts")!=16:
        return None, None
    # External text/token counts are only a proxy. Exclude explicitly truncated/failed runs.
    targets=[]
    for x in r:
        status=str(x.get("status","")).lower()
        stat[status]+=1
        if x.get("is_correct") is True and not re.search("length|abort|truncat|error|timeout|failed|limit|max_token",status):
            if not isinstance(x.get("completion"),str) or not x["completion"].strip():
                return None,None
            targets.append(x["completion"])
    if len(targets)<3:
        return None,None
    ids=tok(targets,add_special_tokens=False,truncation=False,verbose=False)["input_ids"]
    n=sum(0<len(a)<=8191 for a in ids)  # reserve one slot for EOS
    return ("easy" if 12<=n<=14 else "middle" if 6<=n<=11 else "stretch" if 3<=n<=5 else None),n

def schedule(bins,n):
    q={k:iter(v) for k,v in bins.items()}
    for step in range((n+64)//4):
        order=["easy","middle","middle","stretch" if step%2 else "middle"]
        for b in order[step%4:]+order[:step%4]:
            yield next(q[b])

def source(model,offline,info):
    if offline:
        files=sorted((offline/model).glob("*.parquet"))+sorted((offline/model).glob("*.jsonl"))
        if not files:
            raise ValueError("missing offline shards for "+model)
        info["source_files"]={f.name:filehash(f) for f in files}
        return itertools.chain.from_iterable(rows(x) for x in files)
    import datasets
    from huggingface_hub import HfApi
    name,config,split=(SKY,"default","math") if model=="m1" else (FRUGAL,"stage_1","train")
    sha=HfApi().dataset_info(name).sha
    info["source"]=[name,config,split,sha]
    return datasets.load_dataset(name,config,split=split,revision=sha,streaming=True)

def filehash(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()

def screens(repo,offline,info):
    s=Screen()
    for f,n in (("data/dar/rl_pool64.jsonl",64),("data/calib_pool_seed0_512.jsonl",512),("data/aime120.jsonl",120)):
        data=list(rows(repo/f))
        if len(data)!=n:
            raise ValueError(f+" unexpected row count")
        info[f]=filehash(repo/f)
        for x in data:
            s.match(x["problem"],True)
    for k,(name,split,n) in EVAL.items():
        if offline:
            p=offline/(k+".jsonl")
            data=list(rows(p))
            info[k]=filehash(p)
        else:
            from huggingface_hub import HfApi
            import datasets
            rev=HfApi().dataset_info(name).sha
            data=list(datasets.load_dataset(name,split=split,revision=rev))
            info[k]=[name,split,rev]
        if len(data)!=n:
            raise ValueError(k+" unexpected row count")
        for x in data:
            s.match(x["problem"],True)
    return s

def pick(model,stream,s,tok,info,n=1024):
    need=quotas(n)
    cap=quotas(2048)
    seen=collections.Counter()
    bytext=collections.Counter()
    statuses=collections.Counter()
    candidates=[]
    for j,r in enumerate(stream):
        seen["read"]+=1
        item=unpack(r,info.get("answer_digits",3))
        if not item:
            continue
        q,a,src=item
        key=norm(q)
        bytext[key]+=1
        seen["integer_text"]+=1
        ext=r.get("extra_info") or {}
        if model=="m1":
            v=(ext.get("model_difficulty") or {}).get(MODEL)
            b=sky_bin(v)
        else:
            b,v=frugal_bin(r,tok,statuses)
        if b:
            h=digest(SEED+"|"+model+"|"+key)
            candidates.append((h,q,a,src,b,v,r.get("example_id",ext.get("index",j))))
    # Pre-reject repeated problem text, including conflicting keys. Select by hash only.
    bins={k:[] for k in need}
    for h,q,a,src,b,v,i in sorted(candidates,key=lambda z:z[0]):
        if len(bins[b])>=cap[b]+UNIT[b]*4 or bytext[norm(q)]>1 or s.match(q):
            continue
        s.match(q,True)
        bins[b].append(dict(problem=q,answer=a,source=src,source_id=str(i),bucket=b,
                            proxy=v,unique_id="mxdata/"+model+"/"+h,hash=h,text_sha256=digest(q)))
    info.update(stage_counts=dict(seen),status_counts=dict(statuses),before_similarity=len(candidates),
                kept_with_reserves={k:len(v) for k,v in bins.items()})
    if any(len(bins[k])<v for k,v in need.items()):
        raise ValueError("Insufficient eligible items. Do not silently relax the criteria. "+str(info))
    plan=list(schedule(bins,n))
    dev=[dict(x,idx=i) for i,x in enumerate(plan[:64])]
    train=[dict(x,idx=i) for i,x in enumerate(plan[64:])]
    reserve=[x for k,v in need.items() for x in bins[k][v:v+UNIT[k]*4]]
    if len({x['unique_id'] for x in train+dev+reserve})!=len(train+dev+reserve):
        raise ValueError("duplicate id")
    return train,dev,reserve

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo",type=Path,required=True)
    ap.add_argument("--model",choices=["m1","m2"],required=True)
    ap.add_argument("--answer-digits",type=int,choices=[3,6],default=3,help="increase only before scoring, after recording a shortfall")
    ap.add_argument("--max-questions",type=int,choices=[512,1024,2048],default=1024)
    ap.add_argument("--exclude",type=Path,action="append",default=[],help="extra JSONL/Parquet problems to keep out, repeatable")
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--tokenizer",help="local Qwen3-4B-Thinking-2507 directory (M2)")
    ap.add_argument("--offline",type=Path,help="local input root, see brief")
    a=ap.parse_args()
    if a.out.exists():
        ap.error("choose a fresh output directory")
    info={"seed":SEED,"model":a.model,"answer_digits":a.answer_digits,"review_required":True,"training_count":a.max_questions,"per64":UNIT,"script":filehash(Path(__file__))}
    tok=None
    if a.model=="m2":
        if not a.tokenizer:
            ap.error("--tokenizer is required for M2")
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True,use_fast=True)
        info["tokenizer"]=str(a.tokenizer)
        info["tokenizer_files"]={x.name:filehash(x) for x in Path(a.tokenizer).glob("tokenizer*.json")}
    scr=screens(a.repo,a.offline,info)
    for path in a.exclude:
        info.setdefault("extra_exclusions",{})[str(path)]=filehash(path)
        for x in rows(path):
            scr.match(x["problem"],True)
    take,dev,extra=pick(a.model,source(a.model,a.offline,info),scr,tok,info,a.max_questions)
    a.out.mkdir(parents=True,exist_ok=False)
    info["train_sha256"]=dump(a.out/"train_candidate.jsonl",take)
    info["dev_sha256"]=dump(a.out/"dev64_candidate.jsonl",dev)
    info["prefix_sha256"]={str(n):digest("".join(json.dumps(x,ensure_ascii=False,sort_keys=True)+"\n" for x in take[:n])) for n in [64,128,256,384,512,768,1024,1536,2048] if n<=len(take)}
    info["reserve_sha"]=dump(a.out/"reserves.jsonl",extra)
    (a.out/"manifest.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    print("Draft only. Review sources, labels and semantic overlap before freezing.",a.out)

if __name__=="__main__":
    main()
