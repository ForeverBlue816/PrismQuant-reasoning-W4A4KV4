"""CPU audit of train_log.json in the schema of scripts/dar_mx_rl.py @ 5bbfd09.
Read-only. Counts completed batches separately from optimizer steps and code changes.
"""
from argparse import ArgumentParser
import json
import math
from pathlib import Path

def cost(batches):
    return dict(batches=batches,distinct_train_questions=4*batches,max_updates=batches,
                trajectories=16*batches,token_ceiling=16*8192*batches,
                training_gpu_hours_at_35_to_40_min=[round(x*batches/60,1) for x in (35,40)])

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def analyze(log):
    if not isinstance(log,list) or not log:
        raise ValueError("no training records")
    seen=set()
    groups={"mixed":0,"length_only":0,"all_zero":0,"all_correct_equal":0}
    by_reward={"positive":0,"ended_wrong_or_unparsed":0,"not_ended":0}
    nsteps=0
    tokens=0
    first_change=None
    last=None
    stopped=None
    for i,x in enumerate(log):
        check(x["step"]==i,"not a contiguous zero-indexed log")
        if x.get("stopped"):
            check(i==len(log)-1,"training continued after recorded stop")
            stopped=x["stopped"]
            break
        check(all(len(x[k])==4 for k in ("questions","rewards","lengths","correct","ended")),"bad batch")
        before=tokens
        signal=0
        for j,uid in enumerate(x["questions"]):
            check(uid not in seen,"duplicate question "+uid)
            seen.add(uid)
            r,l,c,e=[x[k][j] for k in ("rewards","lengths","correct","ended")]
            check(all(len(row)==4 for row in [r,l,c,e]),"not four rollouts")
            for a,n,correct,end in zip(r,l,c,e):
                check(isinstance(n,int) and 0<n<=8192,"bad rollout length")
                expected=(1. if n<=2048 else .95 if n<=4096 else .85) if correct and end else 0.
                check(math.isclose(a,expected,abs_tol=1e-7),"reward inconsistent with length or answer flag")
                by_reward["positive" if a>0 else "ended_wrong_or_unparsed" if end else "not_ended"]+=1
                tokens+=n
            pos=sum(a>0 for a in r)
            g="mixed" if 0<pos<4 else "all_zero" if pos==0 else "length_only" if len(set(r))>1 else "all_correct_equal"
            groups[g]+=1
            signal+=int(len(set(r))>1)
        check(x["generated_tokens"]==tokens-before,"batch token count mismatch")
        check(signal==x["questions_with_reward_differences"],"reward signal mismatch")
        check(bool(signal)==x["effective_update"],"optimizer step mismatch")
        if x["effective_update"]:
            nsteps+=1
            z=x["replay_check"]
            check(0<=z["mean_abs_diff"]<=1e-3 and 0<=z["p99_abs_diff"]<=1e-2,"replay failure")
        check(nsteps==x["effective_updates_so_far"],"update total mismatch")
        check(tokens==x["generated_tokens_so_far"] and len(seen)*4==x["rollouts_so_far"],"accumulated budget mismatch")
        last=x["decoded_weights_changed"]
        check(0<=last<=1,"bad weight fraction")
        if last>0 and first_change is None:
            first_change=i+1
    return dict(completed_batches=len(seen)//4,optimizer_steps=nsteps,questions=len(seen),
                **groups,rollouts=len(seen)*4, **by_reward,generated_tokens=tokens,
                first_batch_with_changed_decoded_weights=first_change,
                last_decoded_weight_change_fraction_vs_mx0=last,stopped=stopped)

if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("train_log",type=Path,nargs="?")
    a=ap.parse_args()
    r={"budget":[cost(b) for b in [16,32,64,96,128,192,256,384,512]]}
    if a.train_log is not None:
        log=json.loads(a.train_log.read_text(encoding="utf-8"))
        r["log"]=analyze(log)
        r["snapshots"]={str(b):analyze(log[:b]) for b in (4,16,32,64,96,128,192,256,384,512) if b<=r["log"]["completed_batches"]}
    print(json.dumps(r,indent=2))
