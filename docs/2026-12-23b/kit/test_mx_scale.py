"""Synthetic CPU tests only. No GPU, external downloads, or real prompt data required."""
from collections import Counter
from copy import deepcopy
import random
import string
import audit_mx_steps as a
import select_mx_scale as s

def mock_tok(texts,**kwargs):
    return {"input_ids":[range(int(z)) for z in texts]}

def batch(i,skip=False):
    r=[[1,.95,0,0],[1,1,1,.85],[0]*4,[1]*4] if not skip else [[0]*4]*4
    lengths=[[1000,3000,8192,8192],[1000,1000,1000,6000],[8192]*4,[1000]*4]
    total=sum(map(sum,lengths))
    return dict(step=i,questions=[f"q{4*i+j}" for j in range(4)],rewards=r,lengths=lengths,
                correct=[[v>0 for v in row] for row in r],ended=[[v<8192 for v in row] for row in lengths],
                generated_tokens=total,generated_tokens_so_far=(i+1)*total,rollouts_so_far=16*(i+1),
                questions_with_reward_differences=0 if skip else 2,effective_update=not skip,
                effective_updates_so_far=i+int(not skip),
                decoded_weights_changed=.00001 if not skip else 0.,
                replay_check={"mean_abs_diff":1e-9,"p99_abs_diff":1e-7})

def main():
    assert a.cost(256)["token_ceiling"]==33554432 and a.cost(128)["training_gpu_hours_at_35_to_40_min"]==[74.7,85.3]
    log=[batch(0),batch(1,True)]
    z=a.analyze(log)
    assert (z["mixed"],z["length_only"],z["all_zero"],z["all_correct_equal"],z["optimizer_steps"])==(1,1,5,1,1)
    for k in ["step","rollouts_so_far","generated_tokens"]:
        bad=deepcopy(log)
        bad[-1][k]+=1
        try: a.analyze(bad)
        except ValueError: pass
        else: raise AssertionError(k)
    assert a.analyze([{"step":0,"stopped":"replay"}])["completed_batches"]==0
    rng=random.Random(32)
    pool=[]
    for j in range(3000):
        t=j%8
        b=0 if t<2 else 1 if t<7 else 2
        q=''.join(rng.choices(string.ascii_lowercase,k=100))
        pool.append(dict(data_source='train-math-contest',prompt=[dict(content=q,role='user')],
                         reward_model={"ground_truth":'["012"]'},total_rollouts=16,
                         extra_info={"model_difficulty":{s.MODEL:[3,7,11][b]},"index":j},
                         **{s.RUNS:[dict(completion="3900",is_correct=l<[13,8,4][b],status="stop") for l in range(16)]}))
    for model in ("m1","m2"):
        def invoke(n,raw):
            screen=s.Screen()
            screen.match(pool[0]["prompt"][0]["content"],True)
            return s.pick(model,raw,screen,mock_tok,{},n)
        train,dev,res=invoke(2048,pool)
        assert len(dev)==64 and len(train)==2048 and len(res)==256
        assert len({x['hash'] for x in train+dev+res})==2368
        assert not any(s.RUNS in x or x["source_id"]=="0" for x in train+dev+res)
        for i in range(0,2048,64):
            assert Counter(x["bucket"] for x in train[i:i+64])==s.UNIT
        for n in [512,1024]:
            tr2,d2,_=invoke(n,reversed(pool))
            assert tr2==train[:n] and d2==dev
    assert s.frugal_bin(pool[0],mock_tok,Counter())==("easy",13)
    pool[0][s.RUNS][0]["completion"]="8192"
    pool[0][s.RUNS][1]["status"]="abort"
    assert s.frugal_bin(pool[0],mock_tok,Counter())==("middle",11)
    assert s.integer('["021"]')=="21" and s.integer('["1","2"]') is None
    assert s.unpack({**pool[0],"data_source":"train-aime"}) is None
    print("PASS: budgets, log consistency, identity checks, MX-1.5B/4B selection, nested 512/1024/2048 splits, no external solutions")
if __name__=="__main__":
    main()
