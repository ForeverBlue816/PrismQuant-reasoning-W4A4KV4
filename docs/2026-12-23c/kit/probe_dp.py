"""Run from the repository root on one GPU node after install_dp.py.
Test-only. The policy update is discarded. Writes no training state.
"""
import argparse
import json
import os
import sys
import time
import tempfile
from pathlib import Path
from types import SimpleNamespace

def ensure(condition, why):
    if not condition:
        raise RuntimeError(why)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus",type=int,choices=(1,2,4,8),default=4)
    parser.add_argument("--questions-per-gpu",type=int,choices=(1,2,4),default=4)
    parser.add_argument("--tokens",type=int,default=128)
    args = parser.parse_args()
    ensure(32<=args.tokens<=1024, "Use a short 32-1024 token preflight")
    base = Path.cwd()
    sys.path.insert(0,str(base/"scripts"))
    import torch
    import numpy as np
    import dar_mx_rl as original
    import dar_mx_scale_dp as dp
    rl=dp.rl
    ensure(torch.cuda.device_count()>=args.gpus, "Not enough visible CUDA devices")
    cli = SimpleNamespace(model="m1", name="mx0", replay_devices=args.gpus,
                          pool="data/dar/mx_scale/m1_test8.jsonl",
                          pool_record="configs/dar/mx_scale_pool_m1_test8.json")
    pool,_=dp.read_pool(cli)
    ensure(len(pool)>=8, "Test pool must contain 8 prompts")
    policy=rl.Policy("m1","mx0",lora=True)
    policy.assert_whitelist()
    tok=rl.tokenizer_of("m1")
    policy.stop=rl.stop_ids("m1",tok)
    # Test prompts may recur between ranks to exercise the operational batch shape.
    # Unique RNG keys. These traces are never fed to the production optimizer.
    n=args.gpus*args.questions_per_gpu
    prompts=[rl.prompt_ids(tok,pool[i%8]["problem"]) for i in range(n) for _ in range(4)]
    streams=[(41,i,s,0) for i in range(n) for s in range(4)]
    report={"probe":vars(args), "torch":str(torch.__version__),"synthetic_advantages":True}
    with tempfile.TemporaryDirectory(prefix="dp_test_") as work:
        cli.out=work
        workers=dp.Replayers(cli,Path(work),lambda s:print(s,flush=True))
        try:
            workers.require_workers()
            # Compare to the original sampler with exactly the same local row shape.
            m=4*args.questions_per_gpu
            ref=original.Policy.sample(policy,prompts[:m],streams[:m],max_new=args.tokens)
            t=time.monotonic()
            got,rank_stats=workers.sample(policy,prompts,streams,0,args.tokens)
            report["parallel_wall_s"]=time.monotonic()-t
            report["sample_ranks"]=rank_stats
            ensure(len(rank_stats)==args.gpus and len(got)==n*4,"Incomplete ranks")
            ensure(all(a["tokens"]==b["tokens"] and a["ended"]==b["ended"] for a,b in zip(ref,got[:m])),
                   "Original and patched samplers differ, first local slice")
            diff=max(np.max(np.abs(np.array(a["logp"])-b["logp"])) for a,b in zip(ref,got[:m]))
            report["host_positions_max_abs_logp"]=float(diff)
            ensure(diff<1e-9,"Host-position change failed")
            # One group per rank, balanced + and - coefficients; fixed non-zero gradients.
            top=[rank*m+s for rank in range(args.gpus) for s in range(4)]
            items=[dict(ids=prompts[i]+got[i]["tokens"],index=i,prompt=len(prompts[i]),
                        coefficient=(-1 if i%4==0 else 1/3)/len(top),logp=got[i]["logp"]) for i in top]
            params=policy.parameters()
            def reset():
                for p in params: p.grad=None
            def grad():
                ensure(all(p.grad is not None for p in params),"Missing gradient")
                return torch.cat([p.grad.detach().view(-1) for p in params])
            def update():
                opt=torch.optim.AdamW(params,lr=rl.RATE,weight_decay=0.)
                torch.nn.utils.clip_grad_norm_(params,rl.CLIP_NORM,error_if_nonfinite=True)
                opt.step()
                policy.refresh()
                return torch.cat([p.detach().view(-1) for p in params])
            reset()
            original_state=dp.parameters_of(policy)
            ref1=dp.replay_gradient(policy,items)
            g0=grad()
            ensure(float(g0.norm())>0 and ref1["finite"],"Trivial test gradient")
            w0=update()
            reset()
            dp.load_parameters(policy,original_state)
            ref2=workers.run(policy,items,0)
            g1=grad()
            rel=float((g1-g0).norm()/g0.norm())
            d=torch.cat([ref2["differences"][i] for i in top])
            mean,p99=float(d.mean()),float(d.quantile(.99))
            w1=update()
            err=float((w1-w0).abs().max())
            report.update(replay_rows=ref2["counts"],relative_gradient_l2=rel,
                          max_abs_one_step=err, mean_logp_gap=mean, p99_logp_gap=p99)
            print(json.dumps(report,indent=2),flush=True)
            ensure(ref2["finite"] and ref2["devices"]==args.gpus and all(ref2["counts"]),"Not all GPUs replayed")
            ensure(mean<=rl.REPLAY_MEAN and p99<=rl.REPLAY_P99,"Replay check failed")
            ensure(rel<1e-8 and err<1e-9,"Compare gradient reduction and update before training")
            # After a nonzero update, verify the new policy is used on every sample device.
            new_streams=[(42,i,s,1) for i in range(n) for s in range(4)]
            after,_=workers.sample(policy,prompts,new_streams,1,40)
            for rank in range(args.gpus):
                i=rank*m
                with torch.no_grad():
                    pred=policy.replay(torch.tensor(prompts[i]+after[i]["tokens"]),len(prompts[i]))
                    delta=(pred-torch.tensor(after[i]["logp"],device=pred.device,dtype=pred.dtype)).abs()
                ensure(float(delta.mean())<=rl.REPLAY_MEAN and float(delta.quantile(.99))<=rl.REPLAY_P99,
                       f"bad replay after update, rank {rank}")
            print("DP_PROBE_PASS (test pool only, no training state saved)",flush=True)
        finally:
            workers.close()

if __name__=="__main__":
    main()
