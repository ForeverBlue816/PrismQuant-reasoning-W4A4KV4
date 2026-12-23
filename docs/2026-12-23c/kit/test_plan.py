"""Run offline with Python 3.10+ and NumPy. No claim of a GPU benchmark."""
import argparse
import ast
import json
from pathlib import Path
import numpy as np
import install_dp as dp

def fails(fn):
    try:
        fn()
    except (RuntimeError,ValueError):
        return
    raise AssertionError("Should have rejected bad data")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--repo",type=Path,default=Path.cwd())
    cli=parser.parse_args()
    root=cli.repo/"scripts"
    a=dp.dp_source((root/"dar_mx_scale.py").read_text())
    b=dp.host_source((root/"dar_mx_rl.py").read_text())
    for name,data in [("dar_mx_rl_dp.py",b),("dar_mx_scale_dp.py",a)]:
        assert (root/name).read_text()==data
        compile(data,name,"exec")
    assert 'result = torch.load(path, map_location="cpu", weights_only=False)' in a
    assert 'gradient.to(DEVICE)' in a
    mod=ast.parse(a)
    env={"np":np}
    for f in mod.body:
        if isinstance(f,ast.FunctionDef) and f.name in ("dp_shards","validate_rows","assemble"):
            exec(compile(ast.Module([f],type_ignores=[]),"test","exec"),env)
    rng=np.random.default_rng(20261223)
    tests=0
    for world,questions in [(1,4),(2,4),(4,4),(4,16),(8,16),(8,32)]:
        for step in range(1024//questions):
            ids=range(step*questions,(step+1)*questions)
            stream=[(4,i,j,i//4) for i in ids for j in range(4)]
            prompts=[[i] for i in ids for j in range(4)]
            slices=env["dp_shards"](prompts,stream,4,world)
            tasks,outputs=[],[]
            for start,end in slices:
                packet=dict(sha="w",binding=str((start,end)),indices=(start,end))
                roles=[dict(tokens=[x[0],9999],ended=True,logp=[-1.,-2.]) for x in prompts[start:end]]
                outputs.append(dict(packet,rollouts=roles,seconds=.1))
                tasks.append(dict(packet,prompts=prompts[start:end],streams=stream[start:end],stop=[9999],max_new=3))
            all_rows,_=env["assemble"](tasks,outputs)
            assert [x["tokens"][0] for x in all_rows]==list(np.repeat(list(ids),4))
            fails(lambda:env["assemble"](tasks,outputs[:-1]))
            corrupt=[dict(x) for x in outputs]
            corrupt[0]["sha"]="old"
            fails(lambda:env["assemble"](tasks,corrupt))
            if world>1: fails(lambda:env["assemble"](tasks,outputs[::-1]))
            fails(lambda:env["dp_shards"](prompts,[stream[0]]*len(stream),4,world))
            rew=rng.choice([0,.85,.95,1.],size=(questions,4))
            coeff=(-(rew-rew.mean(1,keepdims=True))*4/3/len(all_rows)).ravel()
            features=rng.normal(size=(len(all_rows),6))
            pieces=[coeff[l:r]@features[l:r] for l,r in slices]
            loo=np.stack([rew[:,s]-np.delete(rew,s,axis=1).mean(1) for s in range(4)],1)
            assert np.allclose(sum(pieces),-(loo.ravel()@features)/len(all_rows))
            tests+=1
    for _ in range(100):
        lengths=rng.integers(1,256,size=16)
        positions=lengths.copy()
        ends=rng.integers(1,256,size=16)
        live=np.arange(16)
        for t in range(256):
            mask=ends[live]>t
            positions=positions[mask]
            live=live[mask]
            host=lengths[live]+t
            assert np.array_equal(positions,host)
            assert np.array_equal(positions//32,host//32)
            positions+=1
    print(json.dumps({"logic_only":True,"batches_checked":tests,"ragged_cases":100,"gpu":False}))
if __name__=="__main__":
    main()
