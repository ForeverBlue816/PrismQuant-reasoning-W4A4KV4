"""Repeat on independent synthetic draws. No LLM, benchmark, or real V data."""
import json
import numpy as np
from fit_direction import run, synth, H, mx, encode, validate

assert np.array_equal(H@H.T, 32*np.eye(32))
data = synth(20,0,'isotropic')
try:
    run(data, data)
except ValueError as e:
    assert 'Split by question' in str(e)
else:
    raise AssertionError('overlap not detected')
try:
    validate(dict(data, age=np.zeros_like(data["age"])))
except ValueError:
    pass
else:
    raise AssertionError('window not excluded')
x = data["v"]
p,s = encode(x,[0,1,11,20])
assert p.nbytes+s.nbytes == len(x)*68
base=mx.dequantize(*mx.quantize(x))
assert np.array_equal(mx.dequantize(p,s)[:,:32],base[:,:32])

out = dict(scope="Synthetic checks on a proxy, not measured accuracy",runs=[],summary={})
for name in ('aligned','isotropic'):
    ratios = []
    for i in range(5):
        seed=10+2*i
        result=run(synth(seed,0,name),synth(seed+1,1000,name))
        out["runs"].append(dict(train_seed=seed,test_seed=seed+1,kind=name,**result))
        r=result['results']
        ratios.append([r['fitted'][k]/r['RNE'][k] for k in ('heldout_proxy_mse','heldout_v_mse')])
    values=np.array(ratios)
    out["summary"][name]=dict(mean_proxy_ratio=float(values[:,0].mean()),
        proxy_ratios=values[:,0].tolist(), mean_value_ratio=float(values[:,1].mean()))
print(json.dumps(out,indent=2))
