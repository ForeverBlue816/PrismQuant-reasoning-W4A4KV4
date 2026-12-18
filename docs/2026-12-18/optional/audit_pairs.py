"""Read-only retrospective length audit. No calibration, threshold learning or grading."""
import argparse,csv,gzip,hashlib,json
from pathlib import Path
P=argparse.ArgumentParser()
P.add_argument('--repo',type=Path,default=Path('.'))
P.add_argument('--local',type=Path,help='snapshot aliases, if available, instead of the repository paths')
P.add_argument('--out',type=Path,required=True)
args=P.parse_args()
args.out.mkdir(parents=True,exist_ok=True)
source=[["bfa","aime/m1_bf16","e0d9b198459cb13791eff1e77f1d279089aa6440"],["pqa","aime/m1_prismquant_c0","f6f04e5be3a30f754e1acb72686afcefab984866"],["bfa7","aime/m3_bf16","c09396af4d61f990d732463849e1f11f6a394304"],["pqa7","aime/m3_prismquant_c0","6662249d02e4781ce6791066c2dc5f8e5e03187b"],["bf1","e1/m1_bf16","324400239a464ceaebdf6dbf2ff82b71ff115704"],["pq1","e1/m1_prismquant_c0","b57fa45cf8d19e03c04cfd53406716e8f5d7971d"],["bf4","e1/m2_bf16","407a37644e86fcd26ca1c289a1f97cb8862bec28"],["pq4","e1/m2_prismquant_c0","ceab35a0cfae2c5b7a9da0f16069461234fabd93"],["bf4r","phase1/m2_bf16_math500_rest","ecbbac75888d8733823ef68886764d60184f3d09"],["pq4r","phase1/m2_prismquant_c0_math500_rest","af5d9f29002ffb65566732cf72183f401a0787f5"],["bf7","phase1/m3_bf16_math500","fa0de2c22ffa343966c0ad04e9b78f597e2806d4"],["pq7","phase1/m3_prismquant_c0_math500","8555f000dc984fd09ff456596378ba516bb8e161"]]
spec={alias:(name,h) for alias,name,h in source}
def read(names):
    out={}
    for alias in names:
        name,h=spec[alias]
        p=(args.local/(alias+'.gz') if args.local else args.repo/'runs'/name/'graded_traces.jsonl.gz')
        raw=p.read_bytes()
        if hashlib.sha1(('blob %d\0'%len(raw)).encode()+raw).hexdigest()!=h:
            raise ValueError(f'{p} differs from 2ce2ad2. Use the pinned snapshot for replication.')
        for line in gzip.decompress(raw).splitlines():
            r=json.loads(line)
            if r['idx'] in out: raise ValueError(f'Duplicate index {r["idx"]}')
            out[r['idx']]=r
    return out
def save(name,rows):
    with (args.out/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
cases=[]
summary=[]
for dataset,model,an,bn,count in [
 ('AIME-120','1.5B',['bfa'],['pqa'],120),('AIME-120','7B',['bfa7'],['pqa7'],120),
 ('MATH-500','1.5B',['bf1'],['pq1'],500),('MATH-500','4B',['bf4','bf4r'],['pq4','pq4r'],500),
 ('MATH-500','7B',['bf7'],['pq7'],500)]:
    a,b=read(an),read(bn)
    if len(a)!=count or a.keys()!=b.keys(): raise ValueError("incomplete pairs")
    thresholds=(8192,12288,16384)
    groups=('neither','only_PQ','only_BF16','both')
    tab={(t,g):[0,0,0,0] for t in thresholds for g in groups}
    for i in sorted(a):
        x,y=a[i],b[i]
        for k in ('idx','prompt','problem','answer','seed'):
            if x[k]!=y[k]: raise ValueError(f'unpaired {model} {i} {k}')
        l,r=x['n_tokens'],y['n_tokens']
        c,d=int(x['correct']),int(y['correct'])
        row=dict(dataset=dataset,model=model,idx=i,seed=x['seed'],bf16_tokens=l,pq_tokens=r,
                 bf16_correct=c,pq_correct=d)
        for t in thresholds:
            g=groups[2*int(l>t)+int(r>t)]
            row['gt_'+str(t)]=g
            tab[t,g]=[s+v for s,v in zip(tab[t,g],(1,c,d,r-l))]
        cases.append(row)
    for (t,g),(n,c,d,dt) in tab.items():
        summary.append(dict(dataset=dataset,model=model,gt_tokens=t,group=g,n=n,bf16_correct=c,pq_correct=d,pq_minus_bf16_tokens=dt))
save('cases.csv',cases)
save('summary.csv',summary)
print('Paired model-question rows',len(cases))
