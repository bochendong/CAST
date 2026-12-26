"""Full-budget sensitivity, retention and task E10 fragment audit. Run with NumPy."""
import csv,json
from pathlib import Path
import numpy as np
def read(filename):
    with open(filename) as f:return list(csv.DictReader(f))
def load(name,key,n):
    r=read('sweep_'+name+'.csv')
    assert len(r)==15*n
    assert all(int(x['row'])==j%n and x['run']==key[j//n] for j,x in enumerate(r))
    return r
def keys(sp):
    return [f'{a}_{s}' for a in (sp,'joint','dense','fixed','cast') for s in range(36001,36004)]
def values(r,key,n,typ=int):
    return np.array([typ(x[key]) for x in r]).reshape(5,3,n)
def grp(x):return (x.mean(axis=(1,2))*100).tolist()
g=read('generation_paired.csv')
gs=np.array([[int(x[k]) for x in g] for k in keys('denovo')]).reshape(5,3,-1)
ge=values(load('de_novo',keys('denovo'),6000),'exact',6000)
assert (ge<=gs).all() and ge[4,0].sum()==2131
arity=np.array([int(x['arity']) for x in g])
out={'gen_exact':grp(ge),'cast_by_count':[[grp(v[:,: ,arity==k])[4] for k in range(2,8)] for v in [gs,ge]]}
ref=read('editing_categories.csv')
c=np.array([[int(x[k.replace('cast','mosa')]) for x in ref] for k in keys('edit')]).reshape(5,3,5000)
e=load('edit',keys('edit'),5000)
t=values(e,'similarity',5000,float)
frag=values(e,'fragment',5000)
ret=values(load('core',keys('edit'),5000),'strict_retained',5000)
valid=c!=3
assert np.array_equal(t>=0,valid)
prop=(c==0)|(c==1)
assert ((prop & (t>=.65))==(c==0)).all()
assert ((ret>=0).sum(axis=2)==4992).all() and ((ret>=0)==(ret[0,0]>=0)).all()
assert ((ret==1)<=(c==0)).all()
e10=np.array([x['task']=='HBA:increase+MW:increase+QED:decrease' for x in ref])
assert e10.sum()==500 and (frag<=(e10&(c==0))).all()
out['fragment']=[[int(x.sum()),int((y[:,e10]==0).sum())] for x,y in zip(frag,c)]
out['retention']=grp(ret[:,:,ret[0,0]>=0])
out['by_seed_retained']=(ret==1).sum(axis=2).tolist()
cuts=[.50,.60,.65,.70,.80]
hits=np.stack([(prop&(t>=cut)).mean(axis=1) for cut in cuts],axis=-1)
out['at_cutoff']={str(k):v.tolist() for k,v in zip(cuts,100*hits.mean(axis=1).T)}
out['lost_at_070']=[int(x.sum()) for x in ((c==0)&(t<.70))]
out['median']=float(np.median(t[-1][valid[-1]]))
# One mean per request after pairing the three seeds. Cluster draws shared across all thresholds.
diff=(hits[-1]-hits[-2])*100
cl=np.array([int(x['cluster']) for x in ref])
_,idx=np.unique([x['task'] for x in ref],return_inverse=True)
idx=idx.ravel()
assert set(cl)==set(range(4996))
rng=np.random.default_rng(36051)
reps=np.zeros((2000,len(cuts)+1))
for i in range(0,len(reps),50):
    w=np.array([np.bincount(rng.integers(4996,size=4996),minlength=4996) for _ in range(50)])[:,cl]
    for j in range(10):
        q=idx==j
        weights=w[:,q]
        reps[i:i+50,:-1]+=(weights@diff[q])/weights.sum(axis=1)[:,None]/10
    q=ret[0,0]>=0
    weights=w[:,q]
    reps[i:i+50,-1]=100*weights@(ret[-1]-ret[-2]).mean(axis=0)[q]/weights.sum(axis=1)
out['cast_minus_fixed']=[list(map(float,row)) for row in zip([*diff.mean(axis=0),out['retention'][-1]-out['retention'][-2]],*np.percentile(reps,[2.5,97.5],axis=0))]
out['change_065_to_070']=[float(diff[:,3].mean()-diff[:,2].mean()),*np.percentile(reps[:,3]-reps[:,2],[2.5,97.5]).tolist()]
print(json.dumps(out,indent=1))
