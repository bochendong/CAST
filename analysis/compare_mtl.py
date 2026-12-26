"""Paired one-pass comparison in Section S6. Training seeds are held fixed."""
from pathlib import Path
import numpy as np, csv
here = Path(__file__).resolve().parent
def rows(name):
    with (here/name).open() as f:return list(csv.DictReader(f))
def compare():
    generation=rows("generation_paired.csv")
    assert len(generation)==6000 and [int(x['index']) for x in generation]==list(range(6000))
    for r in rows('endpoints.csv'):
        if r['generation_requests']:
            col=r['model']+'_'+r['seed']
            assert sum(int(x[col]) for x in generation)==int(r['generation_strict_successes'])
    table=rows('onepass_mtl.csv')
    for mode,n,k in [('de_novo',6000,6000),('edit',5000,4996)]:
        block=[r for r in table if r['mode']==mode]
        assert len(block)==n and [int(r['index']) for r in block]==list(range(n))
        cl=np.array([int(r['cluster']) for r in block])
        assert set(cl)==set(range(k))
        names,group=np.unique([r['group'] for r in block],return_inverse=True)
        group=group.reshape(-1)
        assert (np.bincount(group)==(1000 if n==6000 else 500)).all()
        a,b=[np.array([int(r[name]) for r in block]) for name in ('mtl','cast')]
        assert (sum(a==0),sum(b==0))==((3076,3162) if n==6000 else (3437,3576))
        print(mode,'MTL-LoRA, CAST counts',np.bincount(a,minlength=4),np.bincount(b,minlength=4))
        d=(b==0).astype(float)-(a==0)
        assert n==6000 or ((d>0).sum(),(d<0).sum())==(446,307)
        print('Groups favoring CAST',sum(d[group==g].mean()>0 for g in range(len(names))),len(names))
        rng=np.random.default_rng(36051)
        samples=[]
        for _ in range(20):
            w=np.array([np.bincount(rng.integers(0,k,size=k),minlength=k) for j in range(100)])[:,cl]
            totals=w@np.eye(len(names))[group]
            assert np.all(totals>0)
            samples.extend(100/len(names)*(w/totals[:,group])@d)
        print('CAST minus MTL-LoRA, pp',100*d.mean(),np.percentile(samples,[2.5,97.5]))
if __name__=='__main__':compare()
