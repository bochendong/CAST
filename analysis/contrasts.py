"""Extra paired comparisons and descriptive activity sensitivity. No raw structures needed."""
import csv, gzip, json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent

def rows(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))

def interval(x):
    return [float(v) for v in np.percentile(x,[2.5,97.5])]

def full():
    records=rows('generation_paired.csv')
    assert len(records)==6000
    outcomes=np.array([[[int(r[f'{a}_{s}']) for a in ['denovo','dense','fixed','cast']] for s in (36001,36002,36003)] for r in records])
    assert set(outcomes.flatten())=={0,1}
    avg=outcomes.mean(axis=1)
    groups=np.array([int(r['arity']) for r in records])
    diff=avg[:,[3,3,2,3]]-avg[:,[0,1,1,2]]
    rng=np.random.default_rng(36051)
    reps=np.zeros((2000,4))
    for k in range(2,8):
        z=diff[groups==k]
        assert len(z)==1000
        for j in range(0,2000,100):
            reps[j:j+100]+=z[rng.integers(1000,size=(100,1000))].sum(axis=1)
    return {label:[float(100*diff[:,j].mean()),*interval(reps[:,j]/60)] for j,label in enumerate(['cast-specialist','cast-joint24','fixed-joint24','cast-fixed'])}

def mtl():
    result={}
    for mode,n in [('de_novo',6000),('edit',5000)]:
        vals=[r for r in rows('onepass_mtl.csv') if r['mode']==mode]
        assert len(vals)==n
        cl=np.array([int(r['cluster']) for r in vals])
        k=len(set(cl))
        assert k==(6000 if mode=='de_novo' else 4996)
        task=np.array([r['group'] for r in vals])
        diff=np.array([int(r['cast']=='0')-int(r['mtl']=='0') for r in vals])
        rng=np.random.default_rng(36051)
        names=list(dict.fromkeys(task))
        assert len(names)==(6 if mode=='de_novo' else 10)
        draws=np.zeros((2000,len(names)))
        for j in range(0,2000,100):
            w=np.array([np.bincount(rng.integers(k,size=k),minlength=k) for _ in range(100)])[:,cl]
            for i,g in enumerate(names):
                ix=task==g
                draws[j:j+100,i]=100*(w[:,ix]@diff[ix])/w[:,ix].sum(axis=1)
        result[mode]={g:[float(100*diff[task==g].mean()),*interval(draws[:,i])] for i,g in enumerate(names)}
        result[mode]['all']=[float(100*diff.mean()),*interval(draws.mean(axis=1))]
    return result

def activity():
    results={}
    for model in ['cast','fixed']:
        data=[]
        for s in (36001,36002,36003):
            with gzip.open(root/f'{model}_{s}_edit.json.gz') as f:
                data.extend(json.load(f))
        for goal,sign in [('DRD2-',-1),('GSK3B+',1)]:
            events=[(s,d) for g,s,d in data if goal[:-1] in str(g)]
            assert len(events)==1500
            values=np.array([sign*d[5][goal] for s,d in events if s])
            assert np.min(values)>0
            # Same numerical tolerance as the bin boundaries in Figure 6.
            kept=int((np.round(values,12)>=.01).sum())
            results[model+' '+goal]=[len(events),len(values),kept,100*kept/len(events)]
    return results

if __name__=='__main__':
    out={'generation':full(),'mtl':mtl(),'activity':activity()}
    print(json.dumps(out,indent=1))
