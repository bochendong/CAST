"""Run with Python and NumPy, no model weights or network required."""
from pathlib import Path
import csv,json
import numpy as np
here=Path(__file__).resolve().parent
def records(name):return list(csv.DictReader((here/name).open()))
def arr(name):return np.loadtxt(here/name,delimiter=',',skiprows=1)
ep=records('endpoints.csv')
assert len(ep)==18
for spec in json.load(open(here/'model_map.json')):
    rows=[r for r in ep if r['model']==spec['csv_label']]
    assert [int(r['seed']) for r in rows]==spec['training_seeds']
    assert all(int(r['updates'])==spec['full_updates'] and int(r['training_examples'])==spec['full_training_examples'] for r in rows)
    for mode in ['generation','editing']:
        if not rows[0][mode+'_requests']:continue
        v=np.array([100*int(r[mode+'_strict_successes'])/int(r[mode+'_requests']) for r in rows])
        print(spec['model'],mode,round(v.mean(),2),round(v.std(ddof=1),2))
def draw(s,g,method='integers'):
    n=len(set(s));assert n==4996 and max(s)==n-1
    rng=np.random.default_rng(36051)
    for _ in range(20):
        if method=='integers':
            w=np.array([np.bincount(rng.integers(n,size=n),minlength=n) for j in range(100)])[:,s]
        else:
            w=rng.multinomial(n,np.full(n,1/n),size=100)[:,s]
        yield w/(w@np.eye(10)[g])[:,g]
x=records('editing_categories.csv')
s=np.array([int(r['cluster']) for r in x])
t=sorted(set(r['task'] for r in x))
g=np.array([t.index(r['task']) for r in x])
nov=np.array([any(p in task for p in ('SA:','DRD2','GSK3B')) for task in t])
assert len(t)==10 and nov.sum()==5 and np.all(np.bincount(g)==500)
arms=['edit','joint','dense','fixed','mosa']
y=np.array([[int(r[a+'_'+str(seed)]) for r in x] for a in arms for seed in (36001,36002,36003)])
assert (y==0).sum(axis=1).tolist()==[int(r['editing_strict_successes']) for r in ep if r['editing_requests']]
y=y.reshape(5,3,-1)
for i,a in enumerate(arms):
    print(a,'success, structure, property, invalid',np.round([100*f.mean() for f in (y[i]==0,y[i]==1,np.isin(y[i],[2,4]),y[i]==3)],3))
z=(y==0).mean(axis=1).T
d=((y[3]==1).astype(float)-(y[4]==1)-(y[3]==2)+(y[4]==2)).mean(axis=0)
print('single failure contrast (structure minus property)',100*d.mean())
means=np.array([z[g==i].mean(axis=0)*100 for i in range(10)])
for task,avg in zip(t,means):print(task,avg.round(2))
b=[];contrast=[]
for w in draw(s,g):
    b.append(np.stack([100*w[:,g==i]@z[g==i] for i in range(10)],axis=1))
    contrast.append(10*w@d)
print('single failure interval',np.percentile(np.concatenate(contrast),[2.5,97.5]))
b=np.concatenate(b)
for tag,mask in [('overall',np.ones(10,bool)),('training',~nov),('new',nov)]:
    for i,j in [(4,0),(4,2),(3,2),(4,3)]:
        mu=(means[mask,i]-means[mask,j]).mean()
        ci=np.percentile((b[:,mask,i]-b[:,mask,j]).mean(axis=1),[2.5,97.5])
        print(tag,arms[i],arms[j],round(mu,2),ci.round(2))
e=records('errors.csv')
for row in records('generation.csv'):
    sub=[r for r in e if r['model']==row['model'] and (row['arity']=='0' or r['arity']==row['arity'])]
    a=np.array([[float(r[k] or 0) for k in ('MW','LogP','QED','TPSA','HBD','HBA','RB')] for r in sub if r['valid']=='1'])
    vals=[len(sub),len(a),*(int((a<=[35,1,.1,20,k,k,k]).all(axis=1).sum()) for k in (1,0))]
    assert vals==[int(row[k]) for k in ('n','valid','strict','exact')]
    print(row['model'],row['arity'],vals)
for k in ['MW','LogP','QED','TPSA','HBD','HBA','RB']:
    err=[float(r[k]) for r in e if r['model']=='CAST' and r[k]]
    print(k,len(err),np.percentile(err,[25,50,75]))
f=arr('full_similarity.csv')
h=arr('thresholds.csv')
for i,j in [(2,1),(4,2)]:
    print('valid similarity quartiles',np.percentile(f[f[:,i]>=0,i],[25,50,75]))
    assert np.allclose(((f[:,i,None]>=h[:,0]) & (f[:,i+1,None]==1)).mean(axis=0)*100,h[:,j])
op=records('onepass_similarity.csv')
o=arr('onepass.csv')
v=[]
for i,key in enumerate(['mosa','fixed','joint','specialist']):
    hit=np.array([float(r[key]) for r in op])[:,None]>=o[:,0]
    assert np.allclose(100*hit.mean(axis=0),o[:,1+i])
    v.append(hit.astype(float))
diff=np.column_stack([v[0]-v[2],v[0]-v[3]])
s,g=[np.array([int(r[k]) for r in op]) for k in ('cluster','task')]
q=np.percentile(np.vstack([10*w@diff for w in draw(s,g,'multinomial')]),[2.5,97.5],axis=0)
assert np.allclose(np.vstack((100*diff.mean(axis=0),q)).T,np.vstack([o[:,5:8],o[:,8:]]),atol=1e-6)
print('Verified counts and threshold curves.')

u=arr('unique.csv')
unique=[len(u),len(set(u[:,0])),int((u[:,1]<0).sum()),len(set(u[:,1]) - {-1})]
print('Valid, distinct molecules, empty scaffolds, distinct nonempty scaffolds',unique)
assert unique==[5825,5822,64,4347]

from chemical_analysis import analyze
totals,changes=analyze()
assert sum(r['n'] for r in totals)==66000
ed=[r for r in totals if r['model']=='cast' and r['mode']=='edit']
assert sum(r['new_scaffold_strict'] for r in ed)==6322
assert sum(r['new_scaffold_strict_retained'] for r in ed)==3473
for m,expected in [('cast',(1293,735)),('fixed',(1272,721))]:
    d,=[r for r in changes if r['model']==m and r['goal']=='DRD2-' and r['task']=='all' and r['seed']=='pooled' and r['subset']=='strict']
    assert (d['n'],d['below_one_hundredth'])==expected
print('Verified 66000 chemical records.')

from compare_mtl import compare
compare()

from paired_edits import pair_counts
pair_counts()
