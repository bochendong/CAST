"""Recompute molecular novelty and changes from anonymized per-output records."""
from pathlib import Path
from collections import defaultdict
import json,csv,hashlib,gzip
import numpy as np
here=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def save(name,rows):
    with (here/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def rate(n,d):return 100*n/d if d else None
def summarize(rows):
    valid=[(s,x) for _,s,x in rows if x is not None]
    strict=[x for s,x in valid if s]
    assert all(not s for _,s,d in rows if d is None)
    flags=defaultdict(set)
    for s,x in valid:flags[x[0]].add(tuple(x[1:4]))
    assert all(len(k)==1 for k in flags.values())
    v=len(valid);a=[x for s,x in valid]
    metrics=dict(n=len(rows),valid=v,strict=len(strict),distinct=len(flags),
                 new=sum(x[1] for x in a),new_conn=sum(x[2] for x in a),
                 nonempty=sum(x[3]>=0 for x in a),new_scaffold=sum(x[3]==1 for x in a),
                 new_strict=sum(x[1] for x in strict),new_distinct=len({x[0] for x in a if x[1]}),
                 new_scaffold_strict=sum(x[3]==1 for x in strict))
    for tag,num,den in [('novel','new','valid'),('novel_conn','new_conn','valid'),('scaffold','new_scaffold','nonempty'),
                        ('novel_success','new_strict','n'),('novel_among_success','new_strict','strict'),
                        ('unique_novel','new_distinct','distinct'),('new_scaffold_success','new_scaffold_strict','n')]:
        metrics[tag+'_pct']=rate(metrics[num],metrics[den])
    if len(a[0])==6:
        metrics['new_scaffold_strict_retained']=sum(x[3]==1 and x[4]==1 for x in strict)
        metrics['new_scaffold_strict_changed']=sum(x[3]==1 and x[4]==0 for x in strict)
        metrics['new_scaffold_strict_empty_source']=sum(x[3]==1 and x[4]<0 for x in strict)
        for tag,l in [('valid',a),('strict',strict)]:
            eligible=[x[4] for x in l if x[4]>=0]
            metrics[tag+'_scaffold_denom']=len(eligible)
            metrics[tag+'_retained']=sum(eligible)
            metrics[tag+'_retained_pct']=rate(sum(eligible),len(eligible))
    return metrics
def analyze():
    ep=list(csv.DictReader((here/'endpoints.csv').open()))
    summary=read(here/'chemical_manifest.json')
    master=[];counts=[];changes=[];series=defaultdict(list)
    prior={}
    for name,v in sorted(summary['runs'].items()):
        m,s,mode=name.split('_',2); seed=int(s)
        p=here/(name+'.json.gz')
        assert hashlib.sha256(p.read_bytes()).hexdigest()==v['sha256']
        with gzip.open(p,'rt') as f:rows=json.load(f)
        e=next(x for x in ep if x['model']==m and int(x['seed'])==seed)
        prefix='editing' if mode=='edit' else 'generation'
        assert e['results_sha256']==v['endpoint']
        assert len(rows)==int(e[prefix+'_requests'])
        assert sum(r[1] for r in rows)==int(e[prefix+'_strict_successes'])
        groups=[str(k) for k,s,d in rows]
        assert groups==prior.setdefault(mode,groups)
        h=dict(model=m,seed=seed,mode=mode)
        totals=summarize(rows)
        for metric,source in [('new','novel'),('distinct','unique'),('n','n'),('valid','valid'),('strict','strict')]:
            assert totals[metric]==v[source]
        master.append({**h,**totals})
        for k in sorted(set(groups)):
            sub=[r for r in rows if str(r[0])==k]
            assert len(sub)==(500 if mode=='edit' else 1000)
            counts.append({**h,'group':k,**summarize(sub)})
        if mode!='edit':continue
        for task,hit,d in rows:
            if d is None:continue
            assert set(d[5])==set(p.replace(':increase','+').replace(':decrease','-') for p in task.split('+'))
            if hit:assert all(x>0 if k.endswith('+') else x<0 for k,x in d[5].items())
            for k,x in d[5].items():
                for subset in (['valid','strict'] if hit else ['valid']):
                    for lab in (str(seed),'pooled'):
                        for taskgroup in (task,'all'):
                            series[m,lab,taskgroup,subset,k].append(x)
    for (m,seed,task,subset,k),values in sorted(series.items()):
        q1,md,q3=np.percentile(values,[25,50,75]);vv=np.array(values)
        changes.append(dict(model=m,seed=seed,task=task,subset=subset,goal=k,n=len(vv),q25=q1,median=md,q75=q3,
                            median_absolute=np.median(abs(vv)),correct=int(((1 if k.endswith('+') else -1)*vv>0).sum()),
                            below_one_hundredth=int((np.round(abs(vv),12)<.01).sum()) if k in ['GSK3B+','DRD2-'] else ''))
    assert len(master)==12
    edit=[x for x in master if x['mode']=='edit']
    save('generation_novelty.csv',[x for x in master if x['mode']=='de_novo'])
    save('edit_novelty.csv',edit)
    save('change_summary.csv',changes)
    for mode in ('de_novo','edit'):
        save(mode+'_by_group.csv',[x for x in counts if x['mode']==mode])
    for mode in ('de_novo','edit'):
        for m in ('cast','fixed'):
            xs=[x for x in master if x['mode']==mode and x['model']==m]
            print(mode,m,'n valid',sum(r['valid'] for r in xs))
            for k in xs[0]:
                if k.endswith('_pct'):
                    vs=[r[k] for r in xs];print(k,round(np.mean(vs),4),round(np.std(vs,ddof=1),4))
    for x in changes:
        if x['model']=='cast' and x['seed']=='pooled' and x['task']=='all':
            print(x['subset'],x['goal'],x['n'],*[round(x[k],6) for k in ['q25','median','q75']],x['below_one_hundredth'])
    return master,changes
if __name__=='__main__':analyze()
