"""Read paired model outputs for the main experiment. Standard library only."""
from pathlib import Path
from collections import Counter
import csv
folder=Path(__file__).resolve().parent
def rows(name):
    with (folder/name).open() as f:
        return list(csv.DictReader(f))
def pair_counts():
    data=rows('editing_categories.csv')
    assert len(data)==5000
    counts=Counter()
    for seed in [36001,36002,36003]:
        for row in data:
            def code(arm):
                k=int(row[f'{arm}_{seed}'])
                assert k in range(5)
                return 2 if k==4 else k
            counts[code('fixed'),code('mosa')]+=1
    both=counts[0,0]
    only_cast=[counts[i,0] for i in [1,2,3]]
    only_fixed=[counts[0,i] for i in [1,2,3]]
    neither=sum(v for (f,c),v in counts.items() if f and c)
    assert (both,only_cast,only_fixed,neither)==(10710,[475,288,72],[400,223,50],2782)
    assert sum(counts.values())==15000
    print('Paired editing outcomes. Rows CAST-Fixed, columns CAST.')
    print('Order: success, similarity failure, property failure, invalid')
    for i in range(4):print([counts[i,j] for j in range(4)])
    print('CAST only',sum(only_cast),'Fixed only',sum(only_fixed),
          'net',sum(only_cast)-sum(only_fixed))
    groups=sorted({x['task'] for x in data})
    gains=[sum((int(x[f'mosa_{s}'])==0)-(int(x[f'fixed_{s}'])==0)
               for x in data if x['task']==g for s in [36001,36002,36003]) for g in groups]
    assert sum(v>0 for v in gains)==9 and sum(gains)==162
    assert len(groups)==10 and dict(zip(groups,gains))['HBA:decrease+SA:decrease']==65
    for group,net in zip(groups,gains):
        n=sum(x['task']==group for x in data)*3
        assert n==1500
        print(group,net,'net',f'{net*100/n:+.2f} pp')
    sims=rows('full_similarity.csv')
    for arm,want in [('mosa',(3849,2214)),('fixed',(3811,2206))]:
        a,b=[sum(int(row[arm+'_property'])==1 and float(row[arm])>=t for row in sims) for t in (.65,.70)]
        assert (a,b)==want
        print(arm,'lost at 0.70',a-b,'of',a,f'({100*(a-b)/a:.1f}%)')
def differences():
    metrics=rows('endpoints.csv')
    def rates(arm,mode):
        subset=sorted((r for r in metrics if r['model']==arm), key=lambda r:r['seed'])
        assert [r['seed'] for r in subset]==['36001','36002','36003']
        return [100*int(r[mode+'_strict_successes'])/int(r[mode+'_requests']) for r in subset]
    for mode,reference in [('generation','denovo'),('editing','edit')]:
        baseline=rates(reference,mode)
        yield [[v-b for v,b in zip(rates(m,mode),baseline)] for m in ['joint','dense','fixed','cast']]
if __name__=='__main__':pair_counts()
