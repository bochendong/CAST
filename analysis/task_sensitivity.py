"""Post hoc influence analysis of the ten editing tasks using fitted models only."""
import csv
import json
from pathlib import Path
from collections import Counter

def analyze(rows):
    seeds=(36001,36002,36003)
    tasks=Counter(r['task'] for r in rows)
    assert len(tasks)==10 and set(tasks.values())=={500}
    assert len({r['cluster'] for r in rows})==4996
    result={}
    for excluded in ['none']+sorted(tasks):
        kept=[r for r in rows if r['task']!=excluded]
        paired=[[int(r['mosa_'+str(seed)]=='0')-int(r['fixed_'+str(seed)]=='0') for r in kept] for seed in seeds]
        net=[sum(p) for p in paired]
        result[excluded]={'requests_per_seed':len(kept),'paired_net_counts':net,'pp_by_seed':[round(100*x/len(kept),6) for x in net],
                          'mean_pp':round(100*sum(net)/(len(seeds)*len(kept)),6)}
    return result

if __name__=='__main__':
    with Path(__file__).with_name('editing_categories.csv').open() as f:
        print(json.dumps(analyze(list(csv.DictReader(f))),indent=2))
