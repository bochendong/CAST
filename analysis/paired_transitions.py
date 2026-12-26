"""Table 3 contrasts and paired transitions for Supplementary Section S4.4."""
import csv,json
from collections import Counter
from pathlib import Path

def analyze(rows):
    # 0 = success, 1 = valid and all property goals met but below similarity cutoff.
    runs=('36001','36002','36003')
    results={}
    for label,left,right in [('specialist vs Joint','edit','joint'),('CAST-Fixed vs Joint-24','fixed','dense'),('CAST vs CAST-Fixed','mosa','fixed')]:
        pairs=Counter((int(r[left+'_'+seed]),int(r[right+'_'+seed])) for r in rows for seed in runs)
        n=sum(pairs.values())
        assert n==15000
        net=pairs[0,1]-pairs[1,0]
        failures=sum(count*((j==1)-(i==1)) for (i,j),count in pairs.items())
        results[label]=dict(pairs=n,left_success_right_similarity_failure=pairs[0,1],
           right_success_left_similarity_failure=pairs[1,0],net_success_transitions=net,
           net_similarity_failure_difference=failures,net_both_failed=failures-net,
           transition_pp=round(100*net/n,4),failure_rate_difference_pp=round(100*failures/n,4))
    return results

if __name__=='__main__':
    with Path(__file__).with_name('editing_categories.csv').open() as f:
        print(json.dumps(analyze(list(csv.DictReader(f))),indent=2))
