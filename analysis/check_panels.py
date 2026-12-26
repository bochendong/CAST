"""Check two local JSONL request files against the ordered test panel digests."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
def check(mode,path,record):
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=record['sha256']:
        raise ValueError(f'{mode} file differs in content or ordering')
    rows=[json.loads(x) for x in data.splitlines()]
    assert len(rows)==len(set(r['condition_id'] for r in rows))==record['requests']
    assert all([m['role'] for m in r['messages']]==['system','user'] for r in rows)
    if mode=='denovo':
        def subset(r):
            return '+'.join(sorted(c['property'] for c in json.loads(r['messages'][1]['content'])['conditions']))
        assert Counter(map(subset,rows))==record['property_subsets']
    else:
        assert Counter(r['task_key'] for r in rows)==record['tasks']
    print(mode,len(rows),'ordered requests verified')
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('denovo',type=Path)
    ap.add_argument('edit',type=Path)
    files=ap.parse_args()
    audit=json.loads(Path(__file__).with_name('panel_audit.json').read_text())
    for mode,path in vars(files).items():
        check(mode,path,audit[mode])
