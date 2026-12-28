"""Compare matched local-GCC scores by task, preserving optimization clusters."""
import json
import random
from pathlib import Path

from experiments.intel.build import ROOT
from experiments.local_gcc.build import ROOT as ATT


def read(path):
    rows=list(map(json.loads,path.read_text().splitlines()))
    index={(r['task'],r['opt']):r for r in rows}
    assert len(rows)==len(index)==656
    return index


def compare():
    files=[p/'q15/predictions.jsonl' for p in (ATT,ROOT)]
    if not all(p.exists() for p in files):
        return None
    a,b=map(read,files)
    result={}
    for field in ('status','audited'):
        rng=random.Random(42)
        def passed(rows,i,j):
            return int(rows[i,'O'+str(j)][field]=='pass')
        delta=[sum(passed(b,i,j)-passed(a,i,j) for j in range(4)) for i in range(164)]
        boot=sorted(sum(rng.choices(delta,k=164))*100/656 for _ in range(10000))
        stats={}
        for name,rows in [('att',a),('intel',b)]:
            counts=[sum(passed(rows,i,j) for i in range(164)) for j in range(4)]
            stats[name]=dict(by_level=counts,total=sum(counts),pct=100*sum(counts)/656)
        result[field]=dict(**stats,intel_minus_att_pp=100*sum(delta)/656,ci95_pp=[boot[249],boot[9749]])
    path=ROOT/'comparison.json'
    path.with_suffix('.tmp').write_text(json.dumps(result,indent=2))
    path.with_suffix('.tmp').replace(path)
    return result


if __name__=='__main__':
    print(compare() or 'Waiting for both local predictions')
