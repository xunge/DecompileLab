"""Recount per-task results, cross-check the scheduler files, and export a stable snapshot."""
from collections import Counter
from pathlib import Path
import csv
import json
from experiments.full_tuning.after_scale import FIRST,FULL_KEYS,ROOT,completed,scored


def export(keys, prefix):
    levels=['O0','O1','O2','O3']
    cases={(i,opt):[] for i in range(164) for opt in levels}
    results=[]
    for key in keys:
        assert completed(key) and scored(key)
        folder=ROOT/key
        info=json.loads((folder/'done.json').read_text())
        expected=json.loads((folder/'scores.json').read_text())
        rows=[json.loads(line) for line in (folder/'predictions.jsonl').read_text().splitlines()]
        assert len(rows)==656 and {(r['task'],r['opt']) for r in rows}==cases.keys()
        for row in rows:
            cases[row['task'],row['opt']].extend([row['status'],row['audited']])
        record={'key':key,'name':info['name'],'mode':info['mode']}
        for field in ['status','audited']:
            for level in ['all']+levels:
                counter=Counter(x[field] for x in rows if level=='all' or level==x['opt'])
                assert dict(counter)==expected[field][level]
                record[field+'_'+level]=counter['pass']
            record[field+'_pct']=round(100*record[field+'_all']/656,2)
        results.append(record)
    results.sort(key=lambda x:-x['status_all'])
    with Path(prefix+'.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(results)
    with Path(prefix+'-cases.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['task','optimization']+[k+'_'+field for k in keys for field in ['status','audited']])
        for (i,opt),values in sorted(cases.items()):
            w.writerow([i,opt,*values])


if __name__=='__main__':
    keys=[k for k in FIRST+FULL_KEYS if completed(k) and scored(k)]
    if not keys:
        raise SystemExit('No complete evaluations')
    export(keys,'results/scale-current')
    print('Exported:', *keys)
    print('Pending:', *(k for k in FIRST+FULL_KEYS if k not in keys))
