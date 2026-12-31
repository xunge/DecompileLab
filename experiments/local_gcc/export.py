"""Recount all paired benchmark results and export only scores and case statuses."""
from collections import Counter
import csv
import json
from pathlib import Path

from experiments.local_gcc.queue import BASE, KEYS, ROOT, INTEL_ROOT, INTEL


def read(folder, framework=False):
    def index(name):
        records=list(map(json.loads,(folder/name).read_text().splitlines()))
        rows={(r['task'],r['opt']):r for r in records}
        assert len(records)==656 and set(rows)=={(i,'O'+str(j)) for i in range(164) for j in range(4)}
        return rows
    rows=index('predictions.jsonl')
    score=json.loads((folder/'scores.json').read_text())
    if framework:
        audited=index('audited.jsonl')
        for k,r in rows.items():
            r['audited']=audited[k]['status']
        score={'status':score}
    for field,groups in score.items():
        for opt,counts in groups.items():
            assert Counter(r[field] for (_,o),r in rows.items() if opt in ('all',o))==counts
    return rows


EXTRA={key:Path('runs/addons')/key for key in ('iq-full','seed-full','seed-base-full')}
EXTRA['ds67i-norm']=Path('runs/source_norm/ds67i-full')


def main():
    table=[]
    cases={}
    keys=(*KEYS,INTEL,*(k for k,path in EXTRA.items() if (path/'local/scores.json').exists()))
    for key in keys:
        intel=key==INTEL
        base=key in BASE
        folder=INTEL_ROOT/'q15' if intel else Path('runs/full' if base else 'runs/scale')/key
        folder=EXTRA.get(key,folder)
        meta=json.loads((folder/('metrics.json' if base else 'done.json')).read_text())
        expected=213577 if key=='iq-full' else 213642
        assert meta['steps']==(expected+31)//32 and meta['examples']==expected
        local=read(folder/'local' if key in EXTRA else folder if intel else ROOT/key)
        official=None if intel else read(folder,base)
        record=dict(key=key,mode=meta.get('mode','full'),seconds=round(meta['seconds'],2),
                    tokens_per_second=round(meta['tps']),peak_gib=round(meta.get('gib',meta.get('peak_gib')),2))
        for name,rows in [('official',official),('local',local)]:
            for field in ('status','audited'):
                for opt in ('all','O0','O1','O2','O3'):
                    record[f'{name}_{field}_{opt}']=sum(r[field]=='pass' for (_,o),r in rows.items()
                                                       if opt in ('all',o)) if rows else ''
        record['delta_pp']=round(100*(record['local_status_all']-record['official_status_all'])/656,2) if official else ''
        for k,r in local.items():
            cases.setdefault(k,[]).extend([r['status'],r['audited']])
        table.append(record)
    with Path('results/all-models.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=table[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(sorted(table,key=lambda r:-r['local_status_all']))
    with Path('results/local-gcc-cases.csv').open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['task','opt']+[f'{k}_{s}' for k in keys for s in ('status','audited')])
        for (i,opt),values in sorted(cases.items()):
            writer.writerow([i,opt,*values])


if __name__=='__main__':
    main()
