"""Paired HumanEval comparison. Resample tasks, keeping their four GCC levels together."""
import json
from pathlib import Path

import numpy as np

ROOT=Path('runs/source_norm')
JOB='ds67i-full'


def load(folder,field):
    rows=[json.loads(line) for line in (folder/'predictions.jsonl').read_text().splitlines()]
    cases={(r['task'],r['opt']):r[field]=='pass' for r in rows}
    assert len(rows)==len(cases)==656
    matrix=np.array([[cases[i,f'O{j}'] for j in range(4)] for i in range(164)],dtype=np.int32)
    scores=json.loads((folder/'scores.json').read_text())
    assert matrix.sum()==scores[field]['all'].get('pass',0)
    return matrix


def paired(old,new):
    diff=new-old
    task_means=diff.mean(axis=1)*100
    rng=np.random.default_rng(42)
    boot=rng.choice(task_means,size=(10000,len(task_means)),replace=True).mean(axis=1)
    table={}
    for j,name in enumerate(['O0','O1','O2','O3','all']):
        which=slice(None) if name=='all' else j
        delta=diff[:,which]
        table[name]=dict(baseline=int(old[:,which].sum()),joint=int(new[:,which].sum()),
                         cases=delta.size,gains=int((delta>0).sum()),losses=int((delta<0).sum()),
                         delta_pp=round(float(delta.mean()*100),4))
    table['all']['paired_task_bootstrap_95pct_pp']=np.quantile(boot,[.025,.975]).round(4).tolist()
    return table


def report():
    results={}
    for bench,baseline,variant in [('official',Path('runs/scale')/JOB,ROOT/JOB),
                                   ('local',Path('runs/local_gcc')/JOB,ROOT/JOB/'local')]:
        results[bench]={f:paired(load(baseline,f),load(variant,f)) for f in ('status','audited')}
    (ROOT/'comparison.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    report()
