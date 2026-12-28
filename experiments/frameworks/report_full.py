"""Export aligned per-case statuses, model checksums and paired uncertainty."""
import csv
import hashlib
import json
from pathlib import Path

from experiments.frameworks.full_compare import ROOT, ENGINES, EXTRA, summary


def export():
    engines=ENGINES+EXTRA
    results=Path('results')
    results.mkdir(exist_ok=True)
    scores=dict(original=summary(engines),audited=summary(engines,audited=True))
    records={}
    hashes={}
    for engine in engines:
        out=ROOT/engine
        for path in sorted(out.glob('*.safetensors')):
            with path.open('rb') as f:
                hashes[str(path)]=hashlib.file_digest(f,'sha256').hexdigest()
        for name in ('predictions','audited'):
            data=(out/(name+'.jsonl')).read_bytes()
            rows=[json.loads(x) for x in data.splitlines()]
            for row in rows:
                k=row['task'],row['opt']
                records.setdefault(k,{})[engine+'_'+name]=row['status']
            hashes[str(out/(name+'.jsonl'))]=hashlib.sha256(data).hexdigest()
    with (results/'base-full-cases.csv').open('w') as f:
        header=list(records[0,'O0'])
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['task','opt']+header)
        for key,status in sorted(records.items()):
            w.writerow([*key,*[status[h] for h in header]])
    (results/'base-full.json').write_text(json.dumps(scores,indent=2)+'\n')
    (results/'base-full.sha256').write_text(''.join(f'{h}  {p}\n' for p,h in hashes.items()))
    for k,v in scores['original']['results'].items():
        a=scores['audited']['results'][k]
        print(k,round(v['seconds']/60,2),round(v['tps']),round(v['peak_gib'],2),
              v['status'],v['by_level'],a['status'],a['by_level'])


if __name__=='__main__':
    export()
