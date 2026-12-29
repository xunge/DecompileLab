"""Apply source normalization in original pair order on CPU only."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import json
from pathlib import Path
import sys

from experiments.source_norm.normalize import ROOT,Normalizer,header


def init(path):
    global norm
    norm=Normalizer(path)


def transform(line):
    pair=json.loads(line)
    symbols={}
    src,status=norm.normalize(pair['src'],symbols)
    return json.dumps([pair['key'],src,status,symbols],ensure_ascii=False)+'\n',status


def main(jobs):
    path=ROOT/'headers.pch'
    header(path)
    stats=Counter()
    tmp=ROOT/'mapped.tmp'
    with ProcessPoolExecutor(jobs,initializer=init,initargs=(path,)) as pool, \
            Path('runs/pairs.jsonl').open() as lines,tmp.open('w') as out:
        while batch:=list(islice(lines,8192)):
            for row,status in pool.map(transform,batch,chunksize=48):
                out.write(row)
                stats[status]+=1
            out.flush()
            print(sum(stats.values()),stats,flush=True)
    assert sum(stats.values())==216985
    tmp.replace(ROOT/'mapped.jsonl')


if __name__=='__main__':
    main(int(sys.argv[1]) if len(sys.argv)>1 else 20)
