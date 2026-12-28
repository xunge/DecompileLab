"""Recompile cached candidates with the same GCC options and Intel disassembly."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from prepare import compile_pair

ROOT=Path('runs/intel')
PAIRS=ROOT/'candidates.jsonl'


def convert(line):
    old=json.loads(line)
    for _ in range(3):
        new=compile_pair((old['key'],old['name'],old['src']),intel=True)
        if new:
            assert new['opt']==old['opt']
            return json.dumps(new)+'\n'
    raise RuntimeError(old['key'])


def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    tmp=PAIRS.with_suffix('.tmp')
    n=0
    with open('runs/pairs.jsonl') as src, tmp.open('w') as out, ProcessPoolExecutor(40) as pool:
        while chunk:=list(islice(src,8192)):
            out.writelines(pool.map(convert,chunk,chunksize=8))
            n+=len(chunk)
            out.flush()
            print(n,flush=True)
    assert n==216985
    tmp.replace(PAIRS)


if __name__=='__main__':
    main()
