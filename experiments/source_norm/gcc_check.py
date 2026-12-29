"""Independent GCC syntax check with the same standard and headers as prepare.py."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import subprocess
import tempfile
from pathlib import Path

from prepare import PRELUDE
from experiments.source_norm.normalize import ROOT

FLAGS=['gcc','-std=gnu11','-Werror=implicit-function-declaration','-Werror=implicit-int',
       '-fcf-protection=branch','-fkeep-static-functions','-fkeep-inline-functions']


def check(item):
    header,line=item
    key,src,status=json.loads(line)
    if status!='normalized':
        return
    result=subprocess.run(FLAGS+['-include',header,'-x','c','-fsyntax-only','-'],input=src,
                          capture_output=True,text=True,timeout=10)
    if result.returncode:
        return key,result.stderr[:600]


def main():
    failures={}
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'common.h'
        path.write_text(PRELUDE)
        subprocess.run(FLAGS+['-x','c-header',str(path),'-o',str(path)+'.gch'],check=True)
        with ProcessPoolExecutor(24) as pool,(ROOT/'transformed.jsonl').open() as rows:
            total=0
            while batch:=list(islice(rows,8192)):
                for failed in pool.map(check,((str(path),line) for line in batch),chunksize=24):
                    if failed:
                        failures[failed[0]]=failed[1]
                total+=len(batch)
                print(total,len(failures),flush=True)
    assert total==216985
    (ROOT/'gcc_failures.json').write_text(json.dumps(failures,indent=2))


if __name__=='__main__':
    main()
