"""Generate the Intel counterpart to the local linked AT&T benchmark."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from experiments.local_gcc.build import DATA, rebuild
from experiments.intel.build import ROOT

BENCH=ROOT/'benchmark.json'


def pair(row):
    assert rebuild(row)==row, 'Local GCC AT&T output changed'
    new=rebuild(row,intel=True)
    assert len(new['input_asm_prompt'].splitlines())==len(row['input_asm_prompt'].splitlines())
    return new


def main():
    rows=json.loads(DATA.read_text())
    assert len(rows)==656
    ROOT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(5) as pool:
        new=list(pool.map(pair,rows))
    BENCH.with_suffix('.tmp').write_text(json.dumps(new))
    BENCH.with_suffix('.tmp').replace(BENCH)
    print('verified',len(new))


if __name__=='__main__':
    main()
