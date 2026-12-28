"""Run the three full base epochs and a common evaluator serially on GPU 0."""
import argparse
from collections import Counter
from itertools import combinations
import json
import os
from pathlib import Path
import random
import subprocess
import time

from single_gpu import wait_idle

ROOT = Path('runs/full')
ENGINES = ('colossal','master','torch')
EVAL_PY = '.venv/bin/python'
NATIVE_PY = '.venv-torch/bin/python'


EXTRA = ('liger','accelerate','deepspeed')


def run(engine, gpu='0'):
    out = ROOT/engine
    python = EVAL_PY if engine=='colossal' else NATIVE_PY
    if engine in EXTRA:
        python = '.venv-extra/bin/python'
    env = dict(os.environ,BASE_GPU=gpu,CUDA_VISIBLE_DEVICES=gpu,HF_HUB_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='8')
    if not (out/'metrics.json').exists():
        with (ROOT/f'{engine}.log').open('a') as f:
            subprocess.run([python,'single_gpu.py',engine,'--epoch','--warmup','0',
                            '--seed','42','--out',str(out)],env=env,stdout=f,
                           stderr=subprocess.STDOUT,check=True)
    assert json.loads((out/'metrics.json').read_text())['examples']==213642
    if not (out/'scores.json').exists():
        env['CUDA_VISIBLE_DEVICES']=wait_idle(gpu)
        with (ROOT/f'{engine}-eval.log').open('a') as f:
            subprocess.run([EVAL_PY,'-u','evaluate.py','--model',str(out)],
                           env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    print(engine,(out/'scores.json').read_text(),flush=True)


def summary(engines=ENGINES, audited=False):
    report={}
    passed={}
    workload=None
    for engine in engines:
        out=ROOT/engine
        info=json.loads((out/'metrics.json').read_text())
        assert (info['seed'],info['steps'],info['examples'],info['tokens'],info['targets'])==(
            42,6677,213642,142474583,29292937)
        steps=[json.loads(x) for x in (out/'steps.jsonl').read_text().splitlines()]
        schedule=[(x['step'],x['tokens'],x['targets']) for x in steps]
        assert len(schedule)==6677 and (workload is None or schedule==workload)
        workload=schedule
        filename='audited.jsonl' if audited else 'predictions.jsonl'
        rows=[json.loads(x) for x in (out/filename).read_text().splitlines()]
        levels=['O0','O1','O2','O3']
        keys={(i,o) for i in range(164) for o in levels}
        assert len(rows)==656 and {(x['task'],x['opt']) for x in rows}==keys
        passed[engine]={(x['task'],x['opt']) for x in rows if x['status']=='pass'}
        info.update(status=Counter(x['status'] for x in rows),
                    by_level=Counter(o for i,o in passed[engine]),
                    pass_at_1=len(passed[engine])/656)
        report[engine]=info
    # Resample tasks, preserving all four optimization levels as a cluster.
    diffs={}
    rng=random.Random(42)
    for a,b in combinations(engines,2):
        left,right=passed[a],passed[b]
        delta=[sum(int((i,o) in left)-int((i,o) in right) for o in levels) for i in range(164)]
        boot=sorted(sum(rng.choices(delta,k=164))/656 for _ in range(10000))
        diffs[a+' minus '+b]=dict(only_left=len(left-right),only_right=len(right-left),
                                  difference=sum(delta)/656,ci95=[boot[249],boot[9749]])
    return dict(results=report,paired=diffs)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--wait-first',action='store_true')
    p.add_argument('--summary-only',action='store_true')
    p.add_argument('--gpu',choices=['0','1'],default='0')
    p.add_argument('--jobs',nargs='+',choices=ENGINES+EXTRA,default=ENGINES)
    args=p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    if args.wait_first:
        while not (ROOT/'colossal.exit').exists():
            time.sleep(10)
    if not args.summary_only:
        for engine in args.jobs:
            print('starting',engine,time.ctime(),flush=True)
            run(engine,args.gpu)
    print(json.dumps(summary(args.jobs),indent=2))
