"""Dispatch one local-GCC evaluation per idle card; leave original scores intact."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from experiments.frameworks.full_compare import ENGINES, EXTRA
from experiments.full_tuning.after_scale import FIRST, FULL_KEYS, WIDTH, completed, scored
from experiments.local_gcc.build import DATA, ROOT
from single_gpu import query

BASE = ENGINES+EXTRA
KEYS = ('liger',)+FIRST+FULL_KEYS+tuple(k for k in BASE if k!='liger')


INTEL='q15-intel'
INTEL_ROOT=Path('runs/intel')


def ready(key):
    if key==INTEL:
        return all((INTEL_ROOT/f).is_file() for f in ('qwen.json','qwen.bin','benchmark.json'))
    if key in BASE:
        return (Path('runs/full')/key/'model.safetensors').is_file()
    return completed(key)


def summary(intel=False):
    pending=[]
    tmp=ROOT/'comparison.tmp'
    with tmp.open('w') as stream:
        writer=csv.writer(stream)
        writer.writerow(['model','official_pass','local_pass','local_audited','delta_pp','O0','O1','O2','O3'])
        for key in KEYS:
            old=Path('runs/full' if key in BASE else 'runs/scale')/key/'scores.json'
            ref=json.loads(old.read_text()) if old.exists() else {}
            before=ref.get('status',ref).get('all',{}).get('pass')
            path=ROOT/key/'scores.json'
            if not path.exists():
                pending.append(key)
                writer.writerow([key,before]+['']*7)
                continue
            data=json.loads(path.read_text())
            levels=['O0','O1','O2','O3']
            for field in ('status','audited'):
                for level in ['all']+levels:
                    assert sum(data[field][level].values())==(656 if level=='all' else 164)
            raw=data['status']
            after=raw['all'].get('pass',0)
            writer.writerow([key,before,after,data['audited']['all'].get('pass',0),
                             round(100*(after-before)/656,2) if before is not None else '',
                             *(raw[k].get('pass',0) for k in levels)])
    tmp.replace(ROOT/'comparison.csv')
    if intel:
        if 'q15' in pending:
            pending.remove('q15')
            pending.insert(0,'q15')
        if not (INTEL_ROOT/'q15/scores.json').exists():
            pending.insert(0,INTEL)
    return pending


def launch(key,uuid,width):
    folder=INTEL_ROOT if key==INTEL else ROOT/key
    folder.mkdir(exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,HF_HUB_OFFLINE='1',
             TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='6',
             PYTORCH_ALLOC_CONF='expandable_segments:True')
    python='.venv/bin/python' if key in BASE else '.venv-extra/bin/python'
    print(time.ctime(),'start',key,uuid,width,flush=True)
    if key==INTEL:
        env['OMP_NUM_THREADS']='8'
        with (folder/'train.log').open('a') as log:
            return subprocess.Popen([python,'-u','-m','experiments.intel.train'],
                                    env=env,stdout=log,stderr=subprocess.STDOUT)
    with (folder/'eval.log').open('a') as log:
        return subprocess.Popen([python,'-u','-m','experiments.scaling.scale_eval',
                                 key,str(width),'--local-gcc'],env=env,
                                stdout=log,stderr=subprocess.STDOUT)


def main(intel=False):
    manifest=json.loads((ROOT/'manifest.json').read_text())
    assert hashlib.sha256(DATA.read_bytes()).hexdigest()==manifest['sha256']
    pending=summary(intel)
    running={}
    idle={}
    failures={}
    widths={k:24 if k in BASE else WIDTH[k.split('-')[0]] for k in KEYS}
    widths[INTEL]=8
    cards={g:query(g,'gpu=uuid') for g in ('0','1')}
    print(time.ctime(),'waiting for 30s idle',cards,'pending',pending,flush=True)
    while pending or running:
        for gpu,(key,proc) in list(running.items()):
            rc=proc.poll()
            if rc is None:
                continue
            del running[gpu]
            print(time.ctime(),'finished',key,rc,flush=True)
            pending=summary(intel)
            if intel and key in (INTEL,'q15') and rc==0:
                from experiments.intel.compare import compare
                compare()
            if key in pending:
                if rc==42 and widths[key]>1:
                    widths[key]//=2
                else:
                    failures[key]=failures.get(key,0)+1
        todo=[k for k in pending if failures.get(k,0)<3 and
              k not in {r[0] for r in running.values()} and ready(k)]
        if not todo and not running and all(failures.get(k,0)>=3 for k in pending):
            break
        for gpu,uuid in cards.items():
            if gpu in running:
                continue
            # Give the existing GPU 1 trainer's scheduled official evaluation priority.
            if gpu=='1' and not scored('ds67i-full') and subprocess.run(
                    ['tmux','has-session','-t','=ds67i-full'],capture_output=True).returncode==0:
                idle.pop(gpu,None)
                continue
            try:
                used,util=map(int,query(uuid,'gpu=memory.used,utilization.gpu').split(','))
                busy=query(uuid,'compute-apps=pid')
            except (subprocess.CalledProcessError,ValueError):
                idle.pop(gpu,None)
                continue
            if busy or used>=512 or util>2:
                idle.pop(gpu,None)
                continue
            now=time.monotonic()
            if now-idle.setdefault(gpu,now)>=30 and todo:
                key=todo.pop(0)
                running[gpu]=(key,launch(key,uuid,widths[key]))
                idle.pop(gpu)
        time.sleep(3)
    if pending:
        raise SystemExit(f'Unfinished: {pending}')
    print(time.ctime(),'complete',flush=True)


if __name__=='__main__':
    with (ROOT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        parser=argparse.ArgumentParser()
        parser.add_argument('--intel',action='store_true',help='Prioritize Intel Qwen training and the paired AT&T evaluation')
        main(parser.parse_args().intel)
