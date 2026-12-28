"""Evaluate the seven ready exports on GPU 1 while GPU 0 finishes Qwen 32B."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from single_gpu import wait_idle
from experiments.scaling.scale_config import JOBS, FULL_MODELS, FULL_KEYS

ROOT=Path('runs/scale')
FIRST=('q32','q14','ds67','q7','q3','q15','ds13','q05')
READY=('ds67','ds13','q05','q15','q3','q7','q14')
assert set(READY)==set(FIRST)-{'q32'}
LAST=('ds67-full','q7-full')
assert set(FIRST)==set(JOBS)
WIDTH={'ds13':24,'q05':24,'q15':24,'q3':16,'ds67':12,'ds67i':12,'q7':12,'q14':12,'q32':8}


def completed(key):
    folder=ROOT/key
    try:
        data=json.loads((folder/'done.json').read_text())
        return (data['step']==data['steps']==6677 and data['examples']==213642 and
                data['name']==(FULL_MODELS[key[:-5]] if key in FULL_KEYS else JOBS[key][0]) and
                (key not in FULL_KEYS or data['mode']=='full') and
                any((folder/'final').glob('*.safetensors')))
    except (FileNotFoundError,json.JSONDecodeError):
        return False


def scored(key):
    path=ROOT/key/'scores.json'
    if not path.is_file():
        return False
    results=json.loads(path.read_text())
    return all(sum(results[field][k].values())==size
               for field in ('status','audited')
               for k,size in zip(['all','O0','O1','O2','O3'],[656,164,164,164,164]))


def stage(name):
    print(time.ctime(),name,flush=True)
    (ROOT/'stage.tmp').write_text(name+'\n')
    (ROOT/'stage.tmp').replace(ROOT/'stage')


def launch(gpu,key,script,args,log):
    uuid=wait_idle(gpu)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,HF_HUB_OFFLINE='1',
             TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='6',
             PYTORCH_ALLOC_CONF='expandable_segments:True')
    print(time.ctime(),gpu,key,script,args,flush=True)
    out=ROOT/key
    out.mkdir(exist_ok=True)
    with (out/log).open('a') as f:
        return subprocess.call([sys.executable,'-u','-m',script,*args],env=env,stdout=f,stderr=subprocess.STDOUT)


def evaluate_all(keys,gpus=('0','1')):
    jobs=queue.Queue()
    for k in keys:
        assert completed(k)
        if not scored(k):
            jobs.put(k)
    def worker(gpu):
        while True:
            try:
                key=jobs.get_nowait()
            except queue.Empty:
                return
            width=WIDTH[key.split('-')[0]]
            while True:
                rc=launch(gpu,key,'experiments.scaling.scale_eval',[key,str(width)],'eval.log')
                if rc==42 and width>1:
                    width=max(1,width//2)
                    continue
                if rc or not scored(key):
                    raise RuntimeError((key,'eval',rc))
                break
    with ThreadPoolExecutor(len(gpus)) as pool:
        list(pool.map(worker,gpus))
    assert all(map(scored,keys))


def train_one(gpu,key):
    if completed(key):
        return
    base=key.split('-')[0]
    for args in ([base],[base,'--small']):
        rc=launch(gpu,key,'experiments.full_tuning.large_train',args,'train.log')
        if rc==42:
            continue
        if rc or not completed(key):
            raise RuntimeError((key,'training',rc))
        return
    raise RuntimeError((key,'out of memory'))


def report(keys):
    result={}
    for key in keys:
        out=ROOT/key
        done=json.loads((out/'done.json').read_text())
        scores=json.loads((out/'scores.json').read_text())
        result[key]={'training':done,'scores':scores}
        print(key,done['mode'],scores['status']['all'],scores['audited']['all'],flush=True)
    if len(keys)>8:
        for k in ('ds67','q7'):
            old,new=(result[id]['training'] for id in (k,k+'-full'))
            assert all(old[a]==new[a] for a in ('name','seed','tokens','targets','examples','steps'))
            for field in ('status','audited'):
                sets=[]
                for suffix in ('','-full'):
                    rows=[json.loads(line) for line in (ROOT/(k+suffix)/'predictions.jsonl').read_text().splitlines()]
                    sets.append({(r['task'],r['opt']) for r in rows if r[field]=='pass'})
                a,b=sets
                result[k+'-full'][field+'_comparison']=dict(lora_only=len(a-b),full_only=len(b-a),
                    difference_pp=(len(b)-len(a))*100/656)
    (ROOT/'comparison.json').write_text(json.dumps(result,indent=2))


def gpu1_lane():
    # The first ds67 process predates this controller. Adopt its output in place.
    while not scored('ds67') and subprocess.run(
            ['tmux','has-session','-t','=early-eval'],capture_output=True).returncode==0:
        time.sleep(5)
    evaluate_all(READY,gpus=('1',))
    report(READY)
    stage('deepseek_full_on_gpu1')
    train_one('1','ds67-full')


def gpu0_lane():
    while not completed('q32'):
        time.sleep(30)
    evaluate_all(('q32',),gpus=('0',))
    while not all(map(scored,READY)):
        time.sleep(15)
    train_one('0','q7-full')


def main():
    with (ROOT/'after.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stage('evaluating_seven_on_gpu1')
        with ThreadPoolExecutor(2) as pool:
            jobs=[pool.submit(fn) for fn in (gpu1_lane,gpu0_lane)]
            for job in jobs:
                job.result()
        assert all(map(scored,FIRST))
        report(FIRST)
        assert all(map(completed,LAST))
        stage('evaluating_both_full')
        evaluate_all(LAST)
        report(FIRST+LAST)
        stage('complete')


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='action')
    for action,keys in [('train',FULL_KEYS),('eval',FIRST+FULL_KEYS)]:
        cmd=commands.add_parser(action)
        cmd.add_argument('--gpu',required=True,choices=['0','1'])
        cmd.add_argument('keys',nargs='+',choices=keys)
    commands.add_parser('report')
    args=parser.parse_args()
    if args.action=='train':
        for key in args.keys:
            train_one(args.gpu,key)
    elif args.action=='eval':
        evaluate_all(args.keys,gpus=(args.gpu,))
    elif args.action=='report':
        if not all(completed(k) and scored(k) for k in FIRST+LAST):
            parser.error('All ten models must be scored before paired comparison')
        report(FIRST+LAST)
    else:
        main()


if __name__=='__main__':
    cli()
