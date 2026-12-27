"""Durable barriers: eight completed exports -> eight evals -> two full epochs -> two evals."""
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
from scale_config import JOBS

ROOT=Path('runs/scale')
FIRST=('q32','q14','ds67','q7','q3','q15','ds13','q05')
LAST=('ds67-full','q7-full')
assert set(FIRST)==set(JOBS)
WIDTH={'ds13':24,'q05':24,'q15':24,'q3':16,'ds67':12,'q7':12,'q14':12,'q32':8}


def completed(key):
    folder=ROOT/key
    try:
        data=json.loads((folder/'done.json').read_text())
        return (data['step']==data['steps']==6677 and data['examples']==213642 and
                data['name']==JOBS[key.split('-')[0]][0] and
                (key not in LAST or data['mode']=='full') and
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
        return subprocess.call([sys.executable,'-u',script,*args],env=env,stdout=f,stderr=subprocess.STDOUT)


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
                rc=launch(gpu,key,'scale_eval.py',[key,str(width)],'eval.log')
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
        rc=launch(gpu,key,'large_train.py',args,'train.log')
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


def main():
    with (ROOT/'after.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stage('waiting_for_eight_exports')
        while not all(map(completed,FIRST)):
            time.sleep(30)
        stage('evaluating_eight')
        evaluate_all(FIRST)
        report(FIRST)
        stage('full_training')
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(train_one,['0','1'],LAST))
        assert all(map(completed,LAST))
        stage('evaluating_both_full')
        evaluate_all(LAST)
        report(FIRST+LAST)
        stage('complete')


if __name__=='__main__':
    main()
