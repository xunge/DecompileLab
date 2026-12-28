"""Each worker owns one physical card. Nonblocking per-model locks allow work sharing."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.scaling.scale_config import JOBS,settings
from single_gpu import wait_idle

ROOT=Path('runs/scale')
PRIORITY={
    '0':['ds13','q32','q14','q7','ds67','q3','q15','q05'],
    '1':['q05','q15','q3','ds67','q7','q14','q32','ds13'],
}


def run(key,gpu):
    out=ROOT/key
    out.mkdir(exist_ok=True)
    level_file=out/'level'
    level=int(level_file.read_text()) if level_file.exists() else 0
    while level<len(settings(key)):
        uuid=wait_idle(gpu)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,OMP_NUM_THREADS='8',
                 HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
                 PYTORCH_ALLOC_CONF='expandable_segments:True')
        print(time.ctime(),'launch',key,level,uuid,flush=True)
        with (out/'train.log').open('a') as f:
            rc=subprocess.call([sys.executable,'-u','-m','experiments.scaling.scale_train',key,str(level)],
                               env=env,stdout=f,stderr=subprocess.STDOUT)
        if rc==0 and (out/'done.json').exists():
            print(time.ctime(),'finished',key,flush=True)
            return
        if rc!=42:
            print('failure',key,rc,flush=True)
            (out/'failed').write_text(str(rc))
            return
        level+=1
        print(time.ctime(),'OOM',key,'next level',level,flush=True)
        level_file.write_text(str(level))
    (out/'failed').write_text('OOM at every level')


def main(gpu, key_filter=None):
    assert set(PRIORITY[gpu])==set(JOBS)
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/f'gpu{gpu}.lock').open('a') as device:
        fcntl.flock(device,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for key in PRIORITY[gpu]:
            if key_filter and key!=key_filter:
                continue
            with (ROOT/f'{key}.lock').open('a') as job:
                try:
                    fcntl.flock(job,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if not (ROOT/key/'done.json').exists():
                    (ROOT/key/'failed').unlink(missing_ok=True)
                    run(key,gpu)
        print('queue drained',gpu,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gpu',choices=PRIORITY)
    parser.add_argument('--only',choices=JOBS,help='Schedule just one model using the usual locks and completion checks')
    args=parser.parse_args()
    main(args.gpu,args.only)
