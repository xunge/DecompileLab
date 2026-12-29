"""One persistent worker per model, one physical GPU per subprocess."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.addons.download import ROOT, REPOS
from single_gpu import wait_idle


def worker(key,stage,batch):
    import torch
    try:
        if stage=='train':
            from experiments.full_tuning.large_train import main
            main(key,batch==1,root=ROOT,addon=True)
        else:
            from experiments.scaling.scale_eval import run
            from experiments.local_gcc.build import DATA
            job=key+'-full'
            if stage=='official':
                run(job,batch,root=ROOT)
            else:
                run(job,batch,root=ROOT,benchmark=DATA,output=ROOT/job/'local')
    except torch.cuda.OutOfMemoryError:
        import traceback
        traceback.print_exc()
        raise SystemExit(42)


def dispatch(key,gpu,*,root=ROOT,runner='experiments.addons.run',prerequisites=None):
    if prerequisites is None:
        prerequisites=[('download',root/(key+'.verified')),('cache',root/key/'data.json')]
    folder=root/(key+'-full')
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for suffix,marker in prerequisites:
            print(time.ctime(),'waiting',marker,flush=True)
            while not marker.exists():
                status=root/f'{key}-{suffix}.exit'
                if status.exists() and status.read_text().strip()!='0':
                    raise RuntimeError(f'{suffix} failed, see {key}-{suffix}.log')
                time.sleep(10)
        for stage,marker in [('train','done.json'),('official','scores.json'),('local','local/scores.json')]:
            if (folder/marker).exists():
                continue
            for batch in ([4,1] if stage=='train' else [12,6,3,1]):
                uuid=wait_idle(gpu)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,HF_HUB_OFFLINE='1',
                         OMP_NUM_THREADS='6',TOKENIZERS_PARALLELISM='false',
                         PYTORCH_ALLOC_CONF='expandable_segments:True')
                print(time.ctime(),key,gpu,stage,batch,flush=True)
                with (folder/(stage+'.log')).open('a') as log:
                    rc=subprocess.call([sys.executable,'-u','-m',runner,key,gpu,
                                        '--stage',stage,'--batch',str(batch)],env=env,
                                       stdout=log,stderr=subprocess.STDOUT)
                if rc==42:
                    continue
                if rc or not (folder/marker).exists():
                    raise RuntimeError((stage,rc))
                break
            else:
                raise RuntimeError(f'{key} {stage} out of memory')
        print(time.ctime(),key,'complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key',choices=REPOS)
    p.add_argument('gpu',choices=['0','1'])
    p.add_argument('--stage',choices=['train','official','local'])
    p.add_argument('--batch',type=int,default=4)
    args=p.parse_args()
    if args.stage:
        worker(args.key,args.stage,args.batch)
    else:
        dispatch(args.key,args.gpu)
