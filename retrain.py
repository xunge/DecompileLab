"""Replay one recorded recipe into an isolated directory. No implicit retries."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import shlex
import subprocess

from experiments.frameworks.full_compare import ENGINES, EXTRA
from experiments.scaling.scale_config import JOBS, FULL_KEYS
from single_gpu import wait_idle

BASE=ENGINES+EXTRA
ADDONS=('iq-full','seed-full','seed-base-full')
NORM='ds67i-norm'
KEYS=BASE+tuple(JOBS)+FULL_KEYS+('q15-intel',NORM)+ADDONS


def destination(key,root):
    if key=='q15-intel':
        return root/'intel/q15'
    if key==NORM:
        return root/'source_norm/ds67i-full'
    return root/key


def command(key,root):
    if key in BASE:
        env='.venv' if key=='colossal' else '.venv-torch' if key in ('master','torch') else '.venv-extra'
        return [env+'/bin/python','single_gpu.py',key,'--epoch','--warmup','0',
                '--seed','42','--micro','8','--out',str(root/key)]
    return ['.venv-extra/bin/python','retrain.py',key,'--worker','--tag',root.name]


def worker(key,root):
    if key in ADDONS or key==NORM:
        from experiments.full_tuning.large_train import main
        if key==NORM:
            from experiments.source_norm import data
            folder=destination(key,root).parent
            folder.mkdir(exist_ok=True)
            main('ds67i',False,root=folder,training_data=data)
        else:
            main(key[:-5],False,root=root,addon=True)
    elif key in FULL_KEYS:
        from experiments.full_tuning.large_train import main
        main(key[:-5],False,root=root)
    else:
        from experiments.scaling.scale_train import main
        if key=='q15-intel':
            from experiments.intel.train import matched_plan, ROOT
            main('q15',0,root=root/'intel',data_path=ROOT/'qwen.bin',planner=matched_plan)
        else:
            main(key,0,root=root)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('key',choices=KEYS)
    p.add_argument('--gpu',choices=['0','1'],default='0')
    p.add_argument('--tag',default='repeat1')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=p.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]+',a.tag):
        p.error('Invalid run tag')
    root=Path('runs/retrain')/a.tag
    key=a.key
    out=destination(key,root)
    if a.worker:
        if os.getenv('REPLAY_JOB')!=str(out) or key in BASE:
            p.error('Use the public launcher')
        return worker(key,root)
    cmd=command(key,root)
    print(key,'GPU',a.gpu,'output',out,shlex.join(cmd),flush=True)
    if a.dry_run:
        return
    root.mkdir(parents=True,exist_ok=True)
    with (root/(key+'.lock')).open('a') as lock, (root.parent/('gpu'+a.gpu+'.lock')).open('a') as card:
        for handle in (lock,card):
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if any((out/f).exists() for f in ('metrics.json','done.json','final','model.safetensors')):
            p.error('Output already exported or partially exported. Choose a new --tag.')
        env=dict(os.environ,BASE_GPU=a.gpu,REPLAY_JOB=str(out))
        if key not in BASE:
            env.update(CUDA_VISIBLE_DEVICES=wait_idle(a.gpu),HF_HUB_OFFLINE='1',
                       TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='6' if key in FULL_KEYS+ADDONS+(NORM,) else '8',
                       PYTORCH_ALLOC_CONF='expandable_segments:True')
        subprocess.run(cmd,env=env,check=True)


if __name__=='__main__':
    main()
