"""One isolated ds67i-full experiment using the standard single-GPU scheduler."""
import argparse
import fcntl
from pathlib import Path
import time

from experiments.addons.run import dispatch

ROOT=Path('runs/source_norm')
JOB='ds67i-full'


def worker(stage,batch):
    import torch
    try:
        if stage=='train':
            from experiments.source_norm import data
            from experiments.full_tuning.large_train import main
            main('ds67i',batch==1,root=ROOT,training_data=data)
        else:
            from experiments.local_gcc.build import DATA
            from experiments.scaling.scale_eval import run
            options={} if stage=='official' else dict(benchmark=DATA,output=ROOT/JOB/'local')
            run(JOB,batch,root=ROOT,**options)
    except torch.cuda.OutOfMemoryError:
        import traceback
        traceback.print_exc()
        raise SystemExit(42)


def launch(gpu):
    for name in ('joint.json','joint.bin'):
        if not (ROOT/name).is_file():
            raise RuntimeError('missing '+name)
    # Hold the previous controller lock through training and both evaluations.
    # This prevents a race in the 30 s gap between another job's stages.
    previous=Path('runs/addons')/('iq-full' if gpu=='0' else 'seed-full')/'run.lock'
    with (ROOT/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if previous.exists():
            print(time.ctime(),'waiting for',previous,flush=True)
            prior=previous.open('a')
            fcntl.flock(prior,fcntl.LOCK_EX)
        dispatch('ds67i',gpu,root=ROOT,runner='experiments.source_norm.run',prerequisites=())
        from experiments.source_norm.compare import report
        report()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key',choices=['ds67i'])
    p.add_argument('gpu',choices=['0','1'])
    p.add_argument('--stage',choices=['train','official','local'])
    p.add_argument('--batch',type=int,default=4)
    a=p.parse_args()
    if a.stage:
        worker(a.stage,a.batch)
    else:
        launch(a.gpu)
