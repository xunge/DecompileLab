"""Run one base job on one physical GPU after 30 s with no compute users."""
import os
import subprocess
import sys
import time


def query(gpu, what):
    return subprocess.check_output(['nvidia-smi','-i',gpu,'--query-'+what,
                                    '--format=csv,noheader,nounits'],text=True).strip()


def wait_idle(gpu):
    uuid=query(gpu,'gpu=uuid')
    if not uuid.startswith('GPU-') or '\n' in uuid:
        raise ValueError('please select one GPU')
    since=None
    while True:
        busy=query(uuid,'compute-apps=pid')
        used,util=map(int,query(uuid,'gpu=memory.used,utilization.gpu').split(','))
        now=time.monotonic()
        # Exclude display-only Xorg footprint.
        if busy or used>=512 or util>2:
            since=None
        elif since is None:
            print('checking idle',uuid,flush=True)
            since=now
        elif now-since>=30:
            return uuid
        time.sleep(2)


if __name__=='__main__':
    if sys.argv[1] not in ('torch','colossal','master','liger','accelerate','deepspeed'):
        raise SystemExit('unknown base engine')
    uuid=wait_idle(os.environ.get('BASE_GPU','0'))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,OMP_NUM_THREADS='8',
             TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1')
    command=[sys.executable,'-u']
    if sys.argv[1] in ('colossal','deepspeed'):
        command+=['-m','torch.distributed.run','--standalone','--nproc-per-node=1']
        command.append('--module')
    else:
        command.append('-m')
    command+=['experiments.frameworks.base_gpu',*sys.argv[1:]]
    os.execve(sys.executable,command,env)
