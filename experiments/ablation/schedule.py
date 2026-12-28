"""Dispatch independent single-GPU training and evaluation jobs."""
import collections
import os
from pathlib import Path
import subprocess
import sys
import time


def query(*args):
    return subprocess.check_output(['nvidia-smi',*args,'--format=csv,noheader,nounits'],text=True)


def idle():
    used = set(query('--query-compute-apps=gpu_uuid').splitlines())
    free = set()
    for row in query('--query-gpu=uuid,utilization.gpu,memory.used').splitlines()[:2]:
        uuid, util, mem = row.split(', ')
        if uuid not in used and util == '0' and int(mem) < 512:
            free.add(uuid)
    return free


def dispatch(job, uuid):
    out = Path('runs')/job
    out.mkdir(parents=True, exist_ok=True)
    with (out/'run.log').open('a') as log:
        return subprocess.Popen([sys.executable, '-m', 'experiments.ablation.schedule', '--worker',job],
                                env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,PYTHONUNBUFFERED='1'),
                                stdout=log,stderr=subprocess.STDOUT)


def worker(job):
    out = Path('runs')/job
    if not (out/'done').exists():
        subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone',
                        '--nproc-per-node=1','--module','experiments.ablation.train','--variant',job],check=True)
    subprocess.run([sys.executable,'evaluate.py','--model',str(out)],check=True)
    (out/'evaluated').touch()


def main():
    if not Path('runs/pairs.jsonl').is_file():
        raise SystemExit('Complete prepare.py first')
    pending = collections.deque(j for j in ('base','both','alias','evidence')
                                if not (Path('runs')/j/'evaluated').exists())
    since, running, failed = {}, {}, []
    while pending or running:
        for uuid, (job,proc) in list(running.items()):
            if proc.poll() is not None:
                if proc.returncode:
                    failed.append(job)
                    print('failed', job, flush=True)
                del running[uuid]
        if failed:
            pending.clear()
        if pending:
            free = idle() - running.keys()
            now = time.monotonic()
            since = {u:since.get(u,now) for u in free}
            for u in sorted(free):
                if pending and now-since[u] >= 30:
                    job = pending.popleft()
                    print('launch',job,u,flush=True)
                    running[u] = job, dispatch(job,u)
                    del since[u]
        if pending or running:
            time.sleep(2)
    if failed:
        raise SystemExit(str(failed))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        worker(sys.argv[2])
    else:
        main()
