"""Offline progress and ETA, derived only from completed optimizer steps."""
from pathlib import Path
import json
from experiments.scaling.scale_config import JOBS

root=Path('runs/scale')
for key,(name,*_) in JOBS.items():
    folder=root/key
    print(f'{name:34}',end=' ')
    if (folder/'failed').exists():
        print('failed', (folder/'failed').read_text())
    elif (folder/'done.json').exists():
        print('complete',folder/'final')
    elif (folder/'config-run.json').exists():
        cfg=json.loads((folder/'config-run.json').read_text())
        log=folder/(cfg['mode']+'.jsonl')
        if not log.exists() or not log.stat().st_size:
            print('warming up')
            continue
        last=json.loads(log.read_text().splitlines()[-1])
        print(f"{cfg['mode']:6} {last['step']:4}/{cfg['steps']}  {last['tps']:7.0f} token/s  "
              f"{last['gib']:5.1f} GiB  {last['eta_hours']:.2f} h remaining")
    else:
        print('queued or loading')
