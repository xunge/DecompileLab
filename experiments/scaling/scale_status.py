"""Offline progress and ETA, derived only from completed optimizer steps."""
from pathlib import Path
import json
from experiments.scaling.scale_config import JOBS, FULL_MODELS, FULL_KEYS

root=Path('runs/scale')
for key in [*JOBS,*FULL_KEYS]:
    name=FULL_MODELS[key[:-5]] if key in FULL_KEYS else JOBS[key][0]
    folder=root/key
    print(f'{key:10} {name:34}',end=' ')
    if (folder/'failed').exists():
        print('failed', (folder/'failed').read_text())
    elif (folder/'done.json').exists():
        scores=folder/'scores.json'
        if scores.exists():
            data=json.loads(scores.read_text())
            print('pass',data['status']['all'].get('pass',0),'audited',data['audited']['all'].get('pass',0))
        else:
            print('training complete, evaluation pending or in progress')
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
