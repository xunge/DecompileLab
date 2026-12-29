"""Show both download and evaluation stages, even before training starts."""
import json
from experiments.addons.download import REPOS,MODELS,ROOT


def status(key):
    repo,rev=REPOS[key]
    manifest=ROOT/(key+'.json')
    model=MODELS/repo.split('/')[1]
    folder=ROOT/(key+'-full')
    stages=[]
    for suffix in ['download','cache','controller']:
        code=ROOT/f'{key}-{suffix}.exit'
        if code.exists() and code.read_text().strip()!='0':
            stages.append(f'{suffix} failed, check {code.with_suffix(".log")}')
    if not (ROOT/(key+'.verified')).exists() and manifest.exists():
        sizes={f['rfilename']:f['size'] for f in json.loads(manifest.read_text())['siblings']
               if f['rfilename'].endswith('.safetensors')}
        got=sum(f.stat().st_size for f in model.glob('*.safetensors*')
                if f.name.removesuffix('.part') in sizes)
        stages.append(f'download {got/1e9:.2f}/{sum(sizes.values())/1e9:.2f} GB, verification pending')
    elif (folder/'done.json').exists():
        stages.append('exported')
        for name,path in [('official',folder),('local',folder/'local')]:
            if (path/'scores.json').exists():
                data=json.loads((path/'scores.json').read_text())
                stages.append(name+' pass/audited '+ '/'.join(str(data[k]['all'].get('pass',0)) for k in ('status','audited')))
            elif (path/'predictions.tmp').exists():
                stages.append(f"{name} {len((path/'predictions.tmp').read_text().splitlines())}/656")
            else:
                stages.append(name+' pending')
    elif (folder/'full.jsonl').exists() and (folder/'full.jsonl').stat().st_size:
        last=json.loads((folder/'full.jsonl').read_text().splitlines()[-1])
        cfg=json.loads((folder/'config-run.json').read_text())
        stages.append(f"{last['step']}/{cfg['steps']} loss {last['loss']:.4f} {last['tps']:.0f} token/s ETA {last['eta_hours']:.2f}h")
    else:
        stages.append('waiting or loading')
    return ' | '.join(stages)


if __name__=='__main__':
    for key in REPOS:
        print(key,status(key))
