"""Read exported tensor metadata and recorded recipes, without loading checkpoints."""
import json
import math
from pathlib import Path
from safetensors import safe_open
from retrain import BASE,KEYS
from experiments.scaling.scale_config import FULL_KEYS,FULL_MODELS,settings,JOBS
from prepare import MODEL


def shapes(folder,adapter=False):
    if (folder/"pytorch_model.bin").exists() and not (folder/"model.safetensors").exists():
        import torch
        weights=torch.load(folder/"pytorch_model.bin",map_location="meta",weights_only=True,mmap=True)
        return {k:list(v.shape) for k,v in weights.items()}
    index=folder/'model.safetensors.index.json'
    mapping=json.loads(index.read_text())['weight_map'] if index.exists() and not adapter else {}
    names=set(mapping.values()) or {'adapter_model.safetensors' if adapter else 'model.safetensors'}
    result={}
    for filename in names:
        with safe_open(folder/filename,framework='numpy') as sf:
            for key in sf.keys():
                assert key not in result and (not mapping or mapping[key]==filename)
                result[key]=sf.get_slice(key).get_shape()
    assert result and (not mapping or result.keys()==mapping.keys())
    return result


def verify(key):
    base=key in BASE
    intel=key=='q15-intel'
    folder=Path('runs/intel/q15') if intel else Path('runs/full' if base else 'runs/scale')/key
    info=folder/('metrics.json' if base else 'done.json')
    if not info.exists():
        print(key,'INCOMPLETE: preserve checkpoints')
        return False
    data=json.loads(info.read_text())
    assert (data['seed'],data['steps'],data['examples'])==(42,6677,213642)
    if base:
        assert data['engine']==key and data['micro']==8 and data['warmup']==0
        name=Path(MODEL).name
    else:
        assert data['step']==6677
        if key in FULL_KEYS:
            name=FULL_MODELS[key[:-5]]
            recipe=('full',4,4096,True)
        else:
            k='q15' if intel else key
            name=JOBS[k][0]
            recipe=settings(k)[0]
            assert data['level']==0
        assert name==data['name']
        assert recipe==tuple(data[k] for k in ('mode','micro','cap','checkpointing'))
    original=Path(MODEL).parent/name
    export=folder if base else folder/'final'
    adapter=data.get('mode')=='lora'
    for directory in (original,export):
        for file in ('tokenizer.json','tokenizer_config.json'):
            assert (directory/file).stat().st_size>0
    cfg=json.loads((export/('adapter_config.json' if adapter else 'config.json')).read_text())
    tensors=shapes(export,adapter)
    expected=shapes(original)
    if adapter:
        assert Path(cfg['base_model_name_or_path'])==original
        assert (cfg['r'],cfg['lora_alpha'],cfg['lora_dropout'])==(32,64,0)
        for param,(rows,cols) in tensors.items():
            layer,part=param.removeprefix('base_model.model.').rsplit('.lora_',1)
            m,n=expected[layer+'.weight']
            assert (rows,cols)=={'A.weight':(32,n),'B.weight':(m,32)}[part]
    else:
        assert tensors==expected, (key,tensors.keys()^expected.keys())
    if not base:
        assert sum(math.prod(s) for s in tensors.values())==data['trainable']
    print(key,'OK',export,len(tensors),'tensors',flush=True)
    return True


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Do not disable assertions')
    print(sum(verify(k) for k in KEYS),'of',len(KEYS),'verified')
