"""Check checkpoint names and shapes against the native Llama implementation."""
import json
from pathlib import Path
import struct

import torch
from transformers import LlamaConfig,LlamaForCausalLM
from experiments.addons.data import COUNTS,tokenizer
from experiments.addons.download import MODELS,REPOS


def config(key,path):
    raw=json.loads((path/'config.json').read_text())
    if key=='iq':
        # This pinned variant has standard split Q/K/V, half-rotation RoPE,
        # SwiGLU, two pre-norms, no QKV clamp and no sliding window.
        assert raw['model_type']=='iquestcoder'
        assert not raw['use_sliding_window'] and raw['clip_qkv'] is None
        raw.pop('auto_map')
        raw['model_type']='llama'
        raw['architectures']=['LlamaForCausalLM']
    cfg=LlamaConfig.from_dict(raw)
    assert cfg.rope_parameters['rope_theta']==raw['rope_theta']
    return cfg


def validate(key,*,headers_only=False):
    path=MODELS/REPOS[key][0].split('/')[1]
    cfg=config(key,path)
    tok=tokenizer(key)
    assert tok.bos_token_id==cfg.bos_token_id
    assert tok.eos_token_id in ([cfg.eos_token_id] if isinstance(cfg.eos_token_id,int) else cfg.eos_token_id)
    with torch.device('meta'):
        model=LlamaForCausalLM(cfg)
    shapes={n:list(x.shape) for n,x in model.state_dict().items()}
    assert sum(p.numel() for p in model.parameters())==COUNTS[key]
    mapping=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
    assert shapes.keys()==mapping.keys(), shapes.keys()^mapping.keys()
    for name in set(mapping.values()):
        shard=path/name
        if headers_only and not shard.exists():
            shard=path/(name+'.part')
        with shard.open('rb') as f:
            header=json.loads(f.read(struct.unpack('<Q',f.read(8))[0]))
        header.pop('__metadata__',None)
        assert {n:x['shape'] for n,x in header.items()}=={n:s for n,s in shapes.items() if mapping[n]==name}
    print(key,cfg.model_type,len(shapes),COUNTS[key],cfg.rope_parameters,flush=True)
    return cfg


if __name__=='__main__':
    for k in REPOS:
        validate(k,headers_only=True)
