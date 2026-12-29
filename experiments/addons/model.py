"""Check checkpoint names and shapes against the native Transformers implementation."""
import json
from pathlib import Path
import struct

import torch
from transformers import AutoModelForCausalLM,GemmaConfig,LlamaConfig,Qwen2Config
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
    if key=='jt':
        assert raw['model_type']=='jiutian' and raw['qkv_bias']
        raw.pop('auto_map')
        raw.update(model_type='qwen2',architectures=['Qwen2ForCausalLM'],
                   bos_token_id=151643,jiutian_norm=True)
    cls={'jt':Qwen2Config,'gemma-it':GemmaConfig}.get(key,LlamaConfig)
    cfg=cls.from_dict(raw)
    assert cfg.rope_parameters['rope_theta']==raw.get('rope_theta',10000)
    return cfg


def apply_jt_norm(model):
    # Jiutian adds epsilon after taking the root. Keep this in train and eval.
    eps=model.config.rms_norm_eps
    def forward(module,x):
        values=x.float()
        rms=values.norm(2,dim=-1,keepdim=True)*values.size(-1)**-0.5
        return module.weight*(values/(rms+eps)).to(x.dtype)
    norms=[model.model.norm]
    for layer in model.model.layers:
        norms.extend([layer.input_layernorm,layer.post_attention_layernorm])
    for module in norms:
        module.forward=forward.__get__(module)


def validate(key,*,headers_only=False):
    path=MODELS/REPOS[key][0].split('/')[1]
    cfg=config(key,path)
    tok=tokenizer(key)
    assert tok.bos_token_id==cfg.bos_token_id
    assert tok.eos_token_id in ([cfg.eos_token_id] if isinstance(cfg.eos_token_id,int) else cfg.eos_token_id)
    with torch.device('meta'):
        model=AutoModelForCausalLM.from_config(cfg)
    shapes={n:list(x.shape) for n,x in model.state_dict().items()}
    assert sum(p.numel() for p in model.parameters())==COUNTS[key]
    index='pytorch_model.bin.index.json' if key=='jt' else 'model.safetensors.index.json'
    mapping=json.loads((path/index).read_text())['weight_map']
    if cfg.tie_word_embeddings and 'lm_head.weight' not in mapping:
        shapes.pop('lm_head.weight')
    assert shapes.keys()==mapping.keys(), shapes.keys()^mapping.keys()
    for name in set(mapping.values()):
        shard=path/name
        if name.endswith('.bin'):
            if headers_only and not shard.exists():
                continue
            weights=torch.load(shard,map_location='meta',weights_only=True,mmap=True)
            assert {n:list(x.shape) for n,x in weights.items()}=={n:s for n,s in shapes.items() if mapping[n]==name}
            continue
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
