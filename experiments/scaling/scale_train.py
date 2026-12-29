"""Single-card Liger SFT with FP32 masters for exactly the trainable parameters."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM,PreTrainedTokenizerFast
from experiments.frameworks.base_gpu import plan
from experiments.scaling.scale_config import JOBS,settings
from experiments.scaling.scale_data import MODELS,ROOT,samples,DATA


def setup(path,mode,qwen,gc,*,config=None):
    from liger_kernel.transformers import apply_liger_kernel_to_llama,apply_liger_kernel_to_qwen2
    options=dict(rope=True,cross_entropy=False,fused_linear_cross_entropy=False)
    kind=getattr(config,'model_type',None)
    if kind=='gemma':
        from liger_kernel.transformers import apply_liger_kernel_to_gemma
        apply_liger_kernel_to_gemma(rms_norm=True,geglu=True,**options)
    else:
        patch=apply_liger_kernel_to_qwen2 if qwen or kind=='qwen2' else apply_liger_kernel_to_llama
        patch(rms_norm=not getattr(config,'jiutian_norm',False),swiglu=True,**options)
    kwargs=dict(local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
    if config is not None:
        kwargs['config']=config
    if mode=='qlora':
        from transformers import BitsAndBytesConfig
        kwargs['quantization_config']=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    model=AutoModelForCausalLM.from_pretrained(path,**kwargs)
    if getattr(model.config,'jiutian_norm',False):
        from experiments.addons.model import apply_jt_norm
        apply_jt_norm(model)
    model.config.use_cache=False
    if mode!='full':
        from peft import LoraConfig,get_peft_model
        model.requires_grad_(False)
        cfg=LoraConfig(task_type='CAUSAL_LM',r=32,lora_alpha=64,lora_dropout=0.,bias='none',
                       target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'])
        model=get_peft_model(model,cfg,autocast_adapter_dtype=False)
        for p in model.parameters():
            if p.requires_grad:
                p.data=p.data.bfloat16()
    else:
        model.requires_grad_(True)
    backbone=model if mode=='full' else model.get_base_model()
    if gc:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.train()
    return model,backbone


def loss_sum(backbone,batch,pad):
    # Only project source prediction positions into the large vocabulary.
    seqs=[torch.as_tensor(x.astype('int64')) for x,_ in batch]
    ids=torch.nn.utils.rnn.pad_sequence(seqs,batch_first=True,padding_value=pad).cuda()
    idx=torch.cat([torch.arange(len(x)-len(w),len(x))+i*ids.size(1)
                   for i,(x,w) in enumerate(batch)]).cuda()
    hidden=backbone.model(input_ids=ids,use_cache=False).last_hidden_state
    selected=hidden.flatten(0,1).index_select(0,idx-1)
    logits=backbone.lm_head(selected)
    return torch.nn.functional.cross_entropy(logits.float(),ids.flatten()[idx],reduction='sum')


def main(key,level,*,root=ROOT,data_path=DATA,planner=plan):
    assert torch.cuda.device_count()==1 and int(os.getenv('WORLD_SIZE','1'))==1
    torch.manual_seed(42)
    name=JOBS[key][0]
    mode,micro,cap,gc=settings(key)[level]
    path=MODELS/name
    qwen=key.startswith('q')
    out=root/key
    out.mkdir(parents=True,exist_ok=True)
    tok=PreTrainedTokenizerFast.from_pretrained(path,local_files_only=True)
    rows=list(samples(qwen,tok.eos_token_id,data_path=data_path))
    groups=planner(micro,42,rows,cap)
    total=len(groups)
    nt=sum(len(x) for x,_ in rows)
    target=sum(len(w) for _,w in rows)
    model,backbone=setup(path,mode,qwen,gc)
    assert max(int(x.max()) for x,_ in rows)<backbone.config.vocab_size
    working=[p for p in model.parameters() if p.requires_grad]
    assert working and all(x.dtype==torch.bfloat16 and x.is_cuda for x in working)
    params=[torch.nn.Parameter(x.detach().float()) for x in working]
    opt=torch.optim.AdamW(params,lr=2e-5,betas=(.9,.95),weight_decay=.1,fused=True)
    meta=dict(key=key,name=name,mode=mode,micro=micro,cap=cap,checkpointing=gc,level=level,
              steps=total,examples=len(rows),tokens=nt,targets=target,seed=42,torch=str(torch.__version__),
              gpu=os.getenv('CUDA_VISIBLE_DEVICES'),trainable=sum(p.numel() for p in params),
              bos=backbone.config.bos_token_id,eos=tok.eos_token_id)
    print(meta,flush=True)
    (out/'config-run.json').write_text(json.dumps(meta,indent=2))
    resume=out/f'{mode}.pt'
    log=out/f'{mode}.jsonl'
    offset=0
    elapsed=0
    done=0
    if resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True,mmap=True)
        assert state['id']==(name,mode,total,nt,target)
        opt.load_state_dict(state['opt'])
        with torch.no_grad():
            for dst,src in zip(params,state['params'],strict=True):
                dst.copy_(src)
            torch._foreach_copy_(working,params)
        offset,elapsed,done=state['step'],state['elapsed'],state['tokens']
        del state
        lines=log.read_text().splitlines()[:offset]
        assert len(lines)==offset
        log.write_text('\n'.join(lines)+'\n')
        print('restored',offset,flush=True)
    warm=max(1,round(.03*total))
    start=time.monotonic()
    with log.open('a' if offset else 'w') as f:
        for i in range(offset,total):
            group=groups[i]
            step=i+1
            factor=step/warm if step<=warm else .55+.45*math.cos(math.pi*(step-warm)/(total-warm))
            opt.param_groups[0]['lr']=2e-5*factor
            opt.zero_grad(set_to_none=True)
            model.zero_grad(set_to_none=True)
            mass=sum(len(w) for b in group for _,w in b)
            value=0.
            for batch in group:
                loss=loss_sum(backbone,batch,tok.pad_token_id)/mass
                loss.backward()
                value=value+loss.detach()
            for p32,p16 in zip(params,working,strict=True):
                p32.grad=p16.grad.float()
                p16.grad=None
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_copy_(working,params)
            val=value.item()
            if not math.isfinite(val):
                raise FloatingPointError(step)
            done+=sum(len(x) for b in group for x,_ in b)
            secs=elapsed+time.monotonic()-start
            record=dict(step=step,loss=val,seconds=secs,tokens=done,tps=done/secs,
                        gib=torch.cuda.max_memory_allocated()/2**30,eta_hours=(nt-done)*secs/done/3600)
            print(json.dumps(record),file=f,flush=True)
            if step%25==0 or step==1:
                print(record,flush=True)
            if step%1500==0 and step<total:
                state=dict(id=(name,mode,total,nt,target),step=step,elapsed=secs,tokens=done,
                           opt=opt.state_dict(),params=[p.detach() for p in params])
                tmp=resume.with_suffix('.tmp')
                torch.save(state,tmp)
                tmp.replace(resume)
                del state
    assert done==nt
    backbone.config.use_cache=True
    model.save_pretrained(out/'final',safe_serialization=True)
    tok.save_pretrained(out/'final')
    (out/'done.json').write_text(json.dumps(dict(meta,**record),indent=2))
    print('complete',key,record,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('key',choices=JOBS)
    parser.add_argument('level',type=int)
    a=parser.parse_args()
    try:
        main(a.key,a.level)
    except torch.cuda.OutOfMemoryError:
        import traceback
        traceback.print_exc()
        raise SystemExit(42)
