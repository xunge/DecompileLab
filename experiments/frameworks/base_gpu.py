"""One GPU, base objective only. Equal microbatches and LR schedule across engines."""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

from cache import load
from experiments.ablation.train import MODEL, expand, objective


def plan(micro, seed, rows=None, token_cap=16384):
    if rows is None:
        rows = list(load('base'))
    rng = random.Random(seed)
    rng.shuffle(rows)
    rows.sort(key=lambda x: len(x[0]))
    # Keep sample order identical for different microbatch caps.
    chunks = [rows[i:i+8] for i in range(0,len(rows),8)]
    rng.shuffle(chunks)
    def split(group):
        for chunk in group:
            width = min(micro, token_cap // len(chunk[-1][0]))
            for i in range(0,len(chunk),width):
                yield chunk[i:i+width]
    return [list(split(chunks[i:i+4])) for i in range(0,len(chunks),4)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('engine', choices=['torch','colossal','master','liger','accelerate','deepspeed'])
    p.add_argument('--micro',type=int,choices=[1,2,4,8],default=8)
    p.add_argument('--warmup',type=int,default=8)
    p.add_argument('--measure',type=int,default=64)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--epoch',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    if torch.cuda.device_count()!=1 or int(os.getenv('WORLD_SIZE','1'))!=1:
        raise RuntimeError('Expose exactly one GPU and launch one process')
    torch.manual_seed(a.seed)
    sys.path.insert(0,'runs/upstream/train/colossalai_llm4decompile')
    from colossal_llama.dataset.loader import DataCollatorForSupervisedDataset
    tok = PreTrainedTokenizerFast.from_pretrained(MODEL,local_files_only=True)
    tok.padding_side = 'right'
    collate = DataCollatorForSupervisedDataset(tok,max_length=4096,padding='longest')
    ds = a.engine=='deepspeed'
    native = a.engine not in ('colossal','deepspeed')
    master = a.engine in ('master','liger')
    accelerator = None
    if a.engine=='accelerate':
        from accelerate import Accelerator
        accelerator = Accelerator(mixed_precision='bf16',gradient_accumulation_steps=1)
        assert accelerator.num_processes==1 and accelerator.device.type=='cuda'
    if a.engine=='liger':
        from liger_kernel.transformers import apply_liger_kernel_to_llama
        # Only substitute equivalent kernels. The masked CE is shared by all runs.
        apply_liger_kernel_to_llama(rope=True,rms_norm=True,swiglu=True,
                                   fused_linear_cross_entropy=False,cross_entropy=False)
    if ds:
        import deepspeed
    elif not native:
        import colossalai
        from colossalai.booster import Booster
        from colossalai.booster.plugin import LowLevelZeroPlugin
        colossalai.launch_from_torch(seed=a.seed)
        booster = Booster(plugin=LowLevelZeroPlugin(stage=2,precision='bf16',max_norm=1.0))
    groups = plan(a.micro,a.seed)
    total = len(groups)
    stop = total if a.epoch else a.warmup+a.measure
    assert 0 <= a.warmup < stop <= total
    model = AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,
                        torch_dtype=torch.float32,attn_implementation='sdpa')
    model.config.use_cache=False
    model.requires_grad_(True).train()
    if native:
        model.cuda()
    # Persistent BF16 working weights avoid casting FP32 weights per microbatch.
    # Keep AdamW states, gradient clipping and master updates in FP32.
    working = list(model.parameters())
    params = working
    if master:
        params = [torch.nn.Parameter(x.detach().clone()) for x in working]
        model.bfloat16()
        working = list(model.parameters())
    optim = torch.optim.AdamW(params,lr=2e-5,betas=(.9,.95),weight_decay=.1,fused=True)
    if accelerator:
        model,optim = accelerator.prepare(model,optim)
    if ds:
        config = dict(train_micro_batch_size_per_gpu=a.micro,
                      gradient_accumulation_steps=32//a.micro,
                      bf16={'enabled':True},zero_optimization={'stage':0},
                      gradient_clipping=1.0,steps_per_print=10000)
        model,optim,_,_ = deepspeed.initialize(model=model,optimizer=optim,config=config)
        assert model.zero_optimization_stage()==0 and optim.fp32_groups[0][0].dtype==torch.float32
        # DeepSpeed 0.20.4 initializes unfused AdamW with a dummy zero-gradient
        # step. Reset its bias-correction counter and undo decoupled weight decay.
        model.basic_optimizer.state.clear()
        with torch.no_grad():
            for master_group,working_group in zip(optim.fp32_groups,optim.fp16_groups,strict=True):
                for p32,p16 in zip(master_group,working_group,strict=True):
                    p32.copy_(p16)
    elif not native:
        model,optim,*_ = booster.boost(model=model,optimizer=optim)
    a.out.mkdir(parents=True,exist_ok=True)
    print(a,torch.cuda.get_device_name(),total,flush=True)

    def compute(batch, mass):
        items = [expand(x) for x in batch]
        b = collate(items)
        # Causal, right-padded. Valid tokens cannot attend to trailing padding.
        ids = b['input_ids'].cuda()
        y = b['labels'].cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=a.engine=='torch'):
            logits = model(input_ids=ids).logits
        return objective(logits,y,torch.ones_like(y,dtype=torch.float32))[0]/mass

    def validate():
        model.eval()
        subset = groups[stop:stop+8]
        with torch.no_grad():
            mass = sum(len(w) for g in subset for b in g for _,w in b)
            ce = sum(compute(b,mass) for g in subset for b in g).item()
        model.train()
        return ce

    report = dict(engine=a.engine,seed=a.seed,micro=a.micro,steps=stop,warmup=a.warmup,
                  device=torch.cuda.get_device_name(),torch=torch.__version__)
    raw = model if native else (model.module if ds else model.unwrap())
    if accelerator:
        raw = accelerator.unwrap_model(model)
    resume = a.out/'resume.pt'
    offset = 0
    elapsed = 0.
    previous_peak = 0
    if a.epoch and resume.exists():
        ck = torch.load(resume,map_location='cpu',weights_only=True,mmap=True)
        if ck['config'] != (a.engine,a.seed,a.micro,a.warmup,total):
            raise RuntimeError('checkpoint mismatch')
        raw.load_state_dict(ck['model'])
        optim.load_state_dict(ck['optim'])
        if master:
            with torch.no_grad():
                for dst,src in zip(params,ck['master'],strict=True):
                    dst.copy_(src)
        offset,elapsed,previous_peak = ck['step'],ck['seconds'],ck['peak']
        del ck
        print('resuming after step',offset,flush=True)
    if not a.epoch:
        report['before']=validate()
    n=targets=examples=0
    warm=max(1,round(.03*total))
    losses=[]
    log_path = a.out/'steps.jsonl'
    if offset:
        history=log_path.read_text().splitlines()[:offset]
        assert len(history)==offset
        log_path.write_text(''.join(line+'\n' for line in history))
        for line in history:
            rec=json.loads(line)
            losses.append(rec['loss'])
            if rec['step']>a.warmup:
                n+=rec['tokens']
                targets+=rec['targets']
                examples+=32
    with log_path.open('a' if offset else 'w') as log:
        for i in range(offset,stop):
            group=groups[i]
            if i==max(a.warmup,offset):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start=time.perf_counter()
            mass=sum(len(w) for batch in group for _,w in batch)
            tokens=sum(len(ids) for batch in group for ids,_ in batch)
            if i>=a.warmup:
                n+=tokens
                targets+=mass
                examples+=sum(map(len,group))
            step=i+1
            factor=step/warm if step<=warm else .55+.45*math.cos(math.pi*(step-warm)/(total-warm))
            for g in (model.basic_optimizer if ds else optim).param_groups:
                g['lr']=2e-5*factor
            optim.zero_grad()
            if master:
                model.zero_grad(set_to_none=True)
            value=0.
            for j,batch in enumerate(group):
                if ds:
                    # Long examples split some chunks. Group-level normalization
                    # already accounts for actual target count and the tail batch.
                    model.set_gradient_accumulation_boundary(j+1==len(group))
                loss=compute(batch,mass)
                if ds:
                    model.backward(loss,scale_wrt_gas=False)
                elif accelerator:
                    accelerator.backward(loss)
                elif native:
                    loss.backward()
                else:
                    booster.backward(loss=loss,optimizer=optim)
                value=value+loss.detach()
            if master:
                for p32,p16 in zip(params,working,strict=True):
                    p32.grad=p16.grad.float()
                    p16.grad=None
            if accelerator:
                norm = accelerator.clip_grad_norm_(params,1.)
                if not torch.isfinite(norm):
                    raise FloatingPointError(step)
            elif native:
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            if ds:
                model.step()
                if optim.overflow:
                    raise FloatingPointError(step)
            else:
                optim.step()
            if master:
                with torch.no_grad():
                    torch._foreach_copy_(working,params)
            val=value.item()
            if not math.isfinite(val):
                raise FloatingPointError(step)
            losses.append(val)
            print(json.dumps(dict(step=step,tokens=tokens,targets=mass,loss=val)),file=log,flush=True)
            if a.epoch and step%1500==0 and step<stop and step>a.warmup:
                torch.cuda.synchronize()
                state=dict(model=raw.state_dict(),optim=optim.state_dict(),
                           config=(a.engine,a.seed,a.micro,a.warmup,total),step=step,
                           seconds=elapsed+time.perf_counter()-start,
                           peak=max(previous_peak,torch.cuda.max_memory_allocated()))
                if master:
                    state['master']=[p.detach() for p in params]
                torch.save(state,resume.with_suffix('.tmp'))
                resume.with_suffix('.tmp').replace(resume)
                del state
            if step%10==0 or step==1:
                print(step,val,flush=True)
    torch.cuda.synchronize()
    seconds=elapsed+time.perf_counter()-start
    report.update(seconds=seconds,tokens=n,targets=targets,examples=examples,tps=n/seconds,
                  peak_gib=max(previous_peak,torch.cuda.max_memory_allocated())/2**30,
                  mean_loss=sum(losses[a.warmup:])/len(losses[a.warmup:]))
    if not a.epoch:
        report['after']=validate()
    else:
        # There is one rank, so every parameter is local after the step.
        raw.config.use_cache=True
        raw.save_pretrained(a.out)
        tok.save_pretrained(a.out)
    print(json.dumps(report),flush=True)
    (a.out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    if not native:
        torch.distributed.destroy_process_group()


if __name__=='__main__':
    main()
