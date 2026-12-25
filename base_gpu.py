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
from train import MODEL, expand, objective


def plan(micro, seed):
    rows = list(load('base'))
    rng = random.Random(seed)
    rng.shuffle(rows)
    rows.sort(key=lambda x: len(x[0]))
    # Keep sample order identical for different microbatch caps.
    chunks = [rows[i:i+8] for i in range(0,len(rows),8)]
    rng.shuffle(chunks)
    def split(group):
        for chunk in group:
            width = min(micro, 16384 // len(chunk[-1][0]))
            for i in range(0,len(chunk),width):
                yield chunk[i:i+width]
    return [list(split(chunks[i:i+4])) for i in range(0,len(chunks),4)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('engine', choices=['torch','colossal'])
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
    native = a.engine=='torch'
    if not native:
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
    optim = torch.optim.AdamW(model.parameters(),lr=2e-5,betas=(.9,.95),weight_decay=.1,fused=True)
    if not native:
        model,optim,*_ = booster.boost(model=model,optimizer=optim)
    a.out.mkdir(parents=True,exist_ok=True)
    print(a,torch.cuda.get_device_name(),total,flush=True)

    def compute(batch, mass):
        items = [expand(x) for x in batch]
        b = collate(items)
        # Causal, right-padded. Valid tokens cannot attend to trailing padding.
        ids = b['input_ids'].cuda()
        y = b['labels'].cuda()
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=native):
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
    if not a.epoch:
        report['before']=validate()
    n=targets=examples=0
    warm=max(1,round(.03*total))
    losses=[]
    with (a.out/'steps.jsonl').open('w') as log:
        for i,group in enumerate(groups[:stop]):
            if i==a.warmup:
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
            for g in optim.param_groups:
                g['lr']=2e-5*factor
            optim.zero_grad()
            value=0.
            for batch in group:
                loss=compute(batch,mass)
                if native:
                    loss.backward()
                else:
                    booster.backward(loss=loss,optimizer=optim)
                value=value+loss.detach()
            if native:
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optim.step()
            val=value.item()
            if not math.isfinite(val):
                raise FloatingPointError(step)
            losses.append(val)
            print(json.dumps(dict(step=step,tokens=tokens,targets=mass,loss=val)),file=log,flush=True)
            if step%10==0 or step==1:
                print(step,val,flush=True)
    torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    report.update(seconds=seconds,tokens=n,targets=targets,examples=examples,tps=n/seconds,
                  peak_gib=torch.cuda.max_memory_allocated()/2**30,
                  mean_loss=sum(losses[a.warmup:])/len(losses[a.warmup:]))
    if not a.epoch:
        report['after']=validate()
    else:
        model.config.use_cache=True
        if native:
            model.save_pretrained(a.out)
        else:
            booster.save_model(model,str(a.out),shard=True)
            model.config.save_pretrained(a.out)
        tok.save_pretrained(a.out)
    print(json.dumps(report),flush=True)
    (a.out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    if not native:
        torch.distributed.destroy_process_group()


if __name__=='__main__':
    main()
