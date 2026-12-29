"""Full epoch from the local base weights with Liger and staged FP32 AdamW."""
import argparse
import json
import math
import os
import time

import torch
from transformers import PreTrainedTokenizerFast
from experiments.frameworks.base_gpu import plan
from experiments.scaling.scale_train import loss_sum,setup
from experiments.scaling.scale_data import ROOT,MODELS,samples
from experiments.scaling.scale_config import FULL_MODELS
from experiments.full_tuning.large_adam import StagedAdam,verify_cuda_update

COUNTS={'ds67':6740512768,'ds67i':6740512768,'q7':7615616512}


def main(key,small,*,root=ROOT,addon=False,training_data=None):
    if torch.cuda.device_count()!=1:
        raise RuntimeError('one visible card required')
    verify_cuda_update()
    torch.manual_seed(42)
    cfg=None
    if addon:
        from experiments.addons import data
        from experiments.addons.model import validate
        repo,rev=data.REPOS[key]
        assert (root/(key+'.verified')).read_text()==rev
        path=MODELS/repo.split('/')[1]
        cfg=validate(key)
        count=data.COUNTS[key]
    else:
        path=MODELS/FULL_MODELS[key]
        count=COUNTS[key]
    out=root/(key+'-full')
    out.mkdir(exist_ok=True)
    if (out/'done.json').exists():
        raise RuntimeError('already completed')
    tok=data.tokenizer(key) if addon else PreTrainedTokenizerFast.from_pretrained(path,local_files_only=True)
    if key=='ds67i' and (tok.bos_token_id,tok.eos_token_id)!=(32013,32021):
        raise ValueError('Unexpected DeepSeek Instruct tokenizer')
    if training_data is not None:
        assert not addon and key=='ds67i' and root==training_data.ROOT and root!=ROOT
        info=json.loads(training_data.META.read_text())
        rows=list(training_data.samples())
    else:
        rows=list(data.samples(key) if addon else samples(key=='q7',tok.eos_token_id))
    micro=1 if small else 4
    groups=plan(micro,42,rows,4096)
    total=len(groups)
    n=sum(len(ids) for ids,_ in rows)
    target=sum(len(w) for _,w in rows)
    if addon:
        info=json.loads((root/key/'data.json').read_text())
        assert len(rows)+info['over_limit']==213642 and total==math.ceil(len(rows)/32)
        assert (n,target)==(info['tokens'],info['targets'])
        assert max(int(x.max()) for x,_ in rows)<cfg.vocab_size
    else:
        assert len(rows)==213642 and total==6677
    if training_data is not None:
        assert (len(rows),n,target)==(info['examples'],info['tokens'],info['targets'])
    model,backbone=setup(path,'full',key=='q7',True,config=cfg)
    budget=(76 if small else 79) if addon else (67 if small else 69)
    opt=StagedAdam(model.parameters(),budget_gib=budget)
    assert sum(p.numel() for p in opt.working)==count
    meta=dict(key=key,name=path.name,mode='full',micro=micro,cap=4096,checkpointing=True,
              steps=total,examples=len(rows),tokens=n,targets=target,seed=42,
              torch=str(torch.__version__),gpu=os.getenv('CUDA_VISIBLE_DEVICES'),
              trainable=count,bos=backbone.config.bos_token_id,eos=tok.eos_token_id)
    if addon:
        meta.update(revision=rev,over_limit=info['over_limit'],snapshot='optimizer_and_master',budget_gib=budget)
    if training_data is not None:
        meta.update(training_set=training_data.__name__,data_sha256=info['sha256'])
    print(meta,flush=True)
    (out/'config-run.json').write_text(json.dumps(meta,indent=2))
    identity=(path.name,n,target,len(rows),count,42,opt.block)
    if training_data is not None:
        identity+=(info['sha256'],)
    resume=out/'resume.pt'
    log=out/'full.jsonl'
    elapsed=done=0
    if resume.exists():
        progress=opt.restore(resume,identity)
        if addon:
            torch.cuda.set_rng_state(progress['cuda_rng'])
            torch.set_rng_state(progress['cpu_rng'])
        elapsed,done=progress['seconds'],progress['tokens']
        lines=log.read_text().splitlines()[:opt.number]
        assert len(lines)==opt.number and json.loads(lines[-1])['tokens']==done
        log.write_text('\n'.join(lines)+'\n')
        print('resume',opt.number,flush=True)
    warm=round(.03*total)
    start=time.monotonic()
    with log.open('a' if opt.number else 'w') as f:
        for i in range(opt.number,total):
            group=groups[i]
            step=i+1
            factor=step/warm if step<=warm else .55+.45*math.cos(math.pi*(step-warm)/(total-warm))
            mass=sum(len(w) for b in group for _,w in b)
            value=0.
            for b in group:
                loss=loss_sum(backbone,b,tok.pad_token_id)/mass
                loss.backward()
                value=value+loss.detach()
            opt.step(2e-5*factor)
            val=value.item()
            if not math.isfinite(val):
                raise FloatingPointError(step)
            done+=sum(len(ids) for b in group for ids,_ in b)
            secs=elapsed+time.monotonic()-start
            record=dict(step=step,loss=val,seconds=secs,tokens=done,tps=done/secs,
                        gib=torch.cuda.max_memory_allocated()/2**30,eta_hours=(n-done)*secs/done/3600)
            print(json.dumps(record),file=f,flush=True)
            if step%25==0 or step==1:
                print(record,flush=True)
            if step%1500==0 and step<total:
                progress=record
                if addon:
                    progress=dict(record,cuda_rng=torch.cuda.get_rng_state(),cpu_rng=torch.get_rng_state())
                opt.save(resume,identity,progress)
    assert done==n and opt.number==total
    model.config.use_cache=True
    model.save_pretrained(out/'final',max_shard_size='4GB')
    tok.save_pretrained(out/'final')
    tmp=out/'done.tmp'
    tmp.write_text(json.dumps(dict(meta,**record),indent=2))
    tmp.replace(out/'done.json')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key',choices=COUNTS)
    p.add_argument('--small',action='store_true')
    a=p.parse_args()
    try:
        main(a.key,a.small)
    except torch.cuda.OutOfMemoryError:
        import traceback
        traceback.print_exc()
        raise SystemExit(42)
