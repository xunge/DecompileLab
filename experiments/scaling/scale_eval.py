"""HumanEval-Decompile for full checkpoints and local LoRA adapters."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, GenerationConfig, PreTrainedTokenizerFast

from evaluate import check
from prepare import EVAL
from experiments.scaling.scale_data import MODELS,ROOT
from experiments.ablation.train import prompt



def model_and_tokenizer(out,meta):
    path=out/'final'
    adapter=meta['mode']!='full'
    where=MODELS/meta['name'] if adapter else path
    model=AutoModelForCausalLM.from_pretrained(where,dtype=torch.bfloat16,device_map={'':0},
            local_files_only=True,attn_implementation='sdpa')
    if getattr(model.config,'jiutian_norm',False):
        from experiments.addons.model import apply_jt_norm
        apply_jt_norm(model)
    if adapter:
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,path,is_trainable=False,autocast_adapter_dtype=False,
                                        local_files_only=True).merge_and_unload()
    tok=PreTrainedTokenizerFast.from_pretrained(path,local_files_only=True)
    tok.padding_side='left'
    assert tok.eos_token_id==meta['eos'] and model.config.bos_token_id==meta['bos']
    return model.eval(),tok


def score(row):
    src,test=row
    raw=check(src,test)
    strict=raw
    if raw=='pass':
        for _ in range(3):
            strict=check(src,test,require_return=True)
            if strict!='pass':
                break
    return raw,strict


@torch.inference_mode()
def run(key,batch_size,*,benchmark=EVAL,output=None,framework=None,root=ROOT):
    assert torch.cuda.device_count()==1
    source=root/key
    if framework is not None:
        from evaluate import generate
        # Use one generator for all batches so the checkpoint is loaded once.
        def generate_all(rows):
            return generate(framework,rows,batch_size)
    else:
        meta=json.loads((source/'done.json').read_text())
        expected_steps=(meta['examples']+31)//32 if 'revision' in meta else 6677
        assert meta['step']==meta['steps']==expected_steps
        model,tok=model_and_tokenizer(source,meta)
        config=GenerationConfig(do_sample=False,num_beams=1,max_new_tokens=1024,use_cache=True,
                bos_token_id=meta['bos'],pad_token_id=tok.pad_token_id,eos_token_id=meta['eos'],
                repetition_penalty=1.)
        def generate_all(rows):
            for start in range(0,len(rows),batch_size):
                chunk=rows[start:start+batch_size]
                ids=[[meta['bos']]+tok.encode(prompt(x['input_asm_prompt']),add_special_tokens=False)
                     for x in chunk]
                inputs=tok.pad({'input_ids':ids},padding=True,return_attention_mask=True,
                               return_tensors='pt').to('cuda')
                width=inputs['input_ids'].shape[1]
                generated=model.generate(**inputs,generation_config=config)
                yield from tok.batch_decode(generated[:,width:].cpu().tolist(),skip_special_tokens=True)
    tasks=sorted(json.loads(benchmark.read_text()),key=lambda x:len(x['input_asm_prompt']))
    expected={(i,f'O{o}') for i in range(164) for o in range(4)}
    assert len(tasks)==656 and {(r['task_id'],r['type']) for r in tasks}==expected
    out=output or source
    out.mkdir(parents=True,exist_ok=True)
    final=out/'predictions.jsonl'
    tmp=out/'predictions.tmp'
    rows=[]
    if tmp.exists():
        for line in tmp.read_text().splitlines():
            try:
                row=json.loads(line)
            except json.JSONDecodeError:
                break
            ref=tasks[len(rows)]
            assert (row['task'],row['opt'])==(ref['task_id'],ref['type'])
            rows.append(row)
        tmp.write_text(''.join(json.dumps(x)+'\n' for x in rows))
    predictions=generate_all(tasks[len(rows):])
    with ThreadPoolExecutor(4) as pool,tmp.open('a') as f:
        for start in range(len(rows),len(tasks),batch_size):
            chunk=tasks[start:start+batch_size]
            text=[next(predictions) for _ in chunk]
            results=pool.map(score,[(s,r['c_test']) for s,r in zip(text,chunk,strict=True)])
            for r,s,(raw,strict) in zip(chunk,text,results,strict=True):
                row=dict(task=r['task_id'],opt=r['type'],status=raw,audited=strict,src=s)
                print(json.dumps(row),file=f,flush=True)
                rows.append(row)
            print(key,len(rows),Counter(x['status'] for x in rows),flush=True)
    assert len(rows)==656 and {(x['task'],x['opt']) for x in rows}==expected
    tmp.replace(final)
    report={}
    for field in ('status','audited'):
        report[field]={k:dict(Counter(x[field] for x in rows if k=='all' or x['opt']==k))
                       for k in ['all','O0','O1','O2','O3']}
    print(report,flush=True)
    tmp=out/'scores.tmp'
    tmp.write_text(json.dumps(report,indent=2))
    tmp.replace(out/'scores.json')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('key')
    p.add_argument('batch',type=int)
    p.add_argument('--local-gcc',action='store_true')
    args=p.parse_args()
    try:
        if args.local_gcc:
            from experiments.local_gcc.build import ROOT as LOCAL, DATA
            from experiments.frameworks.full_compare import ENGINES, EXTRA
            if args.key not in (*ENGINES,*EXTRA):
                framework=None
            else:
                framework=Path('runs/full')/args.key
            run(args.key,args.batch,benchmark=DATA,output=LOCAL/args.key,framework=framework)
        else:
            run(args.key,args.batch)
    except torch.cuda.OutOfMemoryError:
        import traceback
        traceback.print_exc()
        raise SystemExit(42)
