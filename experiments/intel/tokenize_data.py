"""Match the original Qwen cache by exact prompt and source, then change syntax only."""
from itertools import islice
from pathlib import Path
import json
import struct
import time
import numpy as np
from tokenizers import Tokenizer
from experiments.ablation.train import prompt, MODEL
from cache import load
from experiments.intel.build import ROOT, PAIRS
from experiments.scaling.scale_data import samples, MODELS
from experiments.scaling.scale_config import JOBS


def candidates():
    with open('runs/pairs.jsonl') as src:
        path=PAIRS if PAIRS.exists() else PAIRS.with_suffix('.tmp')
        with path.open() as stream:
            for line in src:
                while True:
                    pos=stream.tell()
                    new=stream.readline()
                    if new.endswith('\n'):
                        break
                    if PAIRS.exists() or (ROOT/'build.exit').exists():
                        raise ValueError('incomplete compilation')
                    stream.seek(pos)
                    time.sleep(2)
                a,b=json.loads(line),json.loads(new)
                assert all(a[k]==b[k] for k in ('key','src','opt','name'))
                yield a,b


def main():
    tok=Tokenizer.from_file(str(MODELS/JOBS['q15'][0]/'tokenizer.json'))
    rows=candidates()
    original=Tokenizer.from_file(str(Path(MODEL)/'tokenizer.json'))
    cache=zip(load('base'),samples(True,151645),strict=True)
    current=next(cache)
    n=nt=ny=miss=over=peak=0
    raw=ROOT/'intel.jsonl'
    data=ROOT/'qwen.bin'
    with raw.with_suffix('.tmp').open('w') as out, data.with_suffix('.tmp').open('wb') as binary, (ROOT/'over.jsonl').open('w') as excluded:
        while group:=list(islice(rows,512)):
            texts=[s for a,b in group for s in (prompt(a['asm']),a['src'])]
            enc=original.encode_batch(texts,add_special_tokens=False)
            intel=tok.encode_batch([prompt(b['asm']) for a,b in group],add_special_tokens=False)
            for (a,b),old,src,new in zip(group,enc[::2],enc[1::2],intel,strict=True):
                if current is None or not np.array_equal(current[0][0],[32013]+old.ids+src.ids+[32014]):
                    miss+=1
                    continue
                # Copy the exact baseline labels, including its Unicode roundtrip.
                qids,qweights=current[1]
                y=len(qweights)
                ids=[151643]+new.ids+qids[-y:].tolist()
                current=next(cache,None)
                peak=max(peak,len(ids))
                if len(ids)>4096:
                    print(json.dumps(dict(key=a['key'],length=len(ids))),file=excluded,flush=True)
                    over+=1
                    continue
                print(json.dumps(b),file=out)
                binary.write(struct.pack('<HH',len(ids),y))
                binary.write(np.asarray(ids,dtype='<u4').tobytes())
                n+=1
                nt+=len(ids)
                ny+=y
            if (n+over+miss)%8192==0:
                print(n,miss,over,peak,flush=True)
    assert current is None and n+over==213642 and miss==3343
    raw.with_suffix('.tmp').replace(raw)
    data.with_suffix('.tmp').replace(data)
    meta=dict(count=n,tokens=nt,targets=ny,over_limit=over,bytes=data.stat().st_size,max_before_filter=peak)
    print(meta)
    data.with_suffix('.json').write_text(json.dumps(meta,indent=2))


if __name__=='__main__':
    main()
