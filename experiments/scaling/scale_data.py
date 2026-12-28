"""Convert the exact base sample set to Qwen IDs, preserving both text segments."""
from pathlib import Path
import json
import struct
from itertools import islice

import numpy as np
from transformers import PreTrainedTokenizerFast
from cache import load
from experiments.ablation.train import MODEL

ROOT=Path('runs/scale')
MODELS=Path('/home/jiang/share/model')
QWEN=MODELS/'Qwen2.5-Coder-0.5B-Instruct'
DATA=ROOT/'qwen.bin'
META=ROOT/'qwen.json'


def build():
    ROOT.mkdir(parents=True,exist_ok=True)
    old=PreTrainedTokenizerFast.from_pretrained(MODEL,local_files_only=True).backend_tokenizer
    new=PreTrainedTokenizerFast.from_pretrained(QWEN,local_files_only=True).backend_tokenizer
    stream=load('base')
    n=nt=ny=skipped=0
    with DATA.with_suffix('.tmp').open('wb') as out:
        while chunk:=list(islice(stream,512)):
            texts=[]
            for ids,w in chunk:
                assert ids[0]==32013 and ids[-1]==32014
                texts.extend((ids[1:-len(w)].tolist(),ids[-len(w):-1].tolist()))
            decoded=old.decode_batch(texts,skip_special_tokens=False)
            encoded=new.encode_batch(decoded,add_special_tokens=False)
            if n<512:
                assert new.decode_batch([x.ids for x in encoded],skip_special_tokens=False)==decoded
            for asm,src in zip(encoded[::2],encoded[1::2]):
                ids=[151643]+asm.ids+src.ids+[151645]
                if len(ids)>4096:
                    skipped+=1
                    continue
                size=len(src.ids)+1
                out.write(struct.pack('<HH',len(ids),size))
                out.write(np.asarray(ids,dtype='<u4').tobytes())
                n+=1
                nt+=len(ids)
                ny+=size
            if (n+skipped)%16384==0:
                print(n,skipped,flush=True)
    assert n+skipped==213642
    DATA.with_suffix('.tmp').replace(DATA)
    meta=dict(count=n,tokens=nt,targets=ny,over_limit=skipped,bytes=DATA.stat().st_size)
    META.write_text(json.dumps(meta,indent=2))
    print(meta)


def samples(qwen,eos,*,data_path=DATA):
    if not qwen:
        for ids,w in load('base'):
            if eos!=ids[-1]:
                ids=ids.copy()
                ids[-1]=eos
            yield ids,w
        return
    meta=json.loads(data_path.with_suffix(".json").read_text())
    assert data_path.stat().st_size==meta['bytes']
    data=np.memmap(data_path,mode='c',dtype='u1')
    weights=np.ones(4096,dtype=np.float32)
    pos=0
    for _ in range(meta['count']):
        n,m=struct.unpack_from('<HH',data,pos)
        ids=np.frombuffer(data,dtype='<u4',count=n,offset=pos+4)
        assert ids[0]==151643 and ids[-1]==151645 and 0<m<n<=4096
        if eos!=151645:
            ids[-1]=eos
        yield ids,weights[:m]
        pos+=4+n*4
    assert pos==len(data)


if __name__=='__main__':
    build()
