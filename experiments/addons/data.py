"""Retokenize the exact strings used to construct the AT&T Qwen baseline."""
from itertools import islice
import json
import struct
import sys

import numpy as np
from transformers import AutoTokenizer,PreTrainedTokenizerFast
from cache import load
from prepare import MODEL
from experiments.addons.download import MODELS, ROOT, REPOS

SPECIAL={'jt':(151643,151645,151643),'yi-it':(1,7,0),'gemma-it':(2,1,0),'iq':(1,75864,75869),'seed':(0,2,1),'seed-base':(0,2,1)}
COUNTS={'jt':7822839808,'yi-it':8829407232,'gemma-it':8537680896,'iq':7612810240,'seed':8250462208,'seed-base':8250462208}


def tokenizer(key):
    path=MODELS/REPOS[key][0].split('/')[1]
    loader=AutoTokenizer if key=='yi-it' else PreTrainedTokenizerFast
    tok=loader.from_pretrained(path,local_files_only=True)
    if key=='jt' and tok.bos_token_id is None:
        tok.bos_token=tok.convert_ids_to_tokens(SPECIAL[key][0])
    assert (tok.bos_token_id,tok.eos_token_id,tok.pad_token_id)==SPECIAL[key]
    return tok


def build(key):
    out=ROOT/key
    out.mkdir(exist_ok=True,parents=True)
    tok=tokenizer(key)
    old=PreTrainedTokenizerFast.from_pretrained(MODEL,local_files_only=True).backend_tokenizer
    stream=load('base')
    n=nt=ny=peak=0
    skipped=[]
    with (out/'data.tmp').open('wb') as f:
        while batch:=list(islice(stream,512)):
            texts=[part.tolist() for ids,w in batch for part in (ids[1:-len(w)],ids[-len(w):-1])]
            decoded=old.decode_batch(texts,skip_special_tokens=False)
            encoded=tok.backend_tokenizer.encode_batch(decoded,add_special_tokens=False)
            for prompt,src in zip(encoded[::2],encoded[1::2],strict=True):
                ids=[tok.bos_token_id]+prompt.ids+src.ids+[tok.eos_token_id]
                peak=max(peak,len(ids))
                if len(ids)>4096:
                    skipped.append(n+len(skipped))
                    continue
                y=len(src.ids)+1
                f.write(struct.pack('<HH',len(ids),y))
                f.write(np.asarray(ids,dtype='<u4').tobytes())
                nt+=len(ids)
                ny+=y
                n+=1
            if (n+len(skipped))%16384==0:
                print(n,len(skipped),peak,flush=True)
    assert n+len(skipped)==213642
    (out/'data.tmp').replace(out/'data.bin')
    info=dict(count=n,tokens=nt,targets=ny,over_limit=len(skipped),peak=peak,
              bytes=(out/'data.bin').stat().st_size,revision=REPOS[key][1])
    (out/'excluded.json').write_text(json.dumps(skipped))
    (out/'data.json').write_text(json.dumps(info,indent=2))
    print(info)


def samples(key):
    folder=ROOT/key
    info=json.loads((folder/'data.json').read_text())
    data=np.memmap(folder/'data.bin',mode='c',dtype='u1')
    assert len(data)==info['bytes'] and info['revision']==REPOS[key][1]
    pos=0
    weights=np.ones(4096,dtype=np.float32)
    for _ in range(info['count']):
        n,y=struct.unpack_from('<HH',data,pos)
        ids=np.frombuffer(data,dtype='<u4',count=n,offset=pos+4)
        assert 0<y<n<=4096 and (ids[0],ids[-1])==SPECIAL[key][:2]
        yield ids,weights[:y]
        pos+=4+4*n
    assert pos==len(data)


if __name__=='__main__':
    build(sys.argv[1])
