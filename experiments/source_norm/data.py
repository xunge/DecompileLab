"""Only replace target IDs. Require exact agreement with every baseline example."""
from collections import Counter
from itertools import islice
from pathlib import Path
import hashlib
import json
import struct

import numpy as np
from tokenizers import Tokenizer

from cache import load
from experiments.ablation.train import prompt
from prepare import MODEL

ROOT=Path('runs/source_norm')
DATA=ROOT/'targets.bin'
META=ROOT/'data.json'


def pairs():
    with open('runs/pairs.jsonl') as before,(ROOT/'transformed.jsonl').open() as after:
        for line,change in zip(before,after,strict=True):
            pair=json.loads(line)
            key,src,status=json.loads(change)
            assert key==pair['key']
            yield pair,src,status


def build():
    tokenizer=Tokenizer.from_file(MODEL+'/tokenizer.json')
    stats=Counter()
    stream=pairs()
    base=iter(load('base'))
    current=next(base)
    tmp=DATA.with_suffix('.tmp')
    with tmp.open('wb') as out,(ROOT/'selection.jsonl').open('w') as log:
        while batch:=list(islice(stream,512)):
            texts=[t for p,s,_ in batch for t in (prompt(p['asm']),p['src'],s)]
            enc=tokenizer.encode_batch(texts,add_special_tokens=False)
            for (pair,src,status),prefix,old,new in zip(batch,enc[::3],enc[1::3],enc[2::3],strict=True):
                ids=[32013]+prefix.ids+old.ids+[32014]
                if current is None or len(ids)!=len(current[0]) or ids!=current[0].tolist():
                    stats['outside_baseline']+=1
                    continue
                assert len(old.ids)+1==len(current[1])
                current=next(base,None)
                if len(prefix.ids)+len(new.ids)+2>4096:
                    status='length'
                target=(new.ids if status=='normalized' else old.ids)+[32021]
                assert max(target)<65536
                out.write(struct.pack('<H',len(target)))
                out.write(np.asarray(target,dtype='<u2').tobytes())
                print(json.dumps([pair['key'],status]),file=log)
                stats[status]+=1
                stats['examples']+=1
                stats['tokens']+=1+len(prefix.ids)+len(target)
                stats['targets']+=len(target)
            if stats['examples']+stats['outside_baseline']>0 and (stats['examples']+stats['outside_baseline'])%16384==0:
                print(stats,flush=True)
    assert current is None and stats['examples']==213642 and stats['outside_baseline']==3343,stats
    assert stats['tokens']-stats['targets']==142474583-29292937
    with tmp.open('rb') as f:
        meta=dict(stats,sha256=hashlib.file_digest(f,'sha256').hexdigest())
    tmp.replace(DATA)
    META.write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)


def samples():
    meta=json.loads(META.read_text())
    with DATA.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==meta['sha256']
    data=np.memmap(DATA,mode='r',dtype='u1')
    pos=nt=ny=0
    ones=np.ones(4096,dtype=np.float32)
    for ids,w in load('base'):
        n,=struct.unpack_from('<H',data,pos)
        y=np.frombuffer(data,dtype='<u2',count=n,offset=pos+2)
        row=np.concatenate((ids[:-len(w)],y))
        assert 0<n<len(row)<=4096 and row[0]==32013 and row[-1]==32021
        yield row,ones[:n]
        nt+=len(row)
        ny+=n
        pos+=2+2*n
    assert (nt,ny,pos)==(meta['tokens'],meta['targets'],len(data))


if __name__=='__main__':
    build()
