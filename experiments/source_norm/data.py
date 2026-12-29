"""Build aligned assembly/source pairs, preserving the exact baseline cohort."""
from collections import Counter
from itertools import islice
import hashlib
import json
import struct
import sys

import numpy as np
from tokenizers import Tokenizer

from cache import load
from experiments.ablation.train import prompt
from experiments.source_norm.normalize import ROOT,assembly,SYMBOL
from prepare import MODEL

DATA=ROOT/'joint.bin'
META=ROOT/'joint.json'
INDEX=ROOT/'selection.jsonl'


def pairs():
    with open('runs/pairs.jsonl') as before,(ROOT/'mapped.jsonl').open() as after:
        for line,change in zip(before,after,strict=True):
            pair=json.loads(line)
            key,src,status,symbols=json.loads(change)
            assert key==pair['key']
            asm=assembly(pair['asm'],symbols)
            name=pair['name']
            assert asm.startswith('<'+symbols.get(name,name)+'>:')
            old=[m['name'] for m in SYMBOL.finditer(pair['asm'])]
            new=[m['name'] for m in SYMBOL.finditer(asm)]
            assert new==[symbols.get(x,x) for x in old],key
            yield pair,src,status,asm,symbols


def write(out,ids,n):
    out.write(struct.pack('<HH',len(ids),n))
    out.write(np.asarray(ids,dtype='<u2').tobytes())


def build():
    tokenizer=Tokenizer.from_file(MODEL+'/tokenizer.json')
    stream=pairs()
    base=iter(load('base'))
    current=next(base)
    count=skip=0
    with (ROOT/'proposed.bin').open('wb') as out,(ROOT/'proposed.jsonl').open('w') as log:
        while batch:=list(islice(stream,512)):
            texts=[t for p,s,_,a,_ in batch for t in (prompt(p['asm']),p['src'],prompt(a),s)]
            enc=tokenizer.encode_batch(texts,add_special_tokens=False)
            for (pair,src,status,asm,symbols),prefix,old,newprompt,new in zip(batch,*[enc[i::4] for i in range(4)],strict=True):
                original=[32013]+prefix.ids+old.ids+[32014]
                if current is None or len(original)!=len(current[0]) or original!=current[0].tolist():
                    skip+=1
                    continue
                assert len(old.ids)+1==len(current[1])
                current=next(base,None)
                ids=[32013]+newprompt.ids+new.ids+[32021]
                n=len(new.ids)+1
                if len(ids)>4096:
                    status='length'
                if status!='normalized':
                    ids=original[:-1]+[32021]
                    n=len(old.ids)+1
                assert max(ids)<65536
                write(out,ids,n)
                print(json.dumps([pair['key'],status,asm!=pair['asm'],'func1' in symbols.values()]),file=log)
                count+=1
            if (count+skip)%16384==0:
                print(count,skip,flush=True)
    assert current is None and count==213642 and skip==3343,(count,skip)
    print(count,skip,flush=True)


def read(path):
    data=np.memmap(path,mode='r',dtype='u1')
    pos=0
    ones=np.ones(4096,dtype=np.float32)
    while pos<len(data):
        size,n=struct.unpack_from('<HH',data,pos)
        ids=np.frombuffer(data,dtype='<u2',count=size,offset=pos+4)
        assert 0<n<size<=4096 and ids[0]==32013 and ids[-1]==32021
        yield ids,ones[:n]
        pos+=4+2*size
    assert pos==len(data)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def finalize():
    failures=json.loads((ROOT/'gcc_failures.json').read_text())
    stats=Counter()
    tmp=DATA.with_suffix('.tmp')
    with (ROOT/'proposed.jsonl').open() as log,tmp.open('wb') as out,INDEX.open('w') as selection:
        for line,(ids,w),(old,ow) in zip(log,read(ROOT/'proposed.bin'),load('base'),strict=True):
            key,status,changed,helper=json.loads(line)
            if key in failures and status=='normalized':
                status='gcc'
                ids=old.copy()
                ids[-1]=32021
                w=ow
            write(out,ids,len(w))
            if status=='normalized':
                stats['assembly_changed']+=changed
                stats['has_func1']+=helper
            else:
                assert len(w)==len(ow) and np.array_equal(ids[:-1],old[:-1])
            print(json.dumps([key,status]),file=selection)
            stats[status]+=1
            stats['examples']+=1
            stats['tokens']+=len(ids)
            stats['targets']+=len(w)
    assert stats['examples']==213642
    tmp.replace(DATA)
    meta=dict(stats,sha256=digest(DATA))
    META.write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)


def samples():
    meta=json.loads(META.read_text())
    assert digest(DATA)==meta['sha256']
    yield from read(DATA)


if __name__=='__main__':
    if sys.argv[1:]==['--finalize']:
        finalize()
    else:
        build()
