"""Pre-tokenize both representations once, including while prepare.py writes."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import struct
import time

import numpy as np
from transformers import PreTrainedTokenizerFast
from experiments.ablation.train import encode
from prepare import MODEL

ROOT = Path('runs')
PAIRS = ROOT/'pairs.jsonl'
INDEX = ROOT/'tokens.json'


def signature():
    files = [Path('experiments/ablation/train.py'),Path('prepare.py'),Path(MODEL)/'tokenizer.json',
             Path(MODEL)/'tokenizer_config.json']
    return hashlib.sha256(b''.join(f.read_bytes() for f in files)).hexdigest()


def source(follow):
    with (PAIRS if PAIRS.exists() or not follow else PAIRS.with_suffix('.tmp')).open('rb') as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if line.endswith(b'\n'):
                yield json.loads(line)
            elif follow and not PAIRS.exists():
                f.seek(pos)
                time.sleep(2)
            elif pos == os.fstat(f.fileno()).st_size:
                break
            else:
                raise ValueError(f'incomplete pair at {pos}')


def build(follow):
    tok = PreTrainedTokenizerFast.from_pretrained(MODEL,local_files_only=True)
    stats = Counter()
    sig = signature()
    files = [ROOT/(k+'.bin') for k in ('original','alias')]
    INDEX.unlink(missing_ok=True)
    with files[0].open('wb') as original, files[1].open('wb') as alias:
        for x in source(follow):
            stats['pairs'] += 1
            a = encode(tok,x,'evidence',4096)
            b = encode(tok,x,'both',4096)
            if not (a and b):
                stats['over_limit'] += 1
                continue
            stats[x['opt']] += 1
            stats['renamed'] += a['input_ids'] != b['input_ids']
            stats['discounted'] += a['weights'][-1] < 1
            for row,out,key in ((a,original,'original'),(b,alias,'alias')):
                ids = row['input_ids']
                start = next(i for i,y in enumerate(row['labels']) if y!=-100)
                stats[key+'_tokens'] += len(ids)
                stats[key+'_target'] += len(ids)-start
                out.write(struct.pack('<HH',len(ids),len(ids)-start))
                out.write(np.asarray(ids,dtype='<u2').tobytes())
                out.write(np.asarray(row['weights'][start:],dtype='<f4').tobytes())
            if stats['pairs'] % 10000 == 0:
                print(stats, flush=True)
    meta = dict(signature=sig,size=PAIRS.stat().st_size,mtime=PAIRS.stat().st_mtime_ns,
                stats=stats)
    tmp = INDEX.with_suffix('.tmp')
    tmp.write_text(json.dumps(meta,indent=2))
    tmp.replace(INDEX)
    print(stats)


def load(variant):
    meta = json.loads(INDEX.read_text())
    if (meta['signature'],meta['size'],meta['mtime']) != (signature(),PAIRS.stat().st_size,PAIRS.stat().st_mtime_ns):
        raise ValueError('stale cache, rerun cache.py')
    name = 'alias' if variant in ('both','alias') else 'original'
    data = np.memmap(ROOT/(name+'.bin'),mode='r',dtype='u1')
    pos = 0
    for _ in range(meta['stats']['pairs']-meta['stats']['over_limit']):
        n,m = struct.unpack_from('<HH',data,pos)
        pos += 4
        ids = np.frombuffer(data,dtype='<u2',count=n,offset=pos)
        pos += n*2
        w = np.frombuffer(data,dtype='<f4',count=m,offset=pos)
        pos += m*4
        yield ids, (w if variant in ('evidence','both') else np.broadcast_to(np.float32(1),m))
    if pos != len(data):
        raise ValueError('cache length mismatch')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--follow',action='store_true')
    build(p.parse_args().follow)
