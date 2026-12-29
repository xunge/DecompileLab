"""Audit C literals, independent assembly symbol positions and the training batch plan."""
from collections import Counter
import json
import re

from experiments.source_norm.normalize import ROOT,assembly

# Consume comments and literals before identifiers, including escaped quotes.
TOKENS=re.compile(r"""//[^\n]*|/\*.*?\*/|(?:u8|[LuU])?(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(?P<id>[A-Za-z_]\w*)|(?:\d|\.\d)(?:[eEpP][+-]|[\w.])*""",re.S)
SYMS=re.compile(r'(?:<|R_X86_64_\w+\s+)([A-Za-z_]\w*)')


def skeleton(src):
    return TOKENS.sub(lambda m:'_' if m['id'] else m[0],src)


def audit():
    stats=Counter()
    with open('runs/pairs.jsonl') as pairs,(ROOT/'mapped.jsonl').open() as transformed:
        for before,after in zip(pairs,transformed,strict=True):
            key,source,status,names=json.loads(after)
            pair=json.loads(before)
            assert pair['key']==key
            stats['pairs']+=1
            if status!='normalized':
                assert not names and pair['src']==source
                continue
            assert skeleton(source)==skeleton(pair['src']),key
            raw=pair['asm']
            result=assembly(raw,names)
            assert SYMS.findall(result)==[names.get(x,x) for x in SYMS.findall(raw)],key
            assert SYMS.sub('_',raw)==SYMS.sub('_',result),key
            stats['checked']+=1
            stats['with_helper_relocation']+=any(names.get(x)=='func1' for x in SYMS.findall(raw))
    assert stats['pairs']==216985
    print(stats,flush=True)
    (ROOT/'audit.json').write_text(json.dumps(stats,indent=2))


def check_training():
    from experiments.source_norm.data import samples,META
    from experiments.frameworks.base_gpu import plan
    info=json.loads(META.read_text())
    rows=list(samples())
    assert len(rows)==info['examples']==213642
    assert sum(len(ids) for ids,w in rows)==info['tokens']
    assert sum(len(w) for ids,w in rows)==info['targets']
    groups=plan(4,42,rows,4096)
    assert len(groups)==6677
    # Baseline shuffles 8-row chunks before collecting four per update.
    # Its short 2-row chunk falls in update 429, not in the final group.
    sizes=[sum(map(len,g)) for g in groups]
    assert sum(sizes)==len(rows)
    assert [(i,n) for i,n in enumerate(sizes,1) if n!=32]==[(429,26),(6677,16)]
    assert all(1<=len(b)<=4 and len(b)*max(len(x) for x,_ in b)<=4096 for g in groups for b in g)
    print('validated',len(rows),'examples',len(groups),'updates',flush=True)


if __name__=='__main__':
    import sys
    if '--training' in sys.argv:
        check_training()
    else:
        audit()
