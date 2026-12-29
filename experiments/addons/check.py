"""Validate data, loading layout and tokenizer round trips before expensive training."""
import json
import tempfile

from transformers import PreTrainedTokenizerFast
from experiments.addons.data import samples,tokenizer,ROOT,REPOS
from experiments.addons.model import validate
from experiments.frameworks.base_gpu import plan


def check(key):
    cfg=validate(key,headers_only=True)
    tok=tokenizer(key)
    with tempfile.TemporaryDirectory() as tmp:
        tok.save_pretrained(tmp)
        restored=PreTrainedTokenizerFast.from_pretrained(tmp,local_files_only=True)
        assert [tok.bos_token_id,tok.eos_token_id,tok.pad_token_id]==[
            restored.bos_token_id,restored.eos_token_id,restored.pad_token_id]
        txt='# This is the assembly code:\n<func0>:\nendbr64\nret\n# What is the source code?\n'
        assert tok.encode(txt)==restored.encode(txt)
    meta=json.loads((ROOT/key/'data.json').read_text())
    rows=list(samples(key))
    assert len(rows)+meta['over_limit']==213642
    assert sum(len(w) for _,w in rows)==meta['targets']
    assert sum(len(ids) for ids,_ in rows)==meta['tokens']
    assert max(int(x.max()) for x,_ in rows)<cfg.vocab_size
    groups=plan(4,42,rows,4096)
    sizes=[sum(map(len,g)) for g in groups]
    assert sum(sizes)==len(rows) and max(sizes)==32 and len(groups)==(len(rows)+31)//32
    assert all(max(len(x) for x,_ in b)*len(b)<=4096 for g in groups for b in g)
    print(key,len(rows),len(groups),max(sum(len(w) for _,w in b) for g in groups for b in g))


if __name__=='__main__':
    import sys
    for name in sys.argv[1:] or REPOS:
        check(name)
