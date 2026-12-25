"""Single-rank ColossalAI SFT. CPU mode is one diagnostic update only."""
import argparse
from array import array
import inspect
import json
import math
import os
import random
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
from prepare import MODEL, normalize

FRAME = '/home/jiang/share/project/jiang/DecIR/train'
SIGNAL = re.compile(r'\b(?:return|if|else|while|for|break|continue|switch|case|sizeof|unsigned|int|long|float|double|char|short|void|bool)\b|\b\d\w*|[-+*/%<>=!&^|~?\[\]]')


def prompt(asm):
    return '# This is the assembly code:\n'+normalize(asm)+'\n# What is the source code?\n'


def encode(tok, pair, variant, limit):
    src, asm, name = (pair[k] for k in ('src', 'asm', 'name'))
    if variant in ('alias', 'both') and not re.search(r'\bfunc0\b', src):
        # Only rename the function symbol, never text in literals or comments.
        expr = r'\b'+re.escape(name)+r'\b'
        if len(re.findall(expr, src)) == 1:
            src = re.sub(expr, 'func0', src)
            asm = asm.replace('<'+name+'>', '<func0>').replace('<'+name+'+', '<func0+')
    prefix = [tok.bos_token_id]+tok.encode(prompt(asm), add_special_tokens=False)
    y = tok(src, add_special_tokens=False, return_offsets_mapping=True)
    target = y.input_ids+[tok.eos_token_id]
    if len(prefix)+len(target) > limit:
        return
    weights = [1.] * len(target)
    if variant in ('evidence', 'both'):
        # Discount long source with few remaining instructions after optimization.
        ops = sum(not line.startswith(('endbr', 'ret', 'nop')) and 'R_X86_' not in line
                  for line in asm.splitlines()[1:])
        confidence = min(1., (ops+2)*6/len(target))
        weights = [(1.6 if SIGNAL.search(src[i:j]) else 1.) for i,j in y.offset_mapping]+[1.]
        weights = [w*max(.2, confidence) for w in weights]
    return dict(input_ids=prefix+target, labels=[-100]*len(prefix)+target,
                weights=[0.]*len(prefix)+weights)


def matched(tok, pair, variant, limit):
    # Compare the intersection of both lengths in every arm.
    row = encode(tok, pair, variant, limit)
    alternate = 'base' if variant in ('alias', 'both') else 'alias'
    if row and encode(tok, pair, alternate, limit):
        # Keep only one copy of token IDs in host RAM.
        first = next(i for i, y in enumerate(row['labels']) if y != -100)
        return (array('I', row['input_ids']), array('f', row['weights'][first:]))


def expand(row):
    ids, weights = row
    n = len(ids)-len(weights)
    return dict(input_ids=ids.tolist(), labels=[-100]*n+ids[n:].tolist(),
                weights=[0.]*n+weights.tolist())


def objective(logits, labels, weights):
    active = labels[:, 1:] != -100
    losses = F.cross_entropy(logits[:, :-1][active].float(), labels[:, 1:][active], reduction='none')
    w = weights[:, 1:][active]
    return (losses*w).sum(), w.sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pairs', type=Path, default=Path('runs/pairs.jsonl'))
    p.add_argument('--model', default=MODEL)
    p.add_argument('--frame', default=os.getenv('COLOSSAL_FRAME', FRAME))
    p.add_argument('--variant', choices=['base','alias','evidence','both'], default='base')
    p.add_argument('--limit', type=int, default=4096)
    p.add_argument('--batch', type=int, default=2)
    p.add_argument('--accum', type=int, default=16)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--cpu-smoke', action='store_true')
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    torch.manual_seed(42)
    tok = PreTrainedTokenizerFast.from_pretrained(a.model, local_files_only=True)
    tok.padding_side = 'right'
    smoke = a.cpu_smoke
    if smoke:
        a.batch = a.accum = 1
        def collate(items):
            return {k: torch.tensor([x[k] for x in items]) for k in ('input_ids','labels')}
    else:
        if torch.cuda.device_count() != 1 or int(os.environ['WORLD_SIZE']) != 1:
            raise RuntimeError('Requires one visible GPU and one torchrun rank')
        sys.path.insert(0, a.frame)
        from colossal_llama.dataset.loader import DataCollatorForSupervisedDataset
        import colossalai
        from colossalai.booster import Booster
        from colossalai.booster.plugin import LowLevelZeroPlugin
        launch = colossalai.launch_from_torch
        launch(**({'config': {}} if 'config' in inspect.signature(launch).parameters else {}))
        booster = Booster(plugin=LowLevelZeroPlugin(stage=2, precision='bf16', max_norm=1.0))
        collate = DataCollatorForSupervisedDataset(tok, max_length=a.limit, padding='longest')
    rows = []
    if (not smoke and a.pairs == Path('runs/pairs.jsonl') and a.model == MODEL
            and a.limit == 4096 and Path('runs/tokens.json').exists()):
        from cache import load
        rows = list(load(a.variant))
    else:
        with a.pairs.open() as f:
            for line in f:
                item = matched(tok, json.loads(line), a.variant, a.limit)
                if item:
                    rows.append(item)
                    if smoke:
                        break
    if not rows:
        raise ValueError('no usable rows')
    rng = random.Random(42)
    rng.shuffle(rows)
    rows.sort(key=lambda x: len(x[0]))
    batches = [rows[i:i+a.batch] for i in range(0,len(rows),a.batch)]
    rng.shuffle(batches)
    steps = math.ceil(len(batches)/a.accum)
    print(a, 'examples', len(rows), 'steps', steps, flush=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, local_files_only=True,
                torch_dtype=torch.float32, attn_implementation='sdpa')
    model.requires_grad_(True).train()
    model.config.use_cache = False
    if not smoke:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(.9,.95),
                                  weight_decay=.1, foreach=False)
    if not smoke:
        model, optimizer, *_ = booster.boost(model=model, optimizer=optimizer)
    for step, start in enumerate(range(0,len(batches),a.accum), 1):
        group = [[expand(x) for x in batch] for batch in batches[start:start+a.accum]]
        mass = sum(sum(x['weights']) for batch in group for x in batch)
        warm = max(1,round(.03*steps))
        factor = step/warm if step <= warm else .55+.45*math.cos(math.pi*(step-warm)/(steps-warm))
        for g in optimizer.param_groups:
            g['lr'] = a.lr*factor
        optimizer.zero_grad()
        value = 0.
        for items in group:
            b = collate(items)
            b['attention_mask'] = torch.arange(b['input_ids'].size(1))[None,:] < torch.tensor(
                [len(x['input_ids']) for x in items])[:,None]
            w = torch.nn.utils.rnn.pad_sequence([torch.tensor(x['weights']) for x in items],batch_first=True)
            if not smoke:
                b = {k:v.cuda() for k,v in b.items()}
                w = w.cuda()
            labels = b.pop('labels')
            loss = objective(model(**b).logits, labels, w)[0]/mass
            if not torch.isfinite(loss):
                raise FloatingPointError(step)
            if smoke:
                loss.backward()
                assert all(p.grad is not None for p in model.parameters())
                probe = model.lm_head.weight[0].detach().clone()
            else:
                booster.backward(loss=loss, optimizer=optimizer)
            value += loss.item()
        optimizer.step()
        print(step, value, flush=True)
    if smoke:
        assert not torch.equal(probe, model.lm_head.weight[0])
        print('updated',sum(p.numel() for p in model.parameters()),'trainable parameters; no checkpoint')
    else:
        out = a.out or Path('runs')/a.variant
        out.mkdir(parents=True, exist_ok=True)
        booster.save_model(model, str(out), shard=True)
        tok.save_pretrained(out)
        from transformers import AutoConfig
        AutoConfig.from_pretrained(a.model).save_pretrained(out)
        (out/'done').touch()


if __name__ == '__main__':
    main()
