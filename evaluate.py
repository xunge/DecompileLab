"""Greedy HumanEval-Decompile. Generated programs run in a disposable sandbox."""
import argparse
import collections
import ctypes as c
import json
import os
import re
import subprocess
from pathlib import Path

from prepare import EVAL


def filter_fd():
    lib = c.CDLL('libseccomp.so.2')
    lib.seccomp_init.restype = c.c_void_p
    ctx = c.c_void_p(lib.seccomp_init(0x7fff0000))
    if not ctx:
        raise RuntimeError('seccomp unavailable')
    fd = os.memfd_create('policy')
    for name in (b'socket', b'socketpair', b'ptrace', b'unshare', b'setns', b'mount', b'io_uring_setup'):
        nr = lib.seccomp_syscall_resolve_name(name)
        if nr < 0 or lib.seccomp_rule_add(ctx, 0x50001, nr, 0):
            raise RuntimeError(name)
    if lib.seccomp_export_bpf(ctx, fd):
        raise RuntimeError('seccomp export')
    lib.seccomp_release(ctx)
    os.lseek(fd, 0, 0)
    return fd


def check(src, test, *, require_return=False):
    if re.search(r'(?m)^\s*#\s*(define|undef).*\b(assert|NDEBUG|main)\b',src):
        return 'compile_fail'
    headers = ''.join('#include <'+h+'.h>\n' for h in
                      'stdio stdlib stdbool ctype limits string float math stdint'.split())
    completion = ''
    if require_return:
        # GCC runs cleanup on a normal return/fallthrough, but not on exit(0).
        headers += ('static void eval_complete(int *p) { FILE *f=fopen("main.done","w");'
                    ' if(f){fputc(1,f);fclose(f);} }\n')
        test,n = re.subn(r'\bmain\s*\(\s*\)\s*\{',
            'main(){ int guard __attribute__((cleanup(eval_complete)))=0;\n',test)
        if n!=1:
            raise ValueError('unexpected test entry point')
        completion='; test -s main.done || exit 22'
    code = headers+src+'\n'+test+'\n'
    fd = filter_fd()
    cmd = ['bwrap','--die-with-parent','--new-session','--unshare-pid','--unshare-ipc',
           '--ro-bind','/usr','/usr','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64',
           '--dev','/dev','--tmpfs','/tmp','--chdir','/tmp','--clearenv','--setenv','PATH','/usr/bin',
           '--seccomp',str(fd),'/usr/bin/prlimit','--as=536870912','--cpu=3','--core=0',
           '--fsize=8388608','--','/usr/bin/bash','-c',
           'gcc -std=gnu11 -w -x c - -lm -o prog || exit 20; ./prog || exit 21'+completion]
    try:
        rc = subprocess.run(cmd, input=code.encode(), pass_fds=(fd,), timeout=7,
                            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode
    except subprocess.TimeoutExpired:
        return 'timeout'
    finally:
        os.close(fd)
    if rc not in (0,20,21,22):
        raise RuntimeError(f'sandbox error {rc}')
    return {0:'pass',20:'compile_fail',21:'test_fail',22:'early_exit'}[rc]


def generate(path, tasks, batch_size):
    import torch
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast
    from experiments.ablation.train import prompt
    if torch.cuda.device_count() != 1:
        raise RuntimeError('select a single GPU')
    tok = PreTrainedTokenizerFast.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
                                                torch_dtype=torch.bfloat16).cuda().eval()
    tok.padding_side = 'left'
    with torch.inference_mode():
        for start in range(0,len(tasks),batch_size):
            batch = tasks[start:start+batch_size]
            ids = [[tok.bos_token_id]+tok.encode(prompt(row['input_asm_prompt']),
                    add_special_tokens=False) for row in batch]
            inputs = tok.pad({'input_ids':ids},padding=True,return_attention_mask=True,
                             return_tensors='pt').to('cuda')
            generated = model.generate(**inputs,max_new_tokens=1024,do_sample=False,
                                       pad_token_id=tok.eos_token_id,eos_token_id=tok.eos_token_id)
            width = inputs['input_ids'].shape[1]
            for tokens in generated[:,width:].cpu().tolist():
                yield tok.decode(tokens,skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark',type=Path,default=EVAL)
    p.add_argument('--model',type=Path)
    p.add_argument('--batch-size',type=int,default=24)
    p.add_argument('--self-test',action='store_true')
    args = p.parse_args()
    tasks = json.loads(args.benchmark.read_text())
    assert len(tasks) == len({(x['task_id'],x['type']) for x in tasks}) == 656
    if check('int func0(){return 1;}', 'int main(){return func0()!=1;}') != 'pass':
        raise RuntimeError('sandbox compiler check failed')
    if args.self_test:
        tasks = tasks[::4]
        results = (x['c_func'] for x in tasks)
        path = Path('runs/reference.jsonl')
    else:
        if not args.model:
            p.error('--model required')
        tasks.sort(key=lambda x:len(x['input_asm_prompt']))
        results = generate(args.model,tasks,args.batch_size)
        path = args.model/'predictions.jsonl'
    counts = collections.defaultdict(collections.Counter)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as out:
        for row, src in zip(tasks,results,strict=True):
            status = check(src,row['c_test'])
            for group in (row['type'],'all'):
                counts[group][status] += 1
            print(json.dumps(dict(task=row['task_id'],opt=row['type'],status=status,src=src)),
                  file=out,flush=True)
    tmp.replace(path)
    if not args.self_test:
        (args.model/'scores.json').write_text(json.dumps(counts,indent=2)+'\n')
    for group,cnt in counts.items():
        print(group, dict(cnt), 'pass@1',cnt['pass']/sum(cnt.values()))


if __name__ == '__main__':
    main()
