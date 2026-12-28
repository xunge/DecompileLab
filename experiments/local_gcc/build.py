"""Rebuild HumanEval-Decompile from reference C, retaining linked addresses."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

from prepare import EVAL, normalize

ROOT = Path('runs/local_gcc')
DATA = ROOT/'benchmark.json'
FLAGS = ['-std=gnu11', '-fcf-protection=branch', '-fPIE', '-pie']


def rebuild(row, *, intel=False):
    with tempfile.TemporaryDirectory() as directory:
        source = row['c_func']+'\n'+row['c_test']+'\n'
        proc = subprocess.run(['gcc', *FLAGS, '-'+row['type'], '-x', 'c', '-', '-lm', '-o', 'prog'],
                              cwd=directory, input=source, capture_output=True, text=True, timeout=20)
        if proc.returncode:
            raise RuntimeError((row['task_id'],row['type'],proc.stderr))
        dump = subprocess.check_output(['objdump','-d',*(['-M','intel'] if intel else []),'--disassemble=func0','prog'],
                                       cwd=directory, text=True)
        body = dump.split('<func0>:\n',1)[1].split('\n\n',1)[0]
        lines = ['<func0>:']
        for line in body.splitlines():
            # Match the benchmark's last tab field, including wrapped byte tails.
            if re.match(r'^\s*[0-9a-f]+:',line):
                asm = line.split('\t')[-1].partition('#')[0].strip()
                if asm:
                    lines.append(asm)
        assert lines[1]=='endbr64' and len(lines)>2, (row['task_id'],lines)
        return dict(row,input_asm_prompt='\n'.join(lines)+'\n')


def main():
    rows=json.loads(EVAL.read_text())
    assert len(rows)==656 and {(r['task_id'],r['type']) for r in rows}=={
        (i,'O'+str(j)) for i in range(164) for j in range(4)}
    with ThreadPoolExecutor(6) as pool:
        local=list(pool.map(rebuild,rows))
    payload=json.dumps(local,ensure_ascii=False).encode()
    ROOT.mkdir(parents=True,exist_ok=True)
    if DATA.exists() and DATA.read_bytes()!=payload:
        raise RuntimeError('Existing benchmark differs. Archive runs/local_gcc before rebuilding.')
    meta={tool:subprocess.check_output([tool,'--version'],text=True).splitlines()[0]
          for tool in ['gcc','objdump','ld']}
    meta.update(flags=FLAGS,sha256=hashlib.sha256(payload).hexdigest(),
                original_sha256=hashlib.sha256(EVAL.read_bytes()).hexdigest(),
                equal_prompts=sum(normalize(a['input_asm_prompt'])==normalize(b['input_asm_prompt'])
                                  for a,b in zip(rows,local)))
    print(meta)
    DATA.with_suffix('.tmp').write_bytes(payload)
    DATA.with_suffix('.tmp').replace(DATA)
    (ROOT/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    main()
