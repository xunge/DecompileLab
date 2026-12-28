"""Build deterministic GCC object pairs from ExeBench. Never run training binaries."""
import argparse
import collections
import hashlib
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

DATA = Path('/home/jiang/share/dataset/train_real_compilable')
EVAL = Path('/home/jiang/share/project/jiang/DecIR/decompile-eval/decompile-eval-executable-gcc-obj.json')
MODEL = '/home/jiang/share/model/deepseek-coder-1.3b-base'
HEADERS = 'stdio stdlib stdint stdbool stddef limits float math string strings ctype assert inttypes errno time complex stdarg'.split()
PRELUDE = ''.join(f'#include <{h}.h>\n' for h in HEADERS)


def rows(path):
    names = ['func_def', 'fname']
    try:
        import pyarrow.parquet as pq
    except ImportError:
        from parquet_local import read
        yield from read(path, names)
    else:
        yield from zip(*(x.to_pylist() for x in pq.read_table(path, columns=names).columns))


def fingerprint(src):
    body = src.partition('{')[2]
    body = re.sub(r'/\*.*?\*/|//[^\n]*', '', body, flags=re.S)
    mapping = {}
    body = re.sub(r'\b[A-Za-z_]\w*', lambda m: mapping.setdefault(m[0], str(len(mapping))+'a'), body)
    return hashlib.sha256(re.sub(r'\s+', '', body).encode()).hexdigest()


def normalize(asm):
    # Keep every nonblank line, including offsets, comments and relocations.
    return '\n'.join(' '.join(line.split()) for line in asm.splitlines() if line.strip())


def candidates(args, stats):
    blocked = {fingerprint(x['c_func']) for x in json.loads(args.benchmark.read_text())}
    seen = set()
    for path in sorted(args.data.glob('*.parquet')):
        for src, name in rows(path):
            stats['read'] += 1
            if not src or not name or name == 'main' or not re.fullmatch(r'[A-Za-z_]\w*', name):
                continue
            if not 35 <= len(src) <= 3000 or '#' in src or not src.strip().endswith('}'):
                continue
            if re.search(r'\b(?:__asm__|asm|__asm|__attribute__|_Pragma)\b', src):
                continue
            if not re.search(r'\b'+name+r'\s*\(', src.partition('{')[0]):
                continue
            key = fingerprint(src)
            if key in blocked:
                stats['blocked'] += 1
                continue
            if key in seen:
                stats['duplicate'] += 1
                continue
            seen.add(key)
            stats['candidate'] += 1
            yield key, name, src.strip()
            if stats['candidate'] == args.limit:
                return


def compile_pair(item, *, intel=False):
    key, name, src = item
    opt = 'O'+str(int(key[:4], 16) % 4)
    with tempfile.TemporaryDirectory() as d:
        def run(cmd, data=None):
            return subprocess.run(cmd, input=data, cwd=d, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, timeout=6, check=True).stdout
        try:
            run(['gcc', '-std=gnu11', '-Werror=implicit-function-declaration',
                 '-Werror=implicit-int', '-fcf-protection=branch', '-fkeep-static-functions',
                 '-fkeep-inline-functions', '-'+opt, '-x', 'c', '-c', '-', '-o', 'f.o'],
                (PRELUDE+src).encode())
            dump = run(['objdump', *(['-M','intel'] if intel else []), '-dr', '--no-show-raw-insn', '--disassemble='+name,
                        'f.o']).decode(errors='replace')
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return
    marker = '<'+name+'>:'
    if marker not in dump:
        return
    lines = dump.partition(marker)[2].split('\n\n')[0].splitlines()
    asm = normalize(marker+'\n'+'\n'.join(re.sub(r'^\s*[0-9a-f]+:\s*', '', x)
                                             if 'R_X86_' not in x else x for x in lines))
    if asm.count('\n') < 2:
        return
    return dict(key=key, name=name, src=src, asm=asm, opt=opt)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--benchmark', type=Path, default=EVAL)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', type=Path, default=Path('runs/pairs.jsonl'))
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    import itertools
    stream = candidates(args, stats)
    tmp = args.out.with_suffix('.tmp')
    with ProcessPoolExecutor(args.workers) as pool, tmp.open('w') as out:
        while batch := list(itertools.islice(stream, 2048)):
            for pair in pool.map(compile_pair, batch, chunksize=8):
                if pair:
                    stats[pair['opt']] += 1
                    out.write(json.dumps(pair)+'\n')
            out.flush()
            print(dict(stats), flush=True)
    if not tmp.stat().st_size:
        raise RuntimeError('no pairs')
    os.replace(tmp, args.out)


if __name__ == '__main__':
    main()
