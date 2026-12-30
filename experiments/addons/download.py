"""Fetch pinned model snapshots, resuming incomplete files and checking Hub digests."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

MODELS=Path('/home/jiang/share/model')
ROOT=Path('runs/addons')
REPOS={
    'jt':('JT-LM/JT-Coder-8B-Instruct','9160d51e9acaae266cfef8493ea25d15e7ed6904'),
    'yi-it':('01-ai/Yi-Coder-9B-Chat','356a1f8d4e4a606d0b879e54191ca809918576b8'),
    'gemma-it':('google/codegemma-7b-it','078cdc51070553d1636d645c9a238f3b0914459a'),
    'iq':('IQuestLab/IQuest-Coder-V1-7B-Instruct','4b9526e2a61b234d3182d0a0909659d668d3b233'),
    'seed':('ByteDance-Seed/Seed-Coder-8B-Instruct','1c5af72afa21c22c9272a0b60a3a404195e88fcd'),
    'seed-base':('ByteDance-Seed/Seed-Coder-8B-Base','049f843238b40ea67671836204f3d8585a679327'),
}


def valid(path,item):
    if not path.exists() or path.stat().st_size!=item['size']:
        return False
    if 'lfs' in item:
        with path.open('rb') as stream:
            return hashlib.file_digest(stream,'sha256').hexdigest()==item['lfs']['sha256']
    prefix=f"blob {item['size']}\0".encode()
    return hashlib.sha1(prefix+path.read_bytes()).hexdigest()==item['blobId']


def download_file(key,url,tmp):
    cmd=['curl','-fsSL','--proto','=https','--connect-timeout','20','--speed-limit','4096',
         '--speed-time','90','-C','-','-o',str(tmp),url]
    if key!='gemma-it':
        return subprocess.run(cmd)
    from huggingface_hub import get_token
    while True:
        token=get_token()
        if token:
            auth='header = "Authorization: Bearer '+token+'"'
            result=subprocess.run(cmd+['-K','-','-w','%{http_code}'],input=auth,text=True,stdout=subprocess.PIPE)
            if result.stdout not in ('401','403'):
                return result
        print('Waiting for Hugging Face login and CodeGemma IT access',flush=True)
        time.sleep(60)


def main(key):
    repo,rev=REPOS[key]
    dst=MODELS/repo.split('/')[1]
    dst.mkdir(exist_ok=True)
    ROOT.mkdir(parents=True,exist_ok=True)
    manifest=ROOT/(key+'.json')
    if not manifest.exists():
        url=f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true'
        manifest.write_bytes(subprocess.check_output(['curl','-fsSL','--retry','8','--retry-all-errors',url]))
    meta=json.loads(manifest.read_text())
    assert (meta['id'],meta['sha'])==(repo,rev)
    def fetch(f):
        name=f['rfilename']
        final=dst/name
        if valid(final,f):
            return
        if final.exists():
            raise ValueError(f'Unexpected existing file {final}')
        tmp=dst/(name+'.part')
        url=f'https://huggingface.co/{repo}/resolve/{rev}/{name}?download=true'
        for i in range(100):
            if not tmp.exists() or tmp.stat().st_size<f['size']:
                download_file(key,url,tmp)
            if valid(tmp,f):
                tmp.replace(final)
                print('verified',name,flush=True)
                return
            if tmp.exists() and tmp.stat().st_size>=f['size']:
                tmp.unlink()
            time.sleep(min(i+2,30))
        raise RuntimeError(name)
    files=[f for f in meta['siblings'] if '/' not in f['rfilename'] and not f['rfilename'].startswith('.')]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch,sorted(files,key=lambda f:f['size'])))
    (ROOT/(key+'.verified')).write_text(rev)


if __name__=='__main__':
    main(sys.argv[1])
