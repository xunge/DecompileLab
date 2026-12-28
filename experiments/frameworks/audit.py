"""Recheck passing binaries with a GCC scope guard on the test main()."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
import sys

from evaluate import check
from experiments.frameworks.full_compare import ROOT, ENGINES, EXTRA
from prepare import EVAL


def main(engines):
    tasks=json.loads(EVAL.read_text())
    tests={(x['task_id'],x['type']):x['c_test'] for x in tasks}
    def replay(x):
        test=tests[x['task'],x['opt']]
        if x['status']=='pass':
            for _ in range(3):
                x['status']=check(x['src'],test,require_return=True)
                if x['status']!='pass':
                    break
        return x
    with ThreadPoolExecutor(6) as pool:
        ref=[dict(task=x['task_id'],opt=x['type'],status='pass',src=x['c_func']) for x in tasks[::4]]
        assert len(ref)==164 and all(x['status']=='pass' for x in pool.map(replay,ref))
        assert check('void func0(){exit(0);}', 'int main(){func0();return 0;}',require_return=True)=='early_exit'
        for engine in engines:
            out=ROOT/engine
            rows=list(map(json.loads,(out/'predictions.jsonl').read_text().splitlines()))
            assert len(rows)==656
            raw={(x['task'],x['opt']) for x in rows if x['status']=='pass'}
            checked=list(pool.map(replay,rows))
            delta=[(x['task'],x['opt'],x['status']) for x in checked
                   if (x['task'],x['opt']) in raw and x['status']!='pass']
            print(engine,Counter(x['status'] for x in checked),delta,flush=True)
            (out/'audited.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in checked))


if __name__=='__main__':
    main(sys.argv[1:] or ENGINES+EXTRA)
