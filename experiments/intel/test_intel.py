import json
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

from experiments.intel import compare
from experiments.intel.build import convert
from prepare import compile_pair, fingerprint


class IntelTest(unittest.TestCase):
    def test_pair(self):
        src='int test_ptr(int *x, int *y) {return *x + *y;}'
        old=compile_pair((fingerprint(src),'test_ptr',src))
        new=json.loads(convert(json.dumps(old)))
        for k in ('src','name','opt','key'):
            self.assertEqual(old[k],new[k])
        self.assertIn('%',old['asm'])
        self.assertIn('DWORD PTR [',new['asm'])

    def test_comparison(self):
        with TemporaryDirectory() as d, patch.object(compare,'ROOT',Path(d)/'intel'), \
             patch.object(compare,'ATT',Path(d)/'att'):
            self.assertIsNone(compare.compare())
            for root in (compare.ROOT,compare.ATT):
                folder=root/'q15'
                folder.mkdir(parents=True)
                with (folder/'predictions.jsonl').open('w') as f:
                    for i in range(164):
                        for j in range(4):
                            ok=root==compare.ROOT and j==1
                            print(json.dumps(dict(task=i,opt='O'+str(j),status='pass' if ok else 'test_fail',
                                                  audited='test_fail')),file=f)
            result=compare.compare()
            self.assertEqual(result['status']['intel_minus_att_pp'],25)
            self.assertEqual(result['audited']['ci95_pp'],[0,0])
