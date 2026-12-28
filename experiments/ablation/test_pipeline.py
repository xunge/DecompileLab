import json
import unittest
from unittest.mock import patch, Mock

import torch
from transformers import PreTrainedTokenizerFast

import evaluate
from experiments.ablation import schedule
from prepare import MODEL, EVAL, normalize, fingerprint, compile_pair
from experiments.ablation.train import encode, objective


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = PreTrainedTokenizerFast.from_pretrained(MODEL)
        src = 'int square(int x) { return x*x; }'
        cls.x = compile_pair((fingerprint(src),'square',src))

    def test_pair(self):
        self.assertIn('imul',self.x['asm'])
        self.assertEqual(normalize('   foo  $0x4, %edx\n\t00\n'), 'foo $0x4, %edx\n00')
        self.assertEqual(fingerprint(self.x['src']),fingerprint('int foo(int a){return a*a;}'))

    def test_sft(self):
        for variant in ['base','both','alias','evidence']:
            row = encode(self.tok,self.x,variant,4096)
            i = row['weights'].index(next(x for x in row['weights'] if x))
            self.assertEqual(row['labels'][:i],[-100]*i)
            self.assertEqual(row['labels'][i:],row['input_ids'][i:])
            self.assertEqual(row['labels'][-1],self.tok.eos_token_id)
            self.assertIsNone(encode(self.tok,self.x,variant,len(row['labels'])-1))
            if variant in ('alias','both'):
                self.assertIn('int func0',self.tok.decode(row['labels'][i:]))
        logits = torch.randn(1,4,6,requires_grad=True)
        y = torch.tensor([[-100,-100,2,3]])
        total,w = objective(logits,y,torch.tensor([[0.,0.,1.,2.]]))
        expected = -logits.log_softmax(-1)
        torch.testing.assert_close(total/w,(expected[0,1,2]+2*expected[0,2,3])/3)
        total.backward()
        self.assertEqual(logits.grad[0,0].abs().sum(),0)

    def test_eval(self):
        row = json.loads(EVAL.read_text())[0]
        self.assertEqual(evaluate.check(row['c_func'],row['c_test']),'pass')
        self.assertEqual(evaluate.check('bad syntax',row['c_test']),'compile_fail')
        self.assertEqual(evaluate.check('int func0(){return 0;}',row['c_test']),'test_fail')

    def test_schedule(self):
        clock = [0]
        jobs = []
        def dispatch(job,uuid):
            jobs.append((clock[0],uuid,job))
            return Mock(poll=lambda:0,returncode=0)
        with patch.object(schedule.Path,'is_file',return_value=True), \
             patch.object(schedule.Path,'exists',return_value=False), \
             patch.object(schedule,'idle',lambda:{'a','b'} if clock[0]!=12 else {'a'}), \
             patch.object(schedule,'dispatch',dispatch), \
             patch.object(schedule.time,'monotonic',lambda:clock[0]), \
             patch.object(schedule.time,'sleep',lambda t:clock.__setitem__(0,clock[0]+t)):
            schedule.main()
        self.assertEqual(jobs,[(30,'a','base'),(44,'b','both'),(62,'a','alias'),(76,'b','evidence')])
