import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.local_gcc.build import EVAL, rebuild
from experiments.local_gcc.queue import KEYS
from experiments.scaling import scale_eval


class LocalTest(unittest.TestCase):
    def test_rebuild(self):
        row=json.loads(EVAL.read_text())[0]
        copy=rebuild(row)
        self.assertTrue(copy['input_asm_prompt'].startswith('<func0>:\nendbr64\n'))
        self.assertNotIn('<main>:',copy['input_asm_prompt'])
        for key in ('task_id','type','c_func','c_test'):
            self.assertEqual(row[key],copy[key])
        self.assertEqual(len(set(KEYS)),17)

    def test_isolated_scores(self):
        with TemporaryDirectory() as folder, patch('torch.cuda.device_count',return_value=1), \
             patch('evaluate.generate',side_effect=lambda p,rows,n:iter(r['c_func'] for r in rows)), \
             patch.object(scale_eval,'score',return_value=('pass','pass')), patch('builtins.print'):
            out=Path(folder)/'new'
            scale_eval.run('liger',24,benchmark=EVAL,output=out,framework=Path(folder))
            self.assertEqual(json.loads((out/'scores.json').read_text())['audited']['all']['pass'],656)
            self.assertFalse((Path(folder)/'scores.json').exists())
