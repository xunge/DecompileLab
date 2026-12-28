import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import experiments.full_tuning.after_scale as flow


class AfterScaleTest(unittest.TestCase):
    def test_barriers(self):
        events=[]
        with TemporaryDirectory() as d,patch.object(flow,'ROOT',Path(d)), \
             patch.object(flow,'completed',return_value=True), \
             patch.object(flow,'scored',return_value=True), \
             patch.object(flow,'evaluate_all',side_effect=lambda keys,gpus=('0','1'):events.append((keys,gpus))), \
             patch.object(flow,'train_one',side_effect=lambda g,k:events.append((g,k))), \
             patch.object(flow,'report'):
            flow.main()
        self.assertEqual(events[-1],(flow.LAST,('0','1')))
        self.assertLess(events.index((flow.READY,('1',))),events.index(('1','ds67-full')))
        self.assertLess(events.index((('q32',),('0',))),events.index(('0','q7-full')))
        self.assertEqual(len(flow.READY),7)

    def test_block_incomplete_results(self):
        with TemporaryDirectory() as d,patch.object(flow,'ROOT',Path(d)):
            out=Path(d)/'q7'
            out.mkdir()
            scores={k:{'all':{'pass':656},**{'O'+str(i):{'pass':164} for i in range(4)}}
                    for k in ('status','audited')}
            scores['audited']['O3']['pass']-=1
            (out/'scores.json').write_text(json.dumps(scores))
            self.assertFalse(flow.scored('q7'))
            self.assertFalse(flow.completed('q7'))

    def test_no_training_after_failed_eval(self):
        with patch.object(flow,'scored',return_value=True), \
             patch.object(flow,'evaluate_all',side_effect=RuntimeError), \
             patch.object(flow,'train_one') as train:
            with self.assertRaises(RuntimeError):
                flow.gpu1_lane()
            train.assert_not_called()
