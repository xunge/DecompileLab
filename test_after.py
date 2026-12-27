import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import after_scale as flow


class AfterScaleTest(unittest.TestCase):
    def test_barriers(self):
        events=[]
        with TemporaryDirectory() as d,patch.object(flow,'ROOT',Path(d)), \
             patch.object(flow,'completed',return_value=True), \
             patch.object(flow,'evaluate_all',side_effect=lambda x:events.append(('eval',x))), \
             patch.object(flow,'train_one',side_effect=lambda g,k:events.append((g,k))), \
             patch.object(flow,'report'):
            flow.main()
        self.assertEqual(events[0],('eval',flow.FIRST))
        self.assertCountEqual(events[1:3],[('0','ds67-full'),('1','q7-full')])
        self.assertEqual(events[3],('eval',flow.LAST))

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
        with TemporaryDirectory() as d,patch.object(flow,'ROOT',Path(d)), \
             patch.object(flow,'completed',return_value=True), \
             patch.object(flow,'evaluate_all',side_effect=RuntimeError), \
             patch.object(flow,'train_one') as train:
            with self.assertRaises(RuntimeError):
                flow.main()
            train.assert_not_called()
