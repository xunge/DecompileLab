import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import retrain


class ReplayTest(unittest.TestCase):
    def test_unique_outputs(self):
        root=Path('runs/retrain/try1')
        self.assertEqual(len({retrain.destination(k,root) for k in retrain.KEYS}),22)
        self.assertEqual(retrain.destination('ds67i-norm',root),root/'source_norm/ds67i-full')

    def test_commands(self):
        with TemporaryDirectory() as tmp, patch('retrain.wait_idle',return_value='GPU-test'), \
                patch('retrain.subprocess.run') as launch:
            previous=Path.cwd()
            try:
                os.chdir(tmp)
                for key in retrain.KEYS:
                    with patch('sys.argv',['retrain.py',key,'--gpu','1']),patch('builtins.print'):
                        retrain.main()
                    args=launch.call_args
                    cmd=args.args[0]
                    env=args.kwargs['env']
                    self.assertEqual(env['BASE_GPU'],'1')
                    self.assertTrue(env['REPLAY_JOB'].startswith('runs/retrain/repeat1/'))
                    if key in retrain.BASE:
                        self.assertEqual(cmd[-1],env['REPLAY_JOB'])
                        self.assertIn('--epoch',cmd)
                    else:
                        self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'GPU-test')
                        self.assertEqual(cmd[2],key)
                self.assertEqual(launch.call_count,22)
                marker=Path('runs/retrain/repeat1/intel/q15/done.json')
                marker.parent.mkdir(parents=True)
                marker.touch()
                with patch('sys.argv',['retrain.py','q15-intel']),patch('builtins.print'), \
                     self.assertRaises(SystemExit):
                    retrain.main()
                self.assertEqual(launch.call_count,22)
            finally:
                os.chdir(previous)
