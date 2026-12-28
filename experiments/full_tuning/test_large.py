import unittest
import tempfile
from pathlib import Path
import torch
from experiments.full_tuning.large_adam import StagedAdam


class LargeAdamTest(unittest.TestCase):
    def test_staged_matches_master(self):
        torch.manual_seed(42)
        working=[torch.nn.Parameter(torch.randn(n,4,dtype=torch.bfloat16)) for n in (3,13,9)]
        fp=[torch.nn.Parameter(p.detach().float()) for p in working]
        ref=torch.optim.AdamW(fp,lr=2e-5,betas=(.9,.95),weight_decay=.1,fused=True)
        test=StagedAdam(working,0,block=11,pin=False)
        with tempfile.TemporaryDirectory() as d:
            for i in range(5):
                for x,y in zip(working,fp):
                    x.grad=torch.randn_like(x)
                    y.grad=x.grad.float()
                torch.nn.utils.clip_grad_norm_(fp,1.)
                ref.step()
                test.step(2e-5)
                for x,y,z in zip(working,fp,test.masters):
                    torch.testing.assert_close(y,z,atol=1e-7,rtol=0)
                    torch.testing.assert_close(x,y.bfloat16(),rtol=0,atol=0)
                if i==2:
                    path=Path(d)/'out'/'snapshot.pt'
                    path.parent.mkdir()
                    test.save(path,'test',{'step':3})
                    test=StagedAdam(working,1,block=9,pin=False)
                    self.assertEqual(test.restore(path,'test'),{'step':3})
