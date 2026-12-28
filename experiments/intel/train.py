"""Run the unchanged Qwen 1.5B level-0 recipe in a separate experiment root."""
import json
import numpy as np
from experiments.frameworks.base_gpu import plan
from experiments.scaling.scale_data import samples
from experiments.intel.build import ROOT
from experiments.intel.benchmark import BENCH
from experiments.scaling.scale_config import settings
from experiments.scaling.scale_train import main as train
from experiments.scaling.scale_eval import run as evaluate


def matched_plan(micro, seed, rows, cap):
    # Keep identical examples in each optimizer step despite new token lengths.
    original=list(samples(True,151645))
    lookup={}
    for old,new in zip(original,rows,strict=True):
        assert len(old[1])==len(new[1])
        assert np.array_equal(old[0][-len(old[1]):],new[0][-len(new[1]):])
        lookup[id(old)]=new
    groups=[]
    for step in plan(micro,seed,original,cap):
        batches=[]
        for old_batch in step:
            batch=[lookup[id(row)] for row in old_batch]
            width=min(micro,cap//max(len(ids) for ids,_ in batch))
            batches.extend(batch[i:i+width] for i in range(0,len(batch),width))
        groups.append(batches)
    assert len(groups)==6677
    return groups


def main():
    job=ROOT/'q15'
    cfg=json.loads((ROOT/'qwen.json').read_text())
    assert cfg['count']==213642 and cfg['targets']==23944910
    assert settings('q15')[0]==('full',8,16384,False)
    if not (job/'done.json').exists():
        train('q15',0,root=ROOT,data_path=ROOT/'qwen.bin',planner=matched_plan)
    if not (job/'scores.json').exists():
        evaluate('q15',24,benchmark=BENCH,root=ROOT)


if __name__=='__main__':
    main()
