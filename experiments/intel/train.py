"""Run the unchanged Qwen 1.5B level-0 recipe in a separate experiment root."""
import json
from experiments.intel.build import ROOT
from experiments.intel.benchmark import BENCH
from experiments.scaling.scale_config import settings
from experiments.scaling.scale_train import main as train
from experiments.scaling.scale_eval import run as evaluate


def main():
    job=ROOT/'q15'
    cfg=json.loads((ROOT/'qwen.json').read_text())
    assert cfg['count']+cfg['over_limit']==213642
    assert settings('q15')[0]==('full',8,16384,False)
    if not (job/'done.json').exists():
        train('q15',0,root=ROOT,data_path=ROOT/'qwen.bin')
    if not (job/'scores.json').exists():
        evaluate('q15',24,benchmark=BENCH,root=ROOT)


if __name__=='__main__':
    main()
