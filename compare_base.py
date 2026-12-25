"""Validate matching workloads and summarize paired base runs."""
import json
from pathlib import Path
from statistics import mean


def compare(root, seeds):
    result = {}
    for seed in seeds:
        counts = None
        for engine in ('torch','colossal','master'):
            run = root/f'{engine}{seed}'
            report = json.loads((run/'metrics.json').read_text())
            steps = [json.loads(x) for x in (run/'steps.jsonl').read_text().splitlines()]
            work = [(s['step'],s['tokens'],s['targets']) for s in steps]
            if counts is not None and counts != work:
                raise ValueError(f'Unequal batches for seed {seed}')
            counts = work
            assert report['seed']==seed and report['engine']==engine
            assert len(steps)==report['steps']
            assert sum(s[1] for s in work[report['warmup']:])==report['tokens']
            assert report['after'] < report['before']
            result.setdefault(engine,[]).append(report)
    aggregate = {}
    for engine, runs in result.items():
        tps = sum(r['tokens'] for r in runs)/sum(r['seconds'] for r in runs)
        aggregate[engine] = dict(tokens_per_second=tps,
                max_gib=max(r['peak_gib'] for r in runs),
                mean_before=mean(r['before'] for r in runs),mean_after=mean(r['after'] for r in runs),
                estimated_epoch_minutes=142474583/tps/60)
    return dict(runs=result,aggregate=aggregate)


if __name__=='__main__':
    print(json.dumps(compare(Path('runs'),[42,43]),indent=2))
