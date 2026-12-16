"""Break out pathway, initialization, controller and evaluation costs."""
import json
from pathlib import Path
import sys

from analyze import data


def costs(where):
    episodes, cases = data(where)
    jobs = [r for ep in episodes for r in ep['logs']]
    root_count = sum(len(ep['roots']) for ep in episodes)
    root_evals = sum((ep['age']+1)*len(ep['roots']) for ep in episodes)
    test_count = cases.shape[0]*cases.shape[1]
    trial_count = sum(len(r['trials']) for r in jobs)
    prep_time = sum(ep['prep_ns'] for ep in episodes)/1e9
    trial_time = sum(r['path_ns'] for r in jobs)/1e9
    search_time = sum(r['total_ns'] for r in jobs)/1e9
    full = json.loads((where/'manifest.json').read_text())
    evaluation = json.loads((where/'test_manifest.json').read_text())
    return dict(blocks=len(episodes), jobs=len(jobs), trials=trial_count,
                trial_evaluations=25*trial_count,
                distinct_starts=root_count, startup_evaluations=root_evals,
                test_starts=test_count, test_evaluations=181*test_count,
                test_preparation=sum(ep['age']*cases.shape[1] for ep in episodes),
                startup_cpu_s=prep_time, worker_cpu_s=trial_time,
                controller_and_dispatch_cpu_s=search_time-trial_time,
                development_cpu_s=full['dev_cpu_ns']/1e9,
                development_wall_s=full['dev_wall_ns']/1e9,
                test_cpu_s=evaluation['test_cpu_ns']/1e9,
                test_wall_s=evaluation['test_wall_ns']/1e9)


if __name__ == '__main__':
    where = Path(sys.argv[1])
    row = json.dumps(costs(where), indent=2)
    print(row)
    (where/'resources.json').write_text(row+'\n')
