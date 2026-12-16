"""Test all programs after recommendations have been sealed."""
from pathlib import Path
import hashlib
import json
import os
import sys
from time import process_time_ns as cpu, perf_counter_ns as wall

import numpy as np

from collect import TEST, design, start, full


def main(where, core):
    digest = hashlib.sha256((where/'campaigns.jsonl.gz').read_bytes()).hexdigest()
    assert (where/'sealed.sha256').read_text().split()[0] == digest
    os.sched_setaffinity(0, {core})
    t = cpu()
    w = wall()
    values = []
    for i, age, base in design():
        tests = []
        for k in range(TEST):
            case = start(i, base + 1024 + k, age)
            tests.append(np.r_[case[1], full(i, case)])
        values.append(tests)
    with (where/'test.npz').open('xb') as f:
        np.savez_compressed(f, values=np.asarray(values))
    times = dict(sealed=digest, cpu_core=core, test_cpu_ns=cpu()-t, test_wall_ns=wall()-w)
    (where/'test_manifest.json').write_text(json.dumps(times, indent=2)+'\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]), int(sys.argv[2]))
