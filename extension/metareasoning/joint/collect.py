"""Regenerate the complete cohort and verify all six outcomes per start."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'cap'))
import run_math

FIRST, N, BLOCK = 734000000, 65536, 512


def row(seed, tab):
    r = run_math.simulate('cap5', tab, seed)
    y = [run_math.verify('cap5', a) for a in r['solutions']]
    z = r['prefix'][0][1]
    x = [int(p[1] >= 37) for p in r['prefix']]
    digest = hashlib.sha256(json.dumps(r['solutions'], separators=(',', ':')).encode()).digest()
    return [z, *x, *y, *digest]


def chunk(i):
    tab = run_math.tables('cap5')
    begin = FIRST + BLOCK*i
    return np.asarray([row(s, tab) for s in range(begin, begin+BLOCK)], dtype=np.uint8)


def main(dest):
    if dest.exists():
        raise FileExistsError('Choose a fresh destination directory.')
    dest.mkdir(parents=True)
    with ProcessPoolExecutor(3) as workers:
        chunks = []
        for j, data in enumerate(workers.map(chunk, range(N//BLOCK)), 1):
            chunks.append(data)
            if j%8 == 0:
                print(j*BLOCK, flush=True)
    data = np.vstack(chunks)
    np.savez_compressed(dest/'cohort.npz', seeds=np.arange(FIRST,FIRST+N), z=data[:,0],
                        x=data[:,1:6], y=data[:,6:12], digest=data[:,12:])


if __name__ == '__main__':
    main(Path(sys.argv[1]))
