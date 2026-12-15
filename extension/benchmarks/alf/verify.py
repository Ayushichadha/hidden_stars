"""Uncached replay through official TextWorld. No PDDL translation cache or trace reuse."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import sys
import zipfile
import tempfile
from pathlib import Path
import numpy as np
from worker import Worker
from collect import DIGEST, STOPS, get_prior
from analyze_alf import fit


def run(args):
    import textworld
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
    raw,prior,models=args
    with tempfile.TemporaryDirectory() as tmp:
        file=Path(tmp)/'game.tw-pddl'
        file.write_bytes(raw)
        env=textworld.start(str(file),request_infos=textworld.EnvInfos(won=True,admissible_commands=True),wrappers=[AlfredDemangler])
        s=env.reset()
        worker=Worker(s.feedback,s.admissible_commands,prior)
        k=50
        for t in range(50):
            if t in STOPS and k==50:
                if models[STOPS.index(t)].predict([worker.features()]).max()<=0:
                    k=t
            a=worker.act(s.admissible_commands,t>=k)
            s,_,done=env.step(a)
            assert done==s.won
            worker.observe(a,s.feedback)
            if done:break
        env.close()
        return k,t+1 if s.won else 51


def main(source,jobs):
    assert hashlib.sha256(Path(source).read_bytes()).hexdigest()==DIGEST
    z=zipfile.ZipFile(source)
    prior=get_prior(z)
    names=sorted(k for k in z.namelist() if '/valid_unseen/' in k and 'Sliced' not in k and 'movable' not in k and k.endswith('tw-pddl'))
    models=fit(np.load('seen.npz'))[0]
    records=[(z.read(k),prior,models) for k in names]
    import csv
    with open('choices.csv') as f:
        rows=list(csv.DictReader(f))
    assert len(names)==len(rows)==134
    with ProcessPoolExecutor(int(jobs)) as pool:
        for i,(k,steps) in enumerate(pool.map(run,records)):
            assert int(rows[i]['trees'])==k and int(rows[i]['steps'+str(k)])==steps
            print(i,k,steps,flush=True)


if __name__=='__main__': main(*sys.argv[1:])
