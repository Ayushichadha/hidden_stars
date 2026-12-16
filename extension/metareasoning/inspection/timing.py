"""Randomly interleaved end-to-end neural decoding on prerecorded noisy signals."""
from ctypes import CDLL,c_int,c_void_p
import csv
import json
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from design import ROOT,METHODS,BINS,SEEDS,weights,solver,worker


def flatten(p):
    seq = []

    def visit(tree,t):
        offset = len(seq)
        if isinstance(tree,int):
            assert t<=tree<6
            seq.extend([-tree-1,0,0,0,0])
        else:
            j,branches = tree
            assert 0<=j<5 and (j==0 and offset==0 or t<j) and len(branches)==4
            seq.extend([j,0,0,0,0])
            for a,b in enumerate(branches):
                seq[offset+1+a] = visit(b,j)
        return offset

    visit(p,0)
    return np.array(seq,dtype=np.int32)


def benchmark(lib,n=8192,reps=32):
    fn = CDLL(str(lib)).dispatch
    fn.argtypes = [c_int]+[c_void_p]*5
    fn.restype = None
    bins = np.asarray(BINS)
    plans = json.loads((ROOT/'data/plans.json').read_text())
    order = np.random.default_rng(846901)
    out = np.empty((n,4),np.int32)
    for seed in SEEDS:
        w = weights(ROOT/'data',seed)
        params = np.concatenate([a.ravel() for a in w])
        rng = np.random.default_rng(seed+5)
        trees = {m:flatten(plans[str(seed)][m]) for m in METHODS}
        for j in range(-1,reps):
            labels,signals = worker.batch(rng,n)
            outputs = {}
            for method in order.permutation(METHODS):
                buffers = [p.ctypes.data for p in (signals,params,trees[method],bins,out)]
                start = time.process_time_ns()
                wall = time.perf_counter_ns()
                fn(n,*buffers)
                elapsed = time.perf_counter_ns()-wall
                cpu = time.process_time_ns()-start
                outputs[method] = (cpu,elapsed,out.copy())
            pred,conf = worker.predict(w,signals.cumsum(1).reshape(-1,7))
            x = np.digitize(conf.reshape(n,6)[:,:-1],BINS)
            for m,(cpu,wall,arr) in outputs.items():
                t,q,_ = solver.run(plans[str(seed)][m],x)
                assert np.array_equal(arr[:,0],t) and np.array_equal(arr[:,1],q)
                assert np.array_equal(arr[:,3],pred.reshape(n,6)[np.arange(n),t])
                if j>=0:
                    yield [seed,j,m,n,cpu,wall,*arr[:,:3].sum(0),int((labels==arr[:,3]).sum())]


def run(path):
    with tempfile.TemporaryDirectory() as d:
        lib = Path(d)/'online.so'
        subprocess.run(['g++','-O3','-std=c++17','-ffp-contract=off','-shared','-fPIC',
                        str(ROOT/'online.cpp'),'-o',str(lib)],check=True)
        with open(path,'x') as f:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow('seed rep method n cpu_ns wall_ns extra_rounds reads calls correct'.split())
            writer.writerows(benchmark(lib))


if __name__=='__main__':
    import sys
    run(sys.argv[1])
