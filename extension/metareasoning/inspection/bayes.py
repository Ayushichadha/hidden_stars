"""Post hoc known-channel check on the same draws as the neural worker."""
import json
import numpy as np
import design as d
from analyze import summary
from worker import CODE, SIGMA, ROUNDS, batch


def posterior(total, sigma):
    # All codewords have identical norm, and messages have uniform prior.
    z = total @ CODE.T / sigma**2
    return z.argmax(1), 1/np.exp(z-z.max(1,keepdims=True)).sum(1)


def simulate(seed,n,sigma):
    counts = np.zeros((1024,64),int)
    rng = np.random.default_rng(seed)
    for start in range(0,n,8192):
        labels,observed = batch(rng,min(n-start,8192),sigma)
        p,c = posterior(observed.cumsum(1).reshape(-1,7),sigma)
        y = p.reshape(-1,ROUNDS)==labels[:,None]
        counts += d.encode(c.reshape(-1,ROUNDS)[:,:-1],y)
    return counts


def main():
    all_stats,arrays = {},{}
    for name,sigma,train,test in [('primary',SIGMA,1,2),('retest',2.2,3,4)]:
        scores = []
        for s in d.SEEDS:
            a = simulate(s+train,d.FIT,sigma)
            b = simulate(s+test,d.TEST,sigma)
            arrays[f'fit{s+train}'] = a
            arrays[f'test{s+test}'] = b
            dataset = d.table(a)
            plans = {m:d.solver.fit(*dataset,m)[1] for m in d.METHODS}
            scores.append(summary(b,plans))
        all_stats[name] = {k:float(np.mean([r[k]['net'] for r in scores])) for k in scores[0]}
    np.savez_compressed(d.ROOT/'data/posterior.npz',**arrays)
    (d.ROOT/'posterior.json').write_text(json.dumps(all_stats,indent=2)+'\n')


if __name__=='__main__':
    main()
