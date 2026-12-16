"""Repeated transmission of a four-bit message using the binary Hamming (7,4) code."""
from pathlib import Path
from itertools import product
import numpy as np
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parent
GEN = np.array([[1,0,0,0,1,1,0],[0,1,0,0,1,0,1],[0,0,1,0,0,1,1],[0,0,0,1,1,1,1]])
CODE = 2*(np.array(list(product(range(2),repeat=4))) @ GEN % 2)-1
ROUNDS = 6
SIGMA = 1.9


def training(seed):
    rng = np.random.default_rng(seed)
    n = 49152
    labels = rng.integers(16,size=n)
    length = rng.integers(1,ROUNDS+1,size=(n,1))
    x = CODE[labels]*length + SIGMA*np.sqrt(length)*rng.standard_normal((n,7))
    clf = MLPClassifier(hidden_layer_sizes=(32,), batch_size=256, max_iter=24,
                        tol=0.001, n_iter_no_change=4, random_state=seed)
    clf.fit(x,labels)
    return [clf.coefs_[0], clf.intercepts_[0], clf.coefs_[1], clf.intercepts_[1]]


def predict(weights, x):
    w,b,v,c = weights
    logits = np.maximum(x@w+b,0.)@v+c
    peak = logits.max(1,keepdims=True)
    return logits.argmax(1), 1/np.exp(logits-peak).sum(1)


def batch(rng, n, sigma=SIGMA):
    labels = rng.integers(16,size=n)
    noise = rng.standard_normal((n,ROUNDS,7))
    return labels, CODE[labels,None,:] + sigma*noise


def sample(weights, seed, n, sigma=SIGMA):
    rng = np.random.default_rng(seed)
    scores,correct = [],[]
    for start in range(0,n,8192):
        labels, obs = batch(rng,min(8192,n-start),sigma)
        p,c = predict(weights,obs.cumsum(1).reshape(-1,7))
        scores.append(c.reshape(-1,ROUNDS)[:,:-1])
        correct.append((p.reshape(-1,ROUNDS)==labels[:,None]).astype(np.uint8))
    return np.vstack(scores), np.vstack(correct)
