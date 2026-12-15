"""Reproduce the locked experiment from the recorded programs."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import random
import subprocess

import numpy as np
import session as s
from test_schedules import checkbatch

HERE = s.HERE


def check_hashes(name):
    for line in (HERE / name).read_text().splitlines():
        digest, path = line.split()
        assert hashlib.sha256((HERE / path).read_bytes()).hexdigest() == digest, path


def recorded(check_dev):
    check_hashes('design.sha256')
    check_hashes('sealed.sha256')
    jobs = json.loads((HERE / 'design.json').read_text())
    assert jobs == s.allocation()
    output = []
    for sid, job in jobs.items():
        data = json.loads((HERE / 'sessions' / (sid + '.json')).read_text())
        rows = data['rows']
        assert len(rows) == len(set(r['program'] for r in rows)) == s.BUDGET
        end = data['start_ns']
        visible = [s.instructions(job)]
        plans = []
        for i, row in enumerate(rows, 1):
            program = row['program']
            assert len(program) == 8 and set(program) <= set(s.CODES)
            assert end < row['start_ns'] < row['end_ns'] and row['cpu_ns'] > 0
            end = row['end_ns']
            plan = s.decode(job, program)
            plans.append(plan)
            if check_dev:
                for k, v in s.develop(job['block'], plan).items():
                    assert row[k] == v, (sid, k)
            visible.extend([program, s.reply(job, row, i)])
        chosen = s.winner(rows)
        output.append(dict(sid=sid, **job, plan=s.decode(job, chosen['program']),
                           tested_W=int('W'*8 in plans), w_moves=sum(p.count('W') for p in plans),
                           cpu_ms=sum(r['cpu_ns'] for r in rows)/1e6,
                           rollout_ms=sum(r['end_ns']-r['start_ns'] for r in rows)/1e6,
                           seconds=(end-data['start_ns'])/1e9, messages=visible,
                           text_bytes=sum(len(m.encode()) for m in visible)))
    return output


def references(jobs):
    output = []
    for job in jobs[::4]:
        b = job['block']
        rng = random.Random(5117+b)
        draws = rng.sample(range(5**8), 4)
        uniform = [''.join(s.CODES[(n//5**i) % 5] for i in range(8)) for n in draws]
        for name, programs in [('random', uniform), ('sweep', [x*8 for x in 'ABCD'])]:
            rows = []
            for p in programs:
                plan = s.decode(job, p)
                rows.append(dict(plan=plan, **s.develop(b, plan)))
            output.append(dict(block=b, sid=name, plan=s.winner(rows)['plan']))
        output.append(dict(block=b, sid='informed', plan='W'*8))
    return output


def evaluate(all_rows):
    for b, plan in sorted({(r['block'], r['plan']) for r in all_rows}):
        a, t = map(np.stack, zip(*(s.search(seed, plan) for seed in s.seeds(b, True))))
        checkbatch(a, t)
        yield b, plan, t[:, -1, 0]


def csv_write(name, data):
    with (HERE / name).open('w') as f:
        writer = csv.DictWriter(f, data[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)


def exact(diffs):
    # Integer terminal sums allow ties to be counted without floating point error.
    d = [int(x) for x in diffs if x]
    threshold = abs(sum(d))
    tail = sum(abs(sum(a*b for a, b in zip(d, signs))) >= threshold
               for signs in itertools.product([-1, 1], repeat=len(d)))
    return tail / 2**len(d)


def interval(x):
    x = np.asarray(x)
    boot = np.random.default_rng(805).choice(x, size=(20000, len(x))).mean(1)
    return np.round([x.mean(), *np.quantile(boot, [.025, .975])], 7).tolist()


def summarize(real, refs):
    def values(known, feedback, field):
        return np.array([r[field] for r in real
                         if (r['known'], r['feedback']) == (known, feedback)])

    def difference(known, field):
        return values(known, True, field) - values(known, False, field)

    pairs = [difference(k, 'total') for k in [True, False]]
    unit = s.N_TEST * np.sqrt(10)
    out = dict(exact_p=exact(np.concatenate(pairs)),
               primary=interval(np.mean(pairs, axis=0)/unit),
               known_minus_hidden=interval((pairs[0]-pairs[1])/unit),
               total_cpu_seconds=sum(r['cpu_ms'] for r in real)/1000,
               total_visible_tokens=sum(r['tokens'] for r in real))
    for k, label in [(True, 'disclosed'), (False, 'opaque')]:
        d = difference(k, 'total')
        out[label] = dict(effect=interval(d/unit), wins=int((d > 0).sum()),
                          ties=int((d == 0).sum()))
        for f, name in [(True, 'visible'), (False, 'masked')]:
            out[label][name] = {key: float(values(k, f, key).mean())
                                for key in ['score', 'tested_W', 'w_moves', 'cpu_ms',
                                            'rollout_ms', 'seconds', 'tokens', 'text_bytes']}
    out['cost_differences'] = {key: interval((difference(True, key)+difference(False, key))/2)
                               for key in ['cpu_ms', 'seconds', 'tokens']}
    for name in ['informed', 'sweep', 'random']:
        out[name] = interval([r['score'] for r in refs if r['sid'] == name])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay', action='store_true', help='Repeat every search and sign check')
    parser.add_argument('--tokenize', action='store_true', help='Recompute interface token counts')
    args = parser.parse_args()
    real = recorded(args.replay)
    messages = [row.pop('messages') for row in real]
    if args.tokenize:
        counts = json.loads(subprocess.check_output(['node', HERE / 'tokens.cjs'],
                                                    input=json.dumps(messages).encode()))
        (HERE / 'tokens.json').write_text(json.dumps(counts)+'\n')
    counts = json.loads((HERE / 'tokens.json').read_text())
    for row, n in zip(real, counts, strict=True):
        row['tokens'] = n
    refs = references(real)
    rows = real + refs
    if args.replay:
        scores = {f'{b}-{p}': list(map(int, v)) for b, p, v in evaluate(rows)}
        (HERE / 'test.json').write_text(json.dumps(scores, sort_keys=True)+'\n')
    scores = json.loads((HERE / 'test.json').read_text())
    assert set(scores) == {f"{r['block']}-{r['plan']}" for r in rows}
    for r in rows:
        v = scores[f"{r['block']}-{r['plan']}"]
        assert len(v) == s.N_TEST
        r.update(total=sum(v), score=sum(v)/(s.N_TEST*np.sqrt(10)))
    csv_write('results.csv', real)
    csv_write('references.csv', refs)
    report = json.dumps(summarize(real, refs), indent=2)
    (HERE / 'summary.json').write_text(report+'\n')
    print(report)


if __name__ == '__main__':
    main()
