"""Replay or launch one autonomous campaign and show a public decision ledger."""
import argparse
import gzip
import json

import collect as c


def spelling(plan):
    return f'{plan:04b}'.translate(str.maketrans('01', 'WF'))


def trial_table(ep, policy, arm):
    job = next(j for j in ep['logs'] if j['arm'] == arm and j['policy'] == policy)
    lines = []
    samples = {}
    print(f"{c.loop.TASKS[ep['task']]} / {ep['age']} preparation steps / {arm} / {policy}")
    print('step  plan  seed           gain      mean   n')

    def ask(p, count):
        idx = len(lines)
        plan, off, value = job['trials'][idx]
        assert plan == p and off == count + (0 if arm == 'paired' else 32*p)
        gain = value-ep['roots'][str(off)]
        history = samples.setdefault(p, [])
        history.append(gain)
        avg = sum(history)/len(history)
        lines.append(f"{idx+1:4}  {spelling(p):4}  {ep['base']+off}  {gain:9.6f} {avg:9.6f}  {len(history):2}")
        return gain

    choice, reward = c.controller(policy, ask)
    assert choice == job['chosen'] and abs(reward - job['mean']) < 1e-10
    print('\n'.join(lines))
    print(f'Recommend {spelling(choice)} after {len(lines)} calls. Development mean {reward:.8f}.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--index', type=int, choices=range(len(c.design())), metavar='0..383', default=0)
    p.add_argument('--policy', choices=c.POLICIES, default='race')
    p.add_argument('--arm', choices=c.ARMS, default='paired')
    p.add_argument('--new-seed', type=int, help='Run all 12 conditions on a new block with this seed base.')
    args = p.parse_args()
    if args.new_seed is None:
        with gzip.open(c.HERE/'campaigns.jsonl.gz', 'rt') as stream:
            ep = next(json.loads(line) for j, line in enumerate(stream) if j == args.index)
    else:
        i, age, _ = c.design()[args.index]
        ep = c.run(i, age, args.new_seed)
        ep['roots'] = {str(k): v for k, v in ep['roots'].items()}
    trial_table(ep, args.policy, args.arm)
