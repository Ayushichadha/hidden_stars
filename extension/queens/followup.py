from study import Paths, stats, np, subprocess, tempfile, Path, json


def verbal(c, age):
    return (c > 0) & (age >= np.where(c == 1, 6, np.where(c == 2, 8, 7)))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        cpp = Path('worker.cpp').read_text().replace('prefix?prefix:7', 'prefix?prefix:8')
        exe = tmp+'/long'
        subprocess.run(['g++', '-O3', '-std=c++17', '-x', 'c++', '-', '-o', exe],
                       input=cpp.encode(), check=True)
        raw = subprocess.check_output([exe, '600000', '100000', '0'])
    d = np.loadtxt(raw.splitlines(), delimiter=',', dtype=int)
    p = Paths(np.delete(d, [15, 16], axis=1))
    early, late, never = p.value(0), p.value(5), (d[:, 15] == 0).astype(int)
    trigger = p.c[:, 1] >= 4
    assert np.array_equal(np.where(trigger, early, late), p.value(p.reactive(4, 99)))
    agent = verbal(p.c[:, 1], p.age[:, 1])
    cards = np.loadtxt('cards.txt', dtype=int)
    matches = verbal(cards[:, 3], cards[:, 4]) == np.isin(cards[:, 0], np.loadtxt('restart.txt', delimiter=','))
    result = dict(late=int(late.sum()), activated=int(trigger.sum()), verbal_matches=int(matches.sum()),
                  reactive=stats(np.where(trigger, early, late), late),
                  never=stats(never, late), optional=stats(np.where(trigger, early, never), never),
                  verbal=stats(np.where(agent, early, late), late))
    Path('followup.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
