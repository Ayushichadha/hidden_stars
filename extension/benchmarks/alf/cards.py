import random
import re
import json
import sys
import zipfile
from pathlib import Path
from collect import get_prior
from worker import Worker


def render(r,idx,prior):
    intro=r['intro']
    room=re.findall(r'([a-z]+ [0-9]+)',intro.split('Your task')[0])
    w=Worker(intro,['go to '+name for name in room],prior)
    steps=[]
    for a,text in zip(r['traces']['50']['actions'][:2],r['events'][:2]):
        w.observe(a,text)
        steps.append(a+' -> '+text)
    assert w.features()==r['features'][1]
    return ' | '.join([str(idx),intro.split('Your task is to: ')[-1],'; '.join(steps),
                       *[', '.join(w.ranking(b)[:4]) for b in [False,True]]])


def main(source,path,seed,offset):
    rows=[json.loads(l) for l in open(path)]
    assert len(rows)==134
    prior=get_prior(zipfile.ZipFile(source))
    random.Random(seed).shuffle(rows)
    cards=[render(row,i+1,prior) for i,row in enumerate(rows)]
    for i in range(2):
        Path(f'/tmp/house{i+1+offset}.txt').write_text('\n'.join(cards[i*67:i*67+67])+'\n')


if __name__=="__main__":
    for seed,offset in [(729,0),(1701,2)]:main(*sys.argv[1:],seed,offset)
