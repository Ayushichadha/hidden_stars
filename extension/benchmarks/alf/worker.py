"""ALFWorld agent using templated task text, feedback and admissible commands."""
import re
from collections import Counter


def parse(text):
    g = text.split('Your task is to: ')[-1].strip('.\n ').split()
    op = {'cool':'cool','heat':'heat','hot':'heat','clean':'clean'}
    if g[0] in ['look','examine']:
        return 'lamp', g[2], g[-1]
    if g[1]=='two':
        return 'two',g[2],g[-1]
    if g[0] in op:
        return op[g[0]],g[2],g[-1]
    if g[2] in op and len(g)>5:
        return op[g[2]],g[3],g[-1]
    return 'put',g[2],g[-1]


def cls(r):
    return r.split()[0] if r else ''


class Worker:
    def __init__(self, intro, actions, prior):
        self.task,self.target,self.dest=parse(intro)
        self.room=sorted(x[6:] for x in actions if x.startswith('go to '))
        self.num=Counter(map(cls,self.room))
        self.weights=prior.get(self.target,{})
        self.placed=set()
        self.held=None
        self.processed=False
        self.where=''
        self.opened=set()
        self.inspected=set()
        self.recall={}
        self.fails=0
        self.visits=0
        self.located=0

    def ranking(self, alternate):
        # Original strategy: exhaust likely categories. Alternative: diversify
        # category coverage and reverse the traversal of numbered instances.
        checked=Counter(map(cls,self.inspected))
        def key(r):
            name,i=r.split()
            score=self.weights.get(name,0)+0.25
            if alternate:
                score/=self.num[name]*(1+checked[name])
            return (-score,name,-int(i) if alternate else int(i))
        return sorted((r for r in self.room if r not in self.inspected),key=key)

    def observe(self, a, text):
        if 'Nothing happens' in text:
            self.fails+=1
            if a.startswith('go to '):
                self.inspected.add(a[6:])
            return
        if a.startswith('go to '):
            self.where=a[6:]
            self.visits+=1
        if a.startswith('open '):
            self.opened.add(self.where)
        if a.startswith(('open ','go to ')) and 'is closed' not in text:
            self.inspected.add(self.where)
            for obj in re.findall(r'([a-z]+ [0-9]+)', text.split('you see')[-1]):
                self.recall[obj]=self.where
        if a.startswith('take '):
            self.held=a[5:].split(' from ')[0]
            self.recall.pop(self.held,None)
            self.located+=1
        elif a.startswith(('heat ','cool ','clean ')):
            self.processed=True
        elif a.startswith('move '):
            self.placed.add(self.held)
            self.held=None
            self.processed=False

    def act(self, cmds, alternate):
        cmds=sorted(cmds)
        def first(prefix):
            return next((x for x in cmds if x.startswith(prefix)),None)
        def go(where):
            if where and self.where!=where and 'go to '+where in cmds:
                return 'go to '+where
        def goto_type(name):
            return next((go(r) for r in self.room if cls(r)==name and go(r)),None)
        open_here='open '+self.where
        if self.held:
            if self.task in ['heat','cool','clean'] and not self.processed:
                tool={'heat':'microwave','cool':'fridge','clean':'sinkbasin'}[self.task]
                a=first(f'{self.task} {self.held} with ')
                if a: return a
                if cls(self.where)==tool and open_here in cmds: return open_here
                return goto_type(tool) or goto_type('bathtubbasin') or 'look'
            if self.task=='lamp':
                a=first('use '+self.dest+' ')
                if a: return a
                for obj,r in self.recall.items():
                    if cls(obj)==self.dest and go(r): return go(r)
            else:
                a=first('move '+self.held+' to '+self.dest+' ')
                if a: return a
                if cls(self.where)==self.dest and open_here in cmds: return open_here
                return goto_type(self.dest) or 'look'
        else:
            for a in cmds:
                if a.startswith('take '+self.target+' '):
                    obj,r=a[5:].split(' from ')
                    if obj not in self.placed and r==self.where:
                        return a
            for obj,r in self.recall.items():
                if cls(obj)==self.target and obj not in self.placed and go(r):
                    return go(r)
        if open_here in cmds and self.where not in self.inspected: return open_here
        for r in self.ranking(alternate):
            if go(r): return go(r)
        return 'look'

    def features(self):
        a,b=self.ranking(False),self.ranking(True)
        total=sum(self.weights.values())+1
        return [len(self.room),len(self.inspected),self.visits,len(self.opened),self.fails,
                self.located,int(bool(self.held)),len(self.placed),int(self.processed),
                len(self.recall),total,len(self.weights),len(set(map(cls,a))),
                int(a[:1]!=b[:1]),int(list(map(cls,a[:1]))!=list(map(cls,b[:1]))),
                *[self.weights.get(cls(r[0]),0)/total if r else 0 for r in (a,b)],
                *[self.num[cls(r[0])] if r else 0 for r in (a,b)],
                *[int(self.task==k) for k in ['heat','cool','clean','two','lamp','put']]]
