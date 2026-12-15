"""BabyAI observer-map worker. Uses Gymnasium public observations only."""
from collections import deque
from minigrid.core.constants import OBJECT_TO_IDX as OBJ, COLOR_TO_IDX as COLOR
from minigrid.core.actions import Actions

D=((1,0),(0,1),(-1,0),(0,-1))
EMPTY,DOOR=OBJ["empty"],OBJ["door"]
LEFT,RIGHT,FORWARD,TOGGLE=Actions.left,Actions.right,Actions.forward,Actions.toggle
OFFSETS={d:[(D[d][0]*(6-y)+D[(d+1)%4][0]*(x-3),
             D[d][1]*(6-y)+D[(d+1)%4][1]*(x-3)) for x in range(7) for y in range(7)]
         for d in range(4)}


def add(p,d):
    return (p[0]+D[d][0], p[1]+D[d][1])


class Observer:
    def __init__(self, observation):
        _, _, _, color, kind=observation['mission'].split()
        self.target=OBJ[kind],COLOR[color]
        self.pos=(0,0)
        self.cells={}
        self.visits={}
        self.goals=set()
        self.doors=set()
        self.closed=set()
        self.crossed=set()
        self.age=0
        self.history=[]
        self.observe(observation)

    def observe(self, o):
        self.direction=int(o['direction'])
        image=o['image']
        assert image.shape==(7,7,3)
        old=len(self.cells)
        x,y=self.pos
        for (dx,dy),(kind,color,state) in zip(OFFSETS[self.direction],image.reshape(-1,3).tolist()):
            if not kind: continue
            p=x+dx,y+dy
            if p==self.pos: continue # own cell can mask a traversed doorway
            self.cells[p]=kind
            if (kind,color)==self.target:
                self.goals.add(p)
            if kind==DOOR:
                self.doors.add(p)
                if state: self.closed.add(p)
                else: self.closed.discard(p)
        self.cells.setdefault(self.pos,EMPTY)
        if self.pos in self.doors: self.crossed.add(self.pos)
        self.visits[self.pos]=self.visits.get(self.pos,0)+1
        self.age=0 if len(self.cells)>old else self.age+1
        self.history.append(len(self.cells))

    def move(self, action, observation):
        if action==FORWARD:
            p=add(self.pos,self.direction)
            assert self.cells[p] in (EMPTY,DOOR) and p not in self.closed
            self.pos=p
        self.observe(observation)

    def plans(self):
        """First direction on shortest spatial paths to target, frontier and door."""
        frontier=door=None
        seen={self.pos}
        queue=deque([(self.pos,None,0)])
        order=[(self.direction+k)%4 for k in (0,1,-1,2)]
        while queue:
            p,first,length=queue.popleft()
            for d in order:
                nxt=add(p,d)
                act=d if first is None else first
                if nxt in self.goals: return (act,length),frontier,door
                if nxt in seen: continue
                kind=self.cells.get(nxt)
                if not kind and frontier is None:
                    frontier=act,length
                if kind==DOOR and nxt not in self.crossed and door is None:
                    door=act,length
                if not self.goals and frontier and (door or len(self.doors)==len(self.crossed)):
                    return None,frontier,door
                if kind in (EMPTY,DOOR):
                    seen.add(nxt)
                    queue.append((nxt,act,length+1))
        return None,frontier,door

    def action(self, plans, prefer_door):
        target,frontier,door=plans
        goal=target or (door if prefer_door else frontier) or frontier or door
        if goal is None: return RIGHT
        d,_=goal
        if d!=self.direction:
            return LEFT if (d-self.direction)%4==3 else RIGHT
        if add(self.pos,d) in self.closed: return TOGGLE
        return FORWARD

    def features(self, plans):
        target,frontier,door=plans
        f=self.action(plans,False)
        d=self.action(plans,True)
        return [len(self.cells),len(self.visits),len(self.doors),len(self.crossed),len(self.closed),
                len(self.goals),self.age,len(self.cells)-self.history[max(0,len(self.history)-5)],
                self.visits[self.pos],frontier[1] if frontier else -1,door[1] if door else -1,
                int(f!=d),int(f),int(d)]
