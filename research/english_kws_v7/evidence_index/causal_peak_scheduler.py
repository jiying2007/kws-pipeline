"""Causal per-query proposal scheduling with bounded delay and global budget.

Only current and past scores are visible. A peak is verified on the current
window, not a previous crop or a future maximum. Flow resets do not reset the
shared call budget. Query/label truth is never an input.
"""
import math
class PeakScheduler:
    def __init__(self,floor,ratio,mode='rise',wait_ticks=2,drop=.75):
        if not all(math.isfinite(x) for x in (floor,ratio,drop)) or floor<0 or ratio<1 or not 0<drop<=1 or mode not in ('rise','peak','retry') or type(wait_ticks)is not int or wait_ticks<1:
            raise ValueError('invalid scheduler')
        self.floor=floor;self.ratio=ratio;self.mode=mode;self.wait=wait_ticks;self.drop=drop;self.flow=None;self.prev=None;self.pending=None;self.tick=0
    def step(self,flow,scores):
        x=list(scores)
        if not x or any(not math.isfinite(v) or v<0 for v in x):raise ValueError('invalid score')
        if flow!=self.flow:
            self.flow=flow;self.prev=[0.]*len(x);self.pending=[None]*len(x);self.tick=0
        if len(self.prev)!=len(x):raise ValueError('query dimensions changed')
        self.tick+=1;hit=[]
        for i,(v,u) in enumerate(zip(x,self.prev)):
            rise=bool(v>0 and v>=self.floor and v>self.ratio*max(u,1e-15))
            p=self.pending[i]
            if self.mode=='rise':hit.append(rise);continue
            if p is None and rise:p=(self.tick,v)
            if p is not None:
                start,peak=p;peak=max(peak,v);p=(start,peak)
                age=self.tick-start
                if age>self.wait:p=None
                if self.mode=='peak':ready=bool(p is not None and age>0 and (v<=peak*self.drop or age>=self.wait))
                else:ready=bool(p is not None) # retry same query only within bounded interval
            else:ready=False
            self.pending[i]=p;hit.append(ready)
        self.prev=x
        return tuple(hit)
    def commit(self,accepted,eligible):
        if type(accepted)is not bool or len(eligible)!=len(self.pending):raise ValueError('invalid commit')
        if accepted:
            for i,v in enumerate(eligible):
                if v:self.pending[i]=None
