"""Causal local proposal followed by same-role full-word confirmation.
Research composition only: word events must arrive independently, no future access.
"""
from collections import deque

class OrderedConfirmation:
    def __init__(self,max_delay_samples):
        if not isinstance(max_delay_samples,int)or max_delay_samples<0:raise ValueError('invalid confirmation delay')
        self.max_delay=max_delay_samples;self.pending={0:deque(),1:deque()};self.last=-1
    def step(self,time,local_roles=(),word_roles=()):
        if not isinstance(time,int)or time<self.last:raise ValueError('nonchronological event')
        self.last=time;out=[]
        for v in self.pending.values():
            while v and time-v[0]>self.max_delay:v.popleft()
        for role in local_roles:
            if role not in self.pending:raise ValueError('invalid local role')
            if not self.pending[role]or self.pending[role][-1]!=time:self.pending[role].append(time)
        for role in word_roles:
            if role not in self.pending:raise ValueError('invalid confirmation role')
            q=self.pending[role]
            if q:
                proposal=q.pop();q.clear() # one confirmation consumes one latest proposal; older same-role proposals superseded.
                out.append((time,role,proposal))
        return out

def fuse_ordered(local_events,word_events,max_delay_samples):
    from collections import defaultdict
    v=defaultdict(lambda:[[],[]]);m=OrderedConfirmation(max_delay_samples)
    for t,r in local_events:v[int(t)][0].append(int(r))
    for t,r in word_events:v[int(t)][1].append(int(r))
    out=[]
    for t,(a,b)in sorted(v.items()):out.extend(m.step(t,a,b))
    return out
