"""Query-conditioned monotone alignment, normalized over complete paths.

Not CTC: frames assigned to ordered query states, each state must occur,
no vocabulary softmax or CTC collapse. Score is log-mean-exp of all
stay/advance alignments divided by frame count, reducing path-count bias.
The alignment is a mathematical matching state, not acoustic boundary truth.
"""
import math
import numpy as np

def monotone_score(scores, need_gradient=True):
    a=np.asarray(scores,dtype=float)
    if a.ndim!=2 or not np.isfinite(a).all():raise ValueError('invalid scores')
    T,L=a.shape
    if L<1 or T<L:raise ValueError('unreachable ordered query')
    f=np.full((T,L),-np.inf);f[0,0]=a[0,0]
    for t in range(1,T):
        f[t]=a[t]+np.logaddexp(f[t-1],np.r_[-np.inf,f[t-1,:-1]])
    mass=float(f[-1,-1]);count=math.lgamma(T)-math.lgamma(L)-math.lgamma(T-L+1)
    v=(mass-count)/T
    if not need_gradient:return v
    b=np.full((T,L),-np.inf);b[-1,-1]=0.
    for t in range(T-2,-1,-1):
        q=b[t+1]+a[t+1]
        b[t]=np.logaddexp(q,np.r_[q[1:],-np.inf])
    g=np.exp(f+b-mass)/T
    if not np.allclose(g.sum(1),1/T,atol=1e-10,rtol=0):raise ValueError('alignment mass')
    return v,g

def bag_score(scores, need_gradient=True):
    a=np.asarray(scores,dtype=float)
    if a.ndim!=2 or not a.size or not np.isfinite(a).all():raise ValueError('invalid scores')
    v=float(a.mean())
    return (v,np.full_like(a,1/a.size))if need_gradient else v

def context_indices(path, vocabulary):
    """Boundary symbols separate start/end; prev/next IDs do not use audio."""
    y=np.asarray(path,dtype=int)
    if y.ndim!=1 or not len(y) or np.any(y<=0)or np.any(y>=vocabulary):raise ValueError('invalid query')
    cur=np.r_[vocabulary,y,vocabulary+1]
    return np.r_[vocabulary+2,cur[:-1]],cur,np.r_[cur[1:],vocabulary+2]

def binary_logistic(logit,label):
    if label not in (0,1)or not np.isfinite(logit):raise ValueError('invalid binary label/logit')
    return float(np.logaddexp(0,logit)-label*logit),float(np.exp(-np.logaddexp(0,-logit))-label)

class MonotoneStream:
    """Forward-only ordered-match state for a fixed, explicitly started window.

    Callers must choose start, end, sliding windows and thresholds. This does
    not infer a physical utterance boundary or reset automatically.
    """
    def __init__(self, states, max_ticks):
        if type(states)!=int or type(max_ticks)!=int or states<1 or max_ticks<states:raise ValueError('bad stream geometry')
        self.L=states;self.max_ticks=max_ticks;self.reset()
    def reset(self):
        self.t=0;self.state=np.full(self.L,-np.inf)
    def push(self, row):
        row=np.asarray(row,dtype=float)
        if row.shape!=(self.L,)or not np.isfinite(row).all()or self.t>=self.max_ticks:raise ValueError('bad row or exhausted window')
        if not self.t:self.state[0]=row[0]
        else:self.state=row+np.logaddexp(self.state,np.r_[-np.inf,self.state[:-1]])
        self.t+=1
        if self.t<self.L:return None
        count=math.lgamma(self.t)-math.lgamma(self.L)-math.lgamma(self.t-self.L+1)
        return (float(self.state[-1])-count)/self.t
