"""Exact CTC collapsed-sequence substring presence, including alternative paths.

A deterministic prefix automaton recognizes a contiguous query in collapsed
CTC tokens. Blank/repeated raw tokens do not emit. Different arbitrary
non-query phones reset the prefix; their probabilities can be lumped exactly.
The event is probability under model posteriors, not a calibrated wake alarm.
"""
import numpy as np

class CTCPresence:
    def __init__(self, paths, classes):
        if type(classes) is not int or classes<2 or not paths:raise ValueError('invalid query')
        p=[tuple(y)for y in paths]
        if len(set(p))!=len(p) or any(not y or any(not isinstance(k,(int,np.integer))or k<=0 or k>=classes for k in y)for y in p):raise ValueError('invalid alternatives')
        self.classes=classes
        alphabet=sorted(set(k for y in p for k in y))
        mapping=np.full(classes,len(alphabet)+1,int)
        mapping[0]=0
        for j,k in enumerate(alphabet,1):mapping[k]=j
        C=len(alphabet)+2
        if len(alphabet)==classes-1:C-=1
        self.mapping=mapping;self.C=C
        y=[tuple(mapping[k]for k in a)for a in p]
        # Proper prefixes not containing any already matched query.
        P=sorted({a[:k]for a in y for k in range(len(a))},key=lambda a:(len(a),a))
        idx={a:i for i,a in enumerate(P)}
        # Include only reachable prefix states; unused states harmless.
        hit=len(P)*C;S=hit+1
        dest=np.full((S,C),hit,dtype=np.int64)
        for i,a in enumerate(P):
            for prev in range(C):
                s=i*C+prev
                for c in range(C):
                    if c==0 or c==prev:dest[s,c]=i*C+c;continue
                    z=a+(c,)
                    if any(len(b)<=len(z) and z[-len(b):]==b for b in y):continue
                    candidates=[b for b in P if not b or (len(b)<=len(z) and z[-len(b):]==b)]
                    dest[s,c]=idx[max(candidates,key=len)]*C+c
        self.dest=dest;self.hit=hit;self.S=S
    def score_gradient(self,logp,present=True):
        mask=np.arange(self.S)==self.hit
        return self._masked_loss(logp,mask if present else ~mask)
    def _masked_loss(self,logp,mask):
        p=np.asarray(logp,dtype=np.float64)
        if p.ndim!=2 or p.shape[1]!=self.classes or len(p)<1 or not np.isfinite(p).all() or not np.allclose(np.logaddexp.reduce(p,axis=1),0,atol=1e-6,rtol=0):raise ValueError('invalid posterior')
        # Float32 cached log-posteriors can differ from exact normalization
        # by a few ulps per tick. Validate first, then renormalize in float64
        # so the long-horizon probability conservation check remains strict.
        a=np.exp(p-np.logaddexp.reduce(p,axis=1,keepdims=True));q=np.zeros((len(p),self.C))
        for k,c in enumerate(self.mapping):q[:,c]+=a[:,k]
        f=np.zeros((len(p)+1,self.S));f[0,0]=1.
        flat=self.dest.ravel()
        for t,w in enumerate(q):f[t+1]=np.bincount(flat,weights=(f[t,:,None]*w).ravel(),minlength=self.S)
        if not np.allclose(f.sum(1),1,atol=1e-8,rtol=0):raise ValueError('mass not conserved')
        b=np.zeros_like(f)
        b[-1]=mask
        mass=float(f[-1]@b[-1])
        if not np.isfinite(mass) or mass<=0:raise ValueError('unreachable event or numerical underflow')
        post=np.zeros_like(q)
        for t in range(len(p)-1,-1,-1):
            nextb=b[t+1,self.dest];b[t]=nextb@q[t]
            post[t]=q[t]*(f[t]@nextb)/mass
        if not np.isclose(b[0,0],mass,rtol=1e-8,atol=1e-300) or not np.allclose(post.sum(1),1,rtol=0,atol=1e-7):raise ValueError('inconsistent event gradient')
        cond=np.zeros_like(a)
        for k,c in enumerate(self.mapping):np.divide(a[:,k]*post[:,c],q[:,c],out=cond[:,k],where=q[:,c]>0)
        return -float(np.log(mass)),a-cond

class CTCCompletion(CTCPresence):
    """Conditional full presence given shared strict-prefix presence.

    The automaton retains a prefix-seen flag and a separate absorbing full
    state. Prefix-only mass is computed directly, not as a subtraction of
    near-equal probabilities. No physical word-boundary assertion.
    """
    def __init__(self,full,prefix,classes):
        # Reuse input validation for both sets.
        super().__init__(full,classes)
        CTCPresence(prefix,classes)
        f=[tuple(x) for x in full];p=[tuple(x) for x in prefix]
        if not all(any(len(a)<len(b) and b[:len(a)]==a for a in p)for b in f) or not all(any(len(a)<len(b)and b[:len(a)]==a for b in f)for a in p):
            raise ValueError('prefix must cover each full path strictly')
        C=self.C;m=self.mapping
        F=[tuple(m[k]for k in b)for b in f];Q=[tuple(m[k]for k in a)for a in p]
        P=sorted({a[:k]for a in F for k in range(len(a))},key=lambda a:(len(a),a))
        idx={a:i for i,a in enumerate(P)};B=len(P)*C;S=2*B+1
        dest=np.full((S,C),2*B,dtype=np.int64)
        for flag in (0,1):
            for i,a in enumerate(P):
                for prev in range(C):
                    for c in range(C):
                        s=flag*B+i*C+prev
                        if c==0 or c==prev:dest[s,c]=flag*B+i*C+c;continue
                        z=a+(c,)
                        if any(len(b)<=len(z)and z[-len(b):]==b for b in F):continue
                        newflag=int(flag or any(len(b)<=len(z)and z[-len(b):]==b for b in Q))
                        candidates=[b for b in P if not b or (len(b)<=len(z)and z[-len(b):]==b)]
                        dest[s,c]=newflag*B+idx[max(candidates,key=len)]*C+c
        self.B=B;self.dest=dest;self.S=S;self.hit=2*B
    def conditional_gradient(self,logp,complete=True):
        ids=np.arange(self.S);prefix=ids>=self.B
        numer=ids==self.hit if complete else (prefix & (ids!=self.hit))
        u,du=self._masked_loss(logp,numer);v,dv=self._masked_loss(logp,prefix)
        return u-v,du-dv

class PresenceStream:
    """Bounded forward-only probability state for a supplied CTC automaton.

    An absorbing event is monotonic within one explicitly started window.
    It is not a rolling-window score and never resets implicitly. A caller
    must decide window policy and boundary/threshold independently.
    """
    def __init__(self,automaton,max_ticks):
        if not isinstance(automaton,CTCPresence) or type(max_ticks) is not int or max_ticks<1:
            raise ValueError('invalid finite online window')
        self.automaton=automaton;self.max_ticks=max_ticks
        self.reset()
    def reset(self):
        self.ticks=0;self.state=np.zeros(self.automaton.S);self.state[0]=1.
    def push(self,logp):
        a=self.automaton;p=np.asarray(logp,dtype=np.float64)
        if self.ticks>=self.max_ticks:raise ValueError('window exhausted; explicit reset required')
        if p.shape!=(a.classes,) or not np.isfinite(p).all() or not np.isclose(np.logaddexp.reduce(p),0,atol=1e-6,rtol=0):raise ValueError('invalid tick')
        q=np.bincount(a.mapping,weights=np.exp(p-np.logaddexp.reduce(p)),minlength=a.C)
        self.state=np.bincount(a.dest.ravel(),weights=(self.state[:,None]*q).ravel(),minlength=a.S)
        if not np.isclose(self.state.sum(),1,atol=1e-8,rtol=0):raise ValueError('mass not conserved')
        self.ticks+=1
        return self.probabilities()
    def probabilities(self):
        a=self.automaton;hit=float(self.state[a.hit]);nohit=float(self.state[:a.hit].sum())
        if isinstance(a,CTCCompletion):
            prefix_only=float(self.state[a.B:a.hit].sum());prefix=hit+prefix_only
            return dict(hit=hit,nohit=nohit,prefix_only=prefix_only,prefix=prefix,conditional=None if prefix<=0 else hit/prefix)
        return dict(hit=hit,nohit=nohit)
