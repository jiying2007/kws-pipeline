"""Finite complete-dictionary pronunciation alternatives for ordinary phrases.

No acoustic selection, no silent projection, explicit path-count cap.
"""
from itertools import product
import re
import math

def phrase_paths(words, dictionary, vocab, *, cap=16):
    if not words or type(cap)!=int or cap<1:raise ValueError("invalid phrase/cap")
    options=[]
    for word in words:
        raw=dictionary.get(word.lower(),set())
        if not raw:raise ValueError("missing word")
        seq=sorted({tuple(re.sub('[012]$','',p) for p in a) for a in raw})
        if any(not a or any(p not in vocab for p in a) for a in seq):raise ValueError("unsupported full variant")
        options.append(seq)
        if math.prod(map(len,options))>cap:raise ValueError("lattice cap exceeded")
    return sorted({tuple(p for a in group for p in a) for group in product(*options)})

def minimum_edit(pred, alternatives):
    if not alternatives:raise ValueError("empty alternatives")
    def lev(a,b):
        r=list(range(len(b)+1))
        for i,x in enumerate(a,1):
            z=[i]
            for j,y in enumerate(b,1):z.append(min(r[j]+1,z[-1]+1,r[j-1]+(x!=y)))
            r=z
        return r[-1]
    # Report fixed minimum edit across PREDECLARED alternatives. For variable
    # reference lengths, return chosen deterministic tie, not a hidden denominator.
    seq=min(alternatives,key=lambda s:(lev(pred,s),len(s),tuple(s)))
    return lev(pred,seq),len(seq),tuple(seq)

def edit_events(reference,prediction):
    """One deterministic optimal edit alignment; ties diagonal, delete, insert."""
    r=list(reference);p=list(prediction);n,m=len(r),len(p)
    d=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1):d[i][0]=i
    for j in range(m+1):d[0][j]=j
    for i in range(1,n+1):
        for j in range(1,m+1):
            d[i][j]=min(d[i-1][j-1]+(r[i-1]!=p[j-1]),d[i-1][j]+1,d[i][j-1]+1)
    out=[];i,j=n,m
    while i or j:
        if i and j and d[i][j]==d[i-1][j-1]+(r[i-1]!=p[j-1]):
            out.append(('match' if r[i-1]==p[j-1] else 'sub',r[i-1],p[j-1]));i-=1;j-=1
        elif i and d[i][j]==d[i-1][j]+1:out.append(('del',r[i-1],None));i-=1
        else:out.append(('ins',None,p[j-1]));j-=1
    return out[::-1]
