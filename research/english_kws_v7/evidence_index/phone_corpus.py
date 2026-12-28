"""General-phone corpus planning, independent lexical partitions and target exclusion."""
import collections,hashlib,re
def bare(x):return tuple(p.rstrip('012')for p in x)
def edit(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        z=[i]
        for j,y in enumerate(b,1):z.append(min(z[-1]+1,d[j]+1,d[j-1]+(x!=y)))
        d=z
    return d[-1]
def reserved(path,bodies,full):
    p=bare(path)
    if any(edit(p,b)<=1 for b in bodies):return True
    if any(len(b)>=4 and any(p[i:i+len(b)]==b for i in range(len(p)-len(b)+1))for b in bodies):return True
    for b in full:
        for n in (len(b)-1,len(b),len(b)+1):
            if n>0 and any(edit(p[i:i+n],b)<=1 for i in range(len(p)-n+1)):return True
    return False
def features(path):
    p=bare(path)
    return [('p',x)for x in sorted(set(p))]+[('b',x,y)for x,y in sorted(set(zip(p,p[1:])))] + [('s',p[0]),('e',p[-1])]
def select(rows,n):
    if len(rows)<n:raise ValueError('insufficient candidates')
    count=collections.Counter();out=[];pool=[(q,features(q['phones']))for q in rows]
    for _ in range(n):
        def score(v):
            q,f=v;return sum((5. if z[0]=='p'else 1.5 if z[0]in ('s','e')else 1.)/(1+count[z])**.75 for z in f)+.06*q['freq']
        k=max(range(len(pool)),key=lambda k:(score(pool[k]),pool[k][0]['word']));q,f=pool.pop(k);out.append(q);count.update(f)
    return out
def split_key(q):
    return int(hashlib.sha256((q['stem']+'|'+','.join(bare(q['phones']))).encode()).hexdigest()[:8],16)%100
