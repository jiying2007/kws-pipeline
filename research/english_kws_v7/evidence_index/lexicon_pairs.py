"""Build pronunciation-family partitions before audio generation; no target data."""
import re,collections,hashlib
def bare(path):return tuple(p.rstrip('012')for p in path)
def stem(word):
    w=word.lower()
    for s in ('ing','ed','es','s'):
        if w.endswith(s) and len(w)-len(s)>=3:
            w=w[:-len(s)]
            if s in ('ing','ed') and len(w)>3 and w[-1]==w[-2]:w=w[:-1]
            break
    return w[:-1]if len(w)>3 and w.endswith('e')else w
def candidate_families(lines,freq,allowed,past_tails,minimum=2.8,deny=(),reserved_skeletons=()):
    groups=collections.defaultdict(lambda:collections.defaultdict(list))
    deny=set(deny);vowels=set('AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW'.split())
    for line in lines:
        z=line.split('#',1)[0].split()
        if len(z)<3:continue
        word=re.sub(r'\(\d+\)$','',z[0]);seq=tuple(z[1:]);p=bare(seq)
        if word in deny or not re.fullmatch('[a-z]+',word)or len(word)<2 or len(seq)>7 or not all(x in allowed for x in p)or freq.get(word,0)<minimum or not any(x[-1].isdigit()for x in seq):continue
        if p[0]in ('R','M','V','B')and p[1:]not in past_tails:
            lane='A'if p[0]in ('R','M')else'B';groups[(lane,'onset',0,seq[1:])][p[0]].append(word)
        for i,x in enumerate(p):
            if 0<i<len(p)-1 and x in ('R','M')and p[i-1]in vowels and p[i+1]in vowels:
                sk=seq[:i]+seq[i+1:]
                # the exact target-like context is reserved, never a training path.
                if bare(sk) in reserved_skeletons:continue
                groups[('A','intervocalic',i,sk)][x].append(word)
    out=[]
    for (lane,stratum,pos,tail),d in groups.items():
        a,b=('R','M')if lane=='A'else ('V','B')
        if a not in d or b not in d:continue
        x=max(d[a],key=lambda w:(freq[w],w));y=max(d[b],key=lambda w:(freq[w],w))
        if x==y:continue
        out.append(dict(lane=lane,stratum=stratum,position=pos,tail=list(tail),words=[x,y],score=min(freq[x],freq[y]),roles=[[ *tail[:pos],a,*tail[pos:]],[*tail[:pos],b,*tail[pos:]],list(tail)]))
    return out
def choose_families(rows,limit=48):
    # Union connected spelling stems or exact stressless phonetic skeletons across lanes.
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def join(i,k):
        a,b=find(i),find(k)
        if a!=b:parent[b]=a
    owners={}
    for i,q in enumerate(rows):
        keys=[('tail',bare(q['tail'])),*[('stem',stem(w))for w in q['words']]]
        for k in keys:
            if k in owners:join(i,owners[k])
            else:owners[k]=i
    groups=collections.defaultdict(list)
    for i,q in enumerate(rows):groups[find(i)].append(q)
    best=[]
    for v in groups.values():
        r=max(v,key=lambda q:(q['score'],tuple(q['words']),q['lane']));best.append(r)
    out=[]
    for l,stratum,n in [('A','onset',32),('A','intervocalic',32),('B','onset',48)]:
        k=sorted([q for q in best if q['lane']==l and q['stratum']==stratum],key=lambda q:(-q['score'],tuple(q['words'])))[:min(n,limit)]
        k.sort(key=lambda q:hashlib.sha256(str(q['roles']).encode()).hexdigest())
        for i,q in enumerate(k):out.append(dict(q,partition='held'if i%4==0 else'dev'))
    return out
