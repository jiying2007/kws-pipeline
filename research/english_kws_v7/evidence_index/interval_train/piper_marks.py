"""Conservative native IPA/ARPAbet alignment, exact word consumption.
Ambiguous or unmatched word spans are unknown, not negatives."""
import numpy as np
from local_model import PHONES
ALIASES={'AA':('ɑ','ɑː'),'AE':('æ',),'AH':('ʌ','ɐ','ə'),'AO':('ɔ','ɔː'),'AW':('aʊ',),'AY':('aɪ',),'B':('b',),'CH':('tʃ',),'D':('d',),'DH':('ð',),'EH':('ɛ',),'ER':('ɜː','ɜːɹ','ɜɹ','ɚ','ɚɹ','əɹ'),'EY':('eɪ',),'F':('f',),'G':('ɡ','g'),'HH':('h',),'IH':('ɪ','ᵻ'),'IY':('i','iː'),'JH':('dʒ',),'K':('k',),'L':('l',),'M':('m',),'N':('n',),'NG':('ŋ',),'OW':('oʊ',),'OY':('ɔɪ',),'P':('p',),'R':('ɹ','r'),'S':('s',),'SH':('ʃ',),'T':('t',),'TH':('θ',),'UH':('ʊ',),'UW':('u','uː'),'V':('v',),'W':('w',),'Y':('j',),'Z':('z',),'ZH':('ʒ',)}
def match(chars,phones):
    """Only a unique full segmentation after removing stress; no edits/substitutions."""
    plain=[(i,c) for i,c in enumerate(chars) if c not in 'ˈˌ']
    s=''.join(c for _,c in plain);out=[]
    def go(k,off,spans):
        if k==len(phones):
            if off==len(s):out.append(spans)
            return
        name=phones[k].rstrip('012')
        for a in ALIASES[name]:
            if s.startswith(a,off):
                end=off+len(a);go(k+1,end,spans+[(plain[off][0],plain[end-1][0]+1)])
    go(0,0,[])
    return out[0] if len(out)==1 else None

def native_marks(parts,symbols,ids,duration,inv,hop,ratio):
    s=list(symbols);edges=[2];seq=list(inv['^'])+list(inv['_'])
    for c in s:seq+=list(inv[c])+list(inv['_']);edges.append(len(seq))
    seq+=list(inv['$'])
    if seq!=list(ids):raise ValueError('native IDs mismatch')
    d=np.asarray(duration,float)
    if len(d)!=len(seq) or not np.isfinite(d).all() or (d<0).any():raise ValueError('duration')
    clock=np.r_[0,np.cumsum(d)*hop*ratio];ranges=[];i=0
    while i<len(s):
        if s[i]==' ':i+=1;continue
        j=i+1
        while j<len(s) and s[j]!=' ':j+=1
        k=j
        while k>i and s[k-1] in '.,!?;:':k-=1
        if k>i:ranges.append((i,k))
        i=j
    if len(ranges)!=len(parts):raise ValueError('word count mismatch')
    marks=[];unknown=[];qualified=[];word_spans=[]
    for part,(i,j) in zip(parts,ranges):
        a,b=clock[edges[i]],clock[edges[j]];word_spans.append([float(a),float(b)]);spans=match(s[i:j],part)
        qualified.append(spans is not None)
        if spans is None:unknown.append((float(a),float(b)));continue
        for (lo,hi),p in zip(spans,part):
            marks.append((float(clock[edges[i+lo]]),float(clock[edges[i+hi]]),PHONES.index(p.rstrip('012'))))
    return marks,unknown,qualified,word_spans

def targets(marks,unknown,n,width=640):
    centers=(np.arange(n)+1)*160-640;Y=np.zeros((n,40),np.float32)
    for a,b,c in marks:
        w=np.maximum(0,np.minimum(centers+width/2,b)-np.maximum(centers-width/2,a))/width if width else ((centers>=a)&(centers<b)).astype(float)
        Y[:,c]+=w
    Y[:,39]=np.maximum(0,1-Y[:,:39].sum(1));Y/=Y.sum(1,keepdims=True)
    # Unknown intervals get no loss, including overlapping soft support.
    for a,b in unknown:Y[(centers+width/2>=a)&(centers-width/2<b)]=0
    return Y
