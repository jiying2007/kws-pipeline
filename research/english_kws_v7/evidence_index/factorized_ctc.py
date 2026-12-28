"""Exact weighted CTC over deterministic union of Cartesian native token slots.
Alternative sequences are deduplicated by deterministic prefix states; uniform
prior over distinct full sequences, no enumeration or top-path truncation.
Only rectangular fixed-length expansions supported per phoneme; fail closed.
"""
import math,itertools,collections
import numpy as np

def factor_slots(references,mapping,units):
    if not references:raise ValueError('empty references')
    out=set()
    for seq in references:
        if not seq:raise ValueError('empty pronunciation')
        slots=[]
        for phon in seq:
            if phon not in mapping:raise ValueError('unsupported phone')
            raw=[tuple(units[t] for t in v) for v in mapping[phon]]
            opts=set(raw)
            if len(opts)!=len(raw):raise ValueError('duplicate phoneme option')
            if not opts or any(not a or any(k<=0 for k in a) for a in opts) or len({len(x) for x in opts})!=1:
                raise ValueError('nonrectangular expansion length')
            a=[tuple(sorted({v[i] for v in opts})) for i in range(len(next(iter(opts))))]
            if math.prod(map(len,a))!=len(opts):raise ValueError('nonrectangular correlated expansion')
            slots+=a
        out.add(tuple(slots))
    return sorted(out)

class FactorCTC:
    def __init__(self,refs,classes=75):
        self.refs=tuple(sorted(set(tuple(tuple(sorted(set(s))) for s in r) for r in refs)))
        if not self.refs or any(not r or any(not s or any(type(k) is not int or not 0<k<classes for k in s) for s in r) for r in self.refs):raise ValueError('invalid factor reference')
        self.C=classes
        # Deterministic layer: state (depth, active reference IDs).
        nodes=[(0,tuple(range(len(self.refs))))];index={nodes[0]:0};edges=[];term=[]
        for dep,active in nodes:
            term.append(any(len(self.refs[j])==dep for j in active))
            labelset=sorted({k for j in active if len(self.refs[j])>dep for k in self.refs[j][dep]})
            e={}
            for k in labelset:
                z=(dep+1,tuple(j for j in active if len(self.refs[j])>dep and k in self.refs[j][dep]))
                if z not in index:index[z]=len(nodes);nodes.append(z)
                e[k]=index[z]
            edges.append(e)
        count=[0]*len(nodes)
        for q in reversed(range(len(nodes))):count[q]=int(term[q])+sum(count[j] for j in edges[q].values())
        self.path_count=count[0];self.node_count=len(nodes);self.min_len=min(map(len,self.refs))
        # Worst minimal CTC duration across accepted sequences (including repeats).
        longest={}
        def bound(q,last):
            key=(q,last)
            if key not in longest:
                a=[0] if term[q] else []
                a += [1+int(k==last)+bound(j,k) for k,j in edges[q].items()]
                longest[key]=max(a)
            return longest[key]
        self.max_min_ticks=bound(0,-1)
        # Unique blank state per node; last-token states are keyed by destination and ID.
        st=[(q,0) for q in range(len(nodes))]
        non=sorted({(j,k) for e in edges for k,j in e.items()})
        st+=non;sid={p:i for i,p in enumerate(st)}
        src=[];dst=[];weight=[]
        def edge(i,j,w=0.):src.append(i);dst.append(j);weight.append(w)
        for i,(q,last) in enumerate(st):
            edge(i,i)
            if last:edge(i,sid[q,0])
            for k,j in edges[q].items():
                if k!=last:edge(i,sid[j,k],math.log(count[j])-math.log(count[q]))
        self.src=np.array(src);self.dst=np.array(dst);self.w=np.array(weight);self.labels=np.array([k for q,k in st]);self.S=len(st)
        self.end=np.array([-math.log(count[q]) if term[q] else -np.inf for q,k in st])
        self.start=sid[0,0]
    def exact(self,pred):
        return any(len(r)==len(pred) and all(k in s for k,s in zip(pred,r)) for r in self.refs)
    def min_edit(self,pred):
        best=10**9
        for r in self.refs:
            a=list(range(len(r)+1))
            for k in pred:
                b=[a[0]+1]
                for j,s in enumerate(r):b.append(min(a[j+1]+1,b[-1]+1,a[j]+(k not in s)))
                a=b
            best=min(best,a[-1])
        return best
    def loss_gradient(self,logp,reference_length=None):
        p=np.asarray(logp,dtype=np.float64)
        if p.ndim!=2 or p.shape[1]!=self.C or len(p)<self.max_min_ticks or not np.isfinite(p).all():raise ValueError('invalid or unreachable full graph')
        if not np.allclose(np.exp(p).sum(1),1,rtol=0,atol=1e-5):raise ValueError('unnormalized log posterior')
        n=self.min_len if reference_length is None else reference_length
        if type(n) is not int or n<1:raise ValueError('invalid normalizer')
        T=len(p);a=np.full((T,self.S),-np.inf);prev=np.full(self.S,-np.inf);prev[self.start]=0
        emit=p[:,self.labels]
        for t in range(T):
            z=np.full(self.S,-np.inf);np.logaddexp.at(z,self.dst,prev[self.src]+self.w)
            a[t]=z+emit[t];prev=a[t]
        mass=np.logaddexp.reduce(a[-1]+self.end)
        if not np.isfinite(mass):raise ValueError('empty likelihood')
        b=np.full_like(a,-np.inf);b[-1]=self.end
        for t in range(T-2,-1,-1):
            z=np.full(self.S,-np.inf);np.logaddexp.at(z,self.src,self.w+emit[t+1,self.dst]+b[t+1,self.dst]);b[t]=z
        post=np.exp(a+b-mass);g=np.exp(p)
        for i,k in enumerate(self.labels):g[:,k]-=post[:,i]
        return -float(mass)/n,g/n
