"""Bounded causal exact CTC candidate spans with first/last phone endpoints.

Each span begins by emitting the first phone, ends by emitting the last.
No trailing/leading blank numerator or variable tick denominator is used.
Separate raw reference likelihood and fixed token-normalized readout;
no threshold or callback timing is implied.
"""
import numpy as np

class EndpointBank:
    def __init__(self,contracts,classes,max_ticks,min_ticks=1):
        if not isinstance(classes,int) or classes<2 or not isinstance(max_ticks,int) or not isinstance(min_ticks,int) or not 1<=min_ticks<=max_ticks or not contracts:
            raise ValueError('bad span or class contract')
        self.classes=classes;self.width=max_ticks;self.min_ticks=min_ticks;self.keys=tuple(contracts)
        self.states=[];self.keypaths={}
        for key,paths in contracts.items():
            z=[tuple(p) for p in paths]
            if not z or len(z)!=len(set(z)):raise ValueError('duplicate/empty contract')
            self.keypaths[key]=[]
            for y in z:
                if not y or any(not isinstance(k,(int,np.integer)) or not 0<k<classes for k in y):raise ValueError('bad phone')
                if len(y)+sum(a==b for a,b in zip(y,y[1:]))>max_ticks:raise ValueError('unreachable span')
                lab=np.zeros(2*len(y)-1,dtype=int);lab[::2]=y
                skip=np.zeros(len(lab),dtype=bool);skip[2:]=(lab[2:]!=0)&(lab[2:]!=lab[:-2]);self.keypaths[key].append(len(self.states))
                self.states.append((lab,skip,len(y),np.full((max_ticks,len(lab)),-np.inf)))
        self.reset()
    def reset(self):
        self.tick=0
        for _,_,_,d in self.states:d.fill(-np.inf)
    def push(self,logp):
        p=np.asarray(logp,dtype=np.float64)
        if p.shape!=(self.classes,) or not np.isfinite(p).all() or not np.isclose(np.logaddexp.reduce(p),0,atol=1e-5,rtol=0):raise ValueError('invalid posterior tick')
        mass=[]
        for lab,skip,_,d in self.states:
            # rows are exact age from current endpoint; age 1 starts this tick
            old=d[:-1].copy()
            # no blank before first/after last, so terminal is always phone
            adv=np.pad(old,((0,0),(1,0)),constant_values=-np.inf)[:,:len(lab)]
            skip2=np.pad(old,((0,0),(2,0)),constant_values=-np.inf)[:,:len(lab)]
            d[1:]=p[lab]+np.logaddexp(np.logaddexp(old,adv),np.where(skip,skip2,-np.inf))
            d[0].fill(-np.inf);d[0,0]=p[lab[0]]
            mass.append(d[:,-1].copy())
        self.tick+=1
        n=min(self.tick,self.width)
        out={}
        for k,ids in self.keypaths.items():
            v=np.logaddexp.reduce(np.stack([mass[i][:n] for i in ids]),axis=0)-np.log(len(ids))
            v[:self.min_ticks-1]=-np.inf
            out[k]=v
        return out

class GapEndpointBank:
    """Exact bounded-endpoint CTC with explicit maximum internal blank run.
    Packed G per-gap blank states; no dense predecessor matrix.
    """
    def __init__(self,contracts,classes,max_ticks,max_blank_ticks,min_ticks=1):
        if not isinstance(max_blank_ticks,int) or not 0<=max_blank_ticks<max_ticks:
            raise ValueError('bad maximum blank run')
        base=EndpointBank(contracts,classes,max_ticks,min_ticks)
        self.classes=classes;self.width=max_ticks;self.min_ticks=min_ticks;self.keys=base.keys;self.keypaths=base.keypaths;self.states=[];self.G=max_blank_ticks
        G=self.G
        for lab,_,_,_ in base.states:
            y=lab[::2].copy()
            if G==0 and np.any(y[1:]==y[:-1]):raise ValueError('repeat needs blank')
            n=(len(y)-1)*(G+1)+1
            self.states.append((y,np.full((max_ticks,n),-np.inf)))
        self.reset()
    def reset(self):
        self.tick=0
        for _,d in self.states:d.fill(-np.inf)
    def push(self,logp):
        p=np.asarray(logp,dtype=np.float64)
        if p.shape!=(self.classes,) or not np.isfinite(p).all() or not np.isclose(np.logaddexp.reduce(p),0,atol=1e-5,rtol=0):raise ValueError('invalid posterior tick')
        mass=[];G=self.G
        for y,d in self.states:
            prev=d[:-1]
            phone=prev[:,::G+1]
            incoming=np.full_like(phone,-np.inf)
            incoming[:,1:]=np.where(y[1:]!=y[:-1],phone[:,:-1],-np.inf)
            if G and len(y)>1:
                blocks=prev[:,:-1].reshape(len(prev),len(y)-1,G+1)
                incoming[:,1:]=np.logaddexp(incoming[:,1:],np.logaddexp.reduce(blocks[:,:,1:],axis=-1))
            nxt=np.empty_like(prev)
            nxt[:,::G+1]=p[y]+np.logaddexp(phone,incoming)
            if G and len(y)>1:
                nxt[:,:-1].reshape(len(prev),len(y)-1,G+1)[:,:,1:]=blocks[:,:,:-1]+p[0]
            d[1:]=nxt
            d[0].fill(-np.inf);d[0,0]=p[y[0]]
            mass.append(d[:,-1].copy())
        self.tick+=1;n=min(self.tick,self.width)
        out={}
        for k,ids in self.keypaths.items():
            v=np.logaddexp.reduce(np.stack([mass[i][:n] for i in ids]),axis=0)-np.log(len(ids))
            v[:self.min_ticks-1]=-np.inf;out[k]=v
        return out
