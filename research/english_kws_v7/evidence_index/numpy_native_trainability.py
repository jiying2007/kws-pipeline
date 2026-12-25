"""Small CPU trainability diagnostic for causal Conv-GRU native-phone CTC.
No audio generation, target wake labels, or product acceptance. NumPy only.
"""
import numpy as np

def logsoftmax(x):
    z=x-x.max(-1,keepdims=True)
    return z-np.log(np.exp(z).sum(-1,keepdims=True))

def ctc_loss_gradient(logp,target):
    """Negative log mass, gradient w.r.t. logits, exact blank/repeat paths."""
    p=np.asarray(logp,dtype=np.float64)
    y=np.asarray(target,dtype=np.int64)
    if p.ndim!=2 or y.ndim!=1 or len(y)==0 or np.any(y<=0) or np.any(y>=p.shape[1]) or not np.isfinite(p).all():
        raise ValueError('invalid CTC input')
    T,C=p.shape
    if T<len(y)+np.count_nonzero(y[1:]==y[:-1]):raise ValueError('unreachable target')
    lab=np.zeros(2*len(y)+1,dtype=int);lab[1::2]=y
    S=len(lab); neg=-np.inf
    skip=np.zeros(S,dtype=bool);skip[2:]=(lab[2:]!=0)&(lab[2:]!=lab[:-2])
    a=np.full((T,S),neg);a[0,:2]=p[0,lab[:2]]
    for t in range(1,T):
        v=a[t-1]
        a[t]=p[t,lab]+np.logaddexp(np.logaddexp(v,np.r_[neg,v[:-1]]),np.where(skip,np.r_[neg,neg,v[:-2]],neg))
    mass=np.logaddexp(a[-1,-1],a[-1,-2])
    b=np.full((T,S),neg);b[-1,-2:]=0
    for t in range(T-2,-1,-1):
        v=b[t+1]+p[t+1,lab]
        b[t]=np.logaddexp(np.logaddexp(v,np.r_[v[1:],neg]),np.r_[np.where(skip[2:],v[2:],neg),neg,neg])
    post=np.exp(a+b-mass)
    grad=np.exp(p)
    for j,k in enumerate(lab):grad[:,k]-=post[:,j]
    return -float(mass),grad

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-700,700)))

def greedy(lp):
    a=np.argmax(lp,-1).tolist()
    return [k for i,k in enumerate(a) if k and (i==0 or a[i-1]!=k)]

class NativeNumpy:
    """PyTorch GRU-compatible reset/update/new ordering and causal Conv1d."""
    def __init__(self,params):
        self.p={k:np.array(v,dtype=np.float64,copy=True) for k,v in params.items()}
        if set(self.p)!=set(('conv.weight','conv.bias','gru.weight_ih_l0','gru.weight_hh_l0','gru.bias_ih_l0','gru.bias_hh_l0','out.weight','out.bias')):
            raise ValueError('state keys')
        self.m={k:np.zeros_like(v) for k,v in self.p.items()};self.v={k:np.zeros_like(v) for k,v in self.p.items()};self.step=0
    def forward(self,x):
        p=self.p;B,T,D=x.shape;H=len(p['conv.bias'])
        q=np.pad(x,((0,0),(2,0),(0,0)))
        win=np.stack([q[:,i:i+T,:] for i in range(3)],-1).reshape(B,T,D*3)
        conv=win@p['conv.weight'].reshape(H,-1).T+p['conv.bias'];a=np.maximum(conv,0)
        ip=a@p['gru.weight_ih_l0'].T+p['gru.bias_ih_l0']
        h=np.zeros((B,T+1,H));r=np.empty((B,T,H));z=r.copy();n=r.copy();hn=r.copy()
        for t in range(T):
            v=h[:,t]@p['gru.weight_hh_l0'].T+p['gru.bias_hh_l0']
            r[:,t]=sigmoid(ip[:,t,:H]+v[:,:H]);z[:,t]=sigmoid(ip[:,t,H:2*H]+v[:,H:2*H])
            hn[:,t]=v[:,2*H:];n[:,t]=np.tanh(ip[:,t,2*H:]+r[:,t]*hn[:,t])
            h[:,t+1]=(1-z[:,t])*n[:,t]+z[:,t]*h[:,t]
        lp=logsoftmax(h[:,1:]@p['out.weight'].T+p['out.bias'])
        return lp,(win,conv,a,h,r,z,n,hn)
    def backward(self,d,cache,hidden_gradient=None):
        win,conv,a,h,r,z,n,hn=cache;p=self.p;B,T,H=a.shape
        g={k:np.zeros_like(v) for k,v in p.items()}
        g['out.weight']=d.reshape(-1,d.shape[-1]).T@h[:,1:].reshape(-1,H)
        g['out.bias']=d.sum((0,1));dh=d@p['out.weight']
        if hidden_gradient is not None:
            q=np.asarray(hidden_gradient,dtype=np.float64)
            if q.shape!=dh.shape or not np.isfinite(q).all():raise ValueError('bad hidden gradient')
            dh=dh+q
        carry=np.zeros((B,H));di=np.zeros((B,T,3*H));dr=di.copy()
        for t in range(T-1,-1,-1):
            v=dh[:,t]+carry
            dn=v*(1-z[:,t])*(1-n[:,t]**2)
            dz=v*(h[:,t]-n[:,t])*z[:,t]*(1-z[:,t])
            drr=dn*hn[:,t]*r[:,t]*(1-r[:,t])
            di[:,t]=np.concatenate((drr,dz,dn),-1)
            dr[:,t]=np.concatenate((drr,dz,dn*r[:,t]),-1)
            carry=v*z[:,t]+dr[:,t]@p['gru.weight_hh_l0']
        g['gru.weight_ih_l0']=di.reshape(-1,3*H).T@a.reshape(-1,H)
        g['gru.weight_hh_l0']=dr.reshape(-1,3*H).T@h[:,:-1].reshape(-1,H)
        g['gru.bias_ih_l0']=di.sum((0,1));g['gru.bias_hh_l0']=dr.sum((0,1))
        dc=(di@p['gru.weight_ih_l0'])*(conv>0)
        g['conv.weight']=(dc.reshape(-1,H).T@win.reshape(-1,win.shape[-1])).reshape(p['conv.weight'].shape)
        g['conv.bias']=dc.sum((0,1))
        return g
    def update(self,g,lr=.001,clip=5.,wd=.0001):
        norm=np.sqrt(sum(np.sum(a*a) for a in g.values()))
        factor=min(1.,clip/max(norm,1e-30));self.step+=1
        for k,p in self.p.items():
            grad=g[k]*factor;m=self.m[k];v=self.v[k]
            m*=.9;m+=.1*grad;v*=.999;v+=.001*grad*grad
            p*=1-lr*wd;p-=lr*(m/(1-.9**self.step))/(np.sqrt(v/(1-.999**self.step))+1e-8)
        return float(norm)

def pack_trimmed_clock(x,hop):
    """Remove final possibly padded four-frame group on both clocks.
    Return trailing 4x40 windows at hop=2 or 4 original 10-ms frames.
    Does not recover 80-bin information or evaluate live streaming latency.
    """
    x=np.asarray(x)
    if x.ndim!=2 or x.shape[1]!=160 or len(x)<2 or hop not in (2,4) or not np.isfinite(x).all():
        raise ValueError('bad clock input')
    f=x[:-1].reshape(-1,40)
    p=np.pad(f,((4-hop,0),(0,0)))
    return np.stack([p[i:i+4].reshape(-1) for i in range(0,len(p)-3,hop)])
