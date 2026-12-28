"""Function-preserving widening of causal Conv-GRU acoustic encoder."""
import numpy as np

def widen_conv_gru(params,width,seed=1151):
    """Old gate blocks remain unchanged; new channels start active but cannot
    affect old channels or logits until optimized. GRU order reset/update/new.
    Returns new arrays, does not mutate the baseline.
    """
    p={k:np.asarray(v,dtype=np.float64) for k,v in params.items()}
    H=len(p['conv.bias'])
    if not isinstance(width,int) or width<=H:raise ValueError('width must increase')
    C,D,K=p['conv.weight'].shape
    if C!=H or K!=3 or p['out.weight'].shape[1]!=H:raise ValueError('shape')
    if any(not np.isfinite(v).all() for v in p.values()):raise ValueError('nonfinite')
    rng=np.random.default_rng(seed);n=width
    q={}
    q['conv.weight']=rng.normal(0,.1/np.sqrt(D*K),(n,D,K))
    q['conv.weight'][:H]=p['conv.weight']
    q['conv.bias']=np.zeros(n);q['conv.bias'][:H]=p['conv.bias']
    for name in ('ih','hh'):
        w=f'gru.weight_{name}_l0'; b=f'gru.bias_{name}_l0'
        if p[w].shape!=(3*H,H) or p[b].shape!=(3*H,):raise ValueError('gate shape')
        q[w]=rng.normal(0,1/np.sqrt(n),(3*n,n));q[b]=np.zeros(3*n)
        for g in range(3):
            sl=slice(g*n,g*n+H);old=slice(g*H,(g+1)*H)
            q[w][sl,:H]=p[w][old];q[w][sl,H:]=0;q[b][sl]=p[b][old]
    q['out.weight']=np.zeros((len(p['out.bias']),n));q['out.weight'][:,:H]=p['out.weight']
    q['out.bias']=p['out.bias'].copy()
    return q
