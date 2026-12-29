"""Function-preserving widening of a causal Conv-GRU acoustic model.

Research initialization, not a deployment sizing rule. Existing hidden units
retain their computation exactly; new units have nonzero input activations
but cannot affect existing gates or outputs until optimization updates them.
"""
import numpy as np

def widen_conv_gru(params, width, seed=0):
    p={k:np.asarray(v,dtype=np.float64) for k,v in params.items()}
    expected={'conv.weight','conv.bias','gru.weight_ih_l0','gru.weight_hh_l0','gru.bias_ih_l0','gru.bias_hh_l0','out.weight','out.bias'}
    if set(p)!=expected or p['conv.bias'].ndim!=1 or p['out.weight'].ndim!=2:
        raise ValueError('invalid parameter state')
    h=len(p['conv.bias'])
    if not isinstance(width,int) or isinstance(width,bool) or width<=h:
        raise ValueError('width must exceed existing positive hidden width')
    w=p['conv.weight']
    if w.ndim!=3 or w.shape[0]!=h or h<=0:
        raise ValueError('invalid convolution shape')
    _,d,k=w.shape
    if d<=0 or k!=3 or p['out.weight'].shape[0]<=0:
        raise ValueError('invalid causal model shape')
    o=p['out.weight'].shape[0]
    shapes={'conv.weight':(h,d,k),'conv.bias':(h,),
            'gru.weight_ih_l0':(3*h,h),'gru.weight_hh_l0':(3*h,h),
            'gru.bias_ih_l0':(3*h,),'gru.bias_hh_l0':(3*h,),
            'out.weight':(o,h),'out.bias':(o,)}
    if set(p)!=set(shapes) or any(p[n].shape!=s or not np.isfinite(p[n]).all() for n,s in shapes.items()):
        raise ValueError('invalid parameter state')
    rng=np.random.default_rng(seed)
    z={}
    z['conv.weight']=rng.normal(0,1/np.sqrt(d*k),(width,d,k))
    z['conv.weight'][:h]=w
    z['conv.bias']=np.zeros(width);z['conv.bias'][:h]=p['conv.bias']
    for name in ('gru.weight_ih_l0','gru.weight_hh_l0'):
        a=rng.normal(0,1/np.sqrt(width),(3,width,width))
        old=p[name].reshape(3,h,h)
        a[:,:h,:]=0
        a[:,:h,:h]=old
        z[name]=a.reshape(3*width,width)
    for name in ('gru.bias_ih_l0','gru.bias_hh_l0'):
        a=np.zeros((3,width));a[:,:h]=p[name].reshape(3,h)
        z[name]=a.reshape(3*width)
    z['out.weight']=np.zeros((o,width));z['out.weight'][:,:h]=p['out.weight']
    z['out.bias']=p['out.bias'].copy()
    return z
