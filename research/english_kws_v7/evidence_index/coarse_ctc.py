"""Exact fine-to-coarse CTC marginalization and causal encoder width expansion."""
import numpy as np
def coarse_map(phone_ids,out=43):
    groups=[('AA','AO','AH','ER'),('AE','EH','IH','IY'),('AW','AY','EY','OW','OY'),('UH','UW'),('P','B','T','D','K','G'),('F','V','S','Z','SH','ZH','TH','DH','HH'),('CH','JH'),('M','N','NG'),('R','L','W','Y')]
    result=np.full(out,len(groups)+1,int);result[0]=0;used=set()
    for idx,phones in enumerate(groups,1):
        for p in phones:
            k=int(phone_ids[p])
            if k<=0 or k>=out or k in used:raise ValueError('bad mapping')
            used.add(k);result[k]=idx
    if used!=set(phone_ids.values()):raise ValueError('phone coverage mismatch')
    return result
def coarse_loss(logp,target,mapping,ctc):
    lp=np.asarray(logp,float);m=np.asarray(mapping,int);target=np.asarray(target,int)
    if lp.ndim!=2 or m.shape!=(lp.shape[1],)or m[0]!=0 or np.any(m[1:]==0)or set(m)!=set(range(m.max()+1))or np.any(target<=0)or np.any(target>=len(m)):raise ValueError('invalid map')
    coarse=np.stack([np.logaddexp.reduce(lp[:,m==i],axis=1)for i in range(m.max()+1)],axis=1)
    y=m[target];count=len(y)+int(np.sum(y[1:]==y[:-1]))
    if len(lp)<count:return None
    loss,g=ctc(coarse,y);fine=g[:,m]*np.exp(lp-coarse[:,m]);return loss,fine
def expand_encoder(p,new_h=96,seed=1096):
    h=len(p['conv.bias'])
    if new_h<h:raise ValueError('not expansion')
    if new_h==h:return {k:v.copy()for k,v in p.items()}
    rng=np.random.default_rng(seed);q={}
    v=p['conv.weight'];q['conv.weight']=rng.normal(0,.03,(new_h,*v.shape[1:]));q['conv.weight'][:h]=v
    q['conv.bias']=np.zeros(new_h);q['conv.bias'][:h]=p['conv.bias']
    for name in ('gru.weight_ih_l0','gru.weight_hh_l0'):
        z=rng.normal(0,.03,(3*new_h,new_h))
        for k in range(3):
            z[k*new_h:k*new_h+h,:]=0;z[k*new_h:k*new_h+h,:h]=p[name][k*h:(k+1)*h]
        q[name]=z
    for name in ('gru.bias_ih_l0','gru.bias_hh_l0'):
        z=np.zeros(3*new_h)
        for k in range(3):z[k*new_h:k*new_h+h]=p[name][k*h:(k+1)*h]
        q[name]=z
    q['out.weight']=np.zeros((p['out.weight'].shape[0],new_h));q['out.weight'][:,:h]=p['out.weight'];q['out.bias']=p['out.bias'].copy()
    return q
