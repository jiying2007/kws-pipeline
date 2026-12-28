"""Joint role/background posterior event witnesses, one physical interval."""
import numpy as np
def joint_witness_loss(joint,positive,negative,mode='hard'):
    z=np.asarray(joint,float)
    if z.ndim!=3 or np.isnan(z).any()or np.isposinf(z).any()or mode not in ('hard','soft'):
        raise ValueError('score lattice or mode')
    U=np.logaddexp.reduce(z,axis=2);Z=np.logaddexp(0,U);logp=z-Z[:,:,None]
    probs=np.exp(logp);pos=[];neg=[];S=dict(pos=0,neg=0,missing_pos=0,missing_neg=0)
    for role,mask in positive:
        if not 0<=role<z.shape[2]:raise ValueError('role')
        valid=np.asarray(mask,bool)&np.isfinite(logp[:,:,role]);ii=np.argwhere(valid)
        if not len(ii):S['missing_pos']+=1;continue
        vals=logp[:,:,role][valid]
        if mode=='hard':
            k=int(np.argmax(vals));w=np.zeros(len(vals));w[k]=1.;l=-float(vals[k])
        else:
            mx=float(vals.max());ex=np.exp(vals-mx);w=ex/ex.sum();l=-(mx+np.log(ex.mean()))
        g=np.zeros_like(z)
        d=probs[valid].copy();d[:,role]-=1.;g[valid]=w[:,None]*d
        pos.append((l,g))
    for mask in negative:
        valid=np.asarray(mask,bool)&np.isfinite(U);ii=np.argwhere(valid)
        if not len(ii):S['missing_neg']+=1;continue
        k=int(np.argmax(U[valid]));idx=tuple(ii[k]);l=float(np.logaddexp(0,U[idx]));g=np.zeros_like(z);g[idx]=probs[idx]
        neg.append((l,g))
    loss=0.;grad=np.zeros_like(z)
    for arr,weight,key in [(pos,.5,'pos'),(neg,.2,'neg')]:
        S[key]=len(arr)
        if arr:loss+=weight*float(np.mean([a for a,g in arr]));grad+=weight*sum(g for a,g in arr)/len(arr)
    return loss,grad,S
