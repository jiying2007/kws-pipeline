"""Research host scorer, fixed 64 frames/40 ms stride, shared winner arbitration."""
from pathlib import Path
import json,hashlib,sys,collections
import numpy as np,torch
from head import Head,windows,WINDOW,MAXQ,PAD
from cache import load_encoder,encode,geometry,sha,H
from local_model import PHONES
P=Path(__file__).resolve().parent;R=P.parent;sys.path.append(str(R/'v1337_joint_word'))
from features import extract
J=lambda p:json.loads(p.read_text())
def ids(s):return [PHONES.index(v.rstrip('012'))for v in s.split()]
def queries(d,split):
    ranges=range(0,4)if split=='CAL'else range(6,10)
    keys=[];seq=[]
    for i in ranges:
        _,_,p,q=d['families'][i];keys.extend([2*i,2*i+1]);seq.extend([ids(p),ids(q)])
    return keys,seq
def load(arm):
    source=arm.rsplit('_',1)[0];hidden=J(P/'hidden-receipt.json')[source];fit=J(P/(arm+'-fit.json'));f=P/(arm+'-head.pt')
    if sha(f)!=fit['head_sha']or fit['source_sha']!=hidden['source_sha']:raise ValueError('head identity')
    h=Head().eval();h.load_state_dict(torch.load(f,weights_only=True))
    if source=='geometry':m,mu,sd=None,None,None
    else:
        m,mu,sd,s=load_encoder(source)
        if s!=fit['source_sha']:raise ValueError('encoder identity')
    return h,m,mu,sd,np.array(hidden['mean'],np.float32),np.array(hidden['std'],np.float32)
def features(state,pcm):
    _,m,mu,sd,hm,hs=state;x=extract(pcm);z=geometry(x)if m is None else encode(m,mu,sd,x)
    return (z-hm)/hs
def score(state,x,ends,Q):
    h=state[0];q=np.full((len(Q),MAXQ),PAD,np.int64);l=np.array([len(v)for v in Q],np.int64)
    for j,v in enumerate(Q):q[j,:len(v)]=v
    result=[]
    with torch.no_grad():
        for start in range(0,len(ends),64):
            e=np.asarray(ends[start:start+64]);a,v=windows(x,e);N=len(e);K=len(Q)
            # No callback before enough physical frames for query. All candidate queries remain in denominator.
            # Pad invalid early rows for safe scoring, then mask them with -inf.
            mask=np.repeat(v,K,axis=0);ll=np.tile(l,N);ok=mask.sum(1)>=ll
            mask[~ok]=True
            z=h(torch.tensor(np.repeat(a,K,axis=0)),torch.tensor(mask),torch.tensor(np.tile(q,(N,1))),torch.tensor(ll)).numpy().reshape(N,K)
            z.reshape(-1)[~ok]=-1e6;result.append(z)
    return np.concatenate(result)if result else np.empty((0,len(Q)),np.float32)
def callbacks(scores,ends,keys,threshold):
    win=scores.argmax(1);active=scores[np.arange(len(win)),win]>=threshold
    q=np.where(active,win,-1);change=(q>=0)&(q!=np.r_[-1,q[:-1]])
    return [[int(keys[j]),int(ends[i])*160]for i,j in zip(np.flatnonzero(change),q[change])]
def match(events,intents):
    for a,b in zip(intents,intents[1:]):
        if a[2]+8000>=b[2]:raise ValueError('ambiguous intent windows')
    matched=set();c=collections.Counter()
    for q,t in events:
        z=[i for i,(k,s,e)in enumerate(intents)if q==k and e<=t<=e+8000]
        if z:
            if z[0]in matched:c['duplicate']+=1
            else:matched.add(z[0])
        elif any(k==q and s<=t<e for k,s,e in intents):c['early']+=1
        elif any(k^1==q and s<=t<=e+8000 for k,s,e in intents):c['sibling']+=1
        else:c['other_false']+=1
    c['matched']=len(matched);c['intents']=len(intents);c['callbacks']=len(events);c['false']=len(events)-len(matched);return c
