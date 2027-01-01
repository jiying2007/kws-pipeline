"""Reconstruct V1350 exposed CAL actual PCM streams, frozen heads. No LOCKED readout or fitting."""
from pathlib import Path
import sys,json,collections,time,hashlib
import numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;D=R/'v1350_query_coverage'
sys.path.insert(0,str(R/'v1347_reciprocal'))
from cache import load_encoder,sha,H
from runtime import features,callbacks,match
from head import Head,windows,MAXQ,PAD
from train import ids
from terminal import diagnostics
J=lambda p:json.loads(p.read_text())
ARMS=('endpoint','grid')
BINS=(4,16,32)
def load():
 t=J(D/'hidden-receipt.json');enc,mu,sd,esh=load_encoder('baseline');states={}
 for arm in ARMS:
  f=D/(arm+'-head.pt');fit=J(D/(arm+'-fit.json'))
  if sha(f)!=fit['head_sha']or fit['encoder_sha']!=esh or fit['hidden_sha']!=sha(D/'hidden-receipt.json'):raise ValueError('checkpoint')
  h=Head().eval();h.load_state_dict(torch.load(f,weights_only=True));states[arm]=(h,enc,mu,sd,np.array(t['mean'],np.float32),np.array(t['std'],np.float32))
 return states
def read_streams():
 d=J(D/'manifest.json');a=D/'audio.npz';sel=J(D/'selection.json')
 if sha(a)!=d['audio_sha']:raise ValueError('PCM archive')
 z=np.load(a);ks=[];Q=[]
 for i,p in enumerate(sel['held']['CAL']):
  if p['intent']:ks.extend([2*i,2*i+1]);Q.extend(ids(q)for q in p['phones'])
 old=J(D/'cal-receipt.json');expected={x['group']:x for x in old['events']};out={}
 for root in ('piper','kitten'):
  for cond in ('clean','white5'):
   rows=[r for r in d['rows']if r['split']=='CAL'and r['root']==root and r['condition']==cond]
   rng=np.random.default_rng(135001);rows=[rows[i]for i in rng.permutation(len(rows))];parts=[];intent=[];off=0;unknown=0
   for r in rows:
    y=z[r['key']]
    if H(y)!=r['pcm_sha']:raise ValueError('row')
    k=2*r['family']+r['role'];span=r['span']
    if k in ks:
     if span is None:unknown+=1
     else:intent.append(dict(query=k,start=span[0]+off,end=span[1]+off,stratum=r['stratum'],key=r['key']))
    parts.extend([y,np.zeros(1600,np.int16)]);off+=len(y)+1600
   pcm=np.concatenate(parts);group=root+'|'+cond
   if H(pcm)!=expected[group]['pcm_sha']or [[r['query'],r['start'],r['end']]for r in intent]!=expected[group]['intents']:raise ValueError('old CAL reconstruction')
   out[group]=dict(pcm=pcm,intents=intent,unknown=unknown,pcm_sha=H(pcm))
 return ks,Q,out
def trace(state,x,ends,Q):
 h=state[0];q=np.full((len(Q),MAXQ),PAD,np.int64);l=np.array([len(v)for v in Q],np.int64)
 for j,v in enumerate(Q):q[j,:len(v)]=v
 result=collections.defaultdict(list);max_delta=0.;total=0
 with torch.no_grad():
  for start in range(0,len(ends),64):
   ee=np.asarray(ends[start:start+64]);a,v=windows(x,ee);N=len(ee);K=len(Q)
   mask=np.repeat(v,K,axis=0);ll=np.tile(l,N);ok=mask.sum(1)>=ll;mask[~ok]=True
   aa=torch.tensor(np.repeat(a,K,axis=0));vv=torch.tensor(mask);qq=torch.tensor(np.tile(q,(N,1)));ls=torch.tensor(ll)
   t=diagnostics(h,aa,vv,qq,ls,BINS);original=h(aa,vv,qq,ls);delta=float((t['old']-original).abs().max());max_delta=max(max_delta,delta)
   if delta>5e-5:raise ValueError(('old score parity',delta))
   for k,arr in t.items():
    z=arr.numpy().copy();z[~ok]=-1e6;result[k].append(z.reshape(N,K))
   total+=int(ok.sum())
 return {k:np.concatenate(v)for k,v in result.items()},max_delta,total
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);states=load();ks,Q,streams=read_streams();out={};arrays={}
 for arm,state in states.items():
  out[arm]={}
  for group,s in streams.items():
   f=features(state,s['pcm']);ends=np.arange(8,len(f)+1,4);v,delta,n=trace(state,f,ends,Q);prefix=arm+'|'+group
   for k,a in v.items():arrays[prefix+'|'+k]=a
   arrays[prefix+'|ends']=ends;out[arm][group]=dict(pcm_sha=s['pcm_sha'],intents=s['intents'],unknown=s['unknown'],seconds=len(s['pcm'])/16000,old_parity=delta,queries=n,windows=len(ends))
   print(arm,group,len(ends),n,delta,flush=True)
 p=P/'cal-trace.npz';np.savez_compressed(p,**arrays);(P/'cal-trace.json').write_text(json.dumps(dict(scope='Exposed V1350 CAL only, no fitting/held scoring',keys=ks,arms=out,archive_sha=sha(p),source_manifest_sha=sha(D/'manifest.json'),source_cal_sha=sha(D/'calibration.json'),source_fit_sha={a:sha(D/(a+'-fit.json'))for a in ARMS}),separators=(',',':'))+'\n')
if __name__=='__main__':main()
