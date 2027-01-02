"""Fresh frozen ordinary-word board; no retuning. Same raw winner, only partition score."""
from pathlib import Path
import sys,json,collections,numpy as np,torch,math
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1356_ownership'
sys.path[:0]=[str(P),str(V),str(R/'v1347_reciprocal'),str(R/'v1357_rerank')]
from mine_all import base_model,J,sha,H,Local,ids
from train_data import extract
sys.path.insert(0,str(R/'v1357_rerank'))
from torch.nn.functional import log_softmax
from runtime import callbacks,match
from ownership import forward_backward,fixed_competing
from rerank import evaluate
from background import free_windows,score_bank
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);m,mu,sd,b=base_model();arm=sys.argv[1]
 if arm=='baseline':f={'sha':b}
 else:
  fp=P/(arm+'-model.pt');f=J(P/(arm+'-fit.json'))
  if sha(fp)!=f['sha']or f['base']!=b:raise ValueError('fit')
  m.load_state_dict(torch.load(fp,weights_only=True))
 m.eval();d=J(P/'check-manifest.json');fp0=P/'check-audio.npz'
 if sha(fp0)!=d['audio_sha']:raise ValueError('PCM')
 Z=np.load(fp0);qs={r['family']:[ids(q)for q in r['qs']]for r in d['rows']};keys=[2*i+j for i in sorted(qs)for j in (0,1)if any(r['family']==i and r['intent']for r in d['rows'])];Q=[list(qs[k//2][k%2])for k in keys];body=[];rows=d['rows'];stats={};trace={};g0={};cell=0
 for r in rows:
  y=Z[r['pcm_key']]
  if H(y)!=r['pcm_sha']:raise ValueError('row')
  x=(extract(y)-mu)/sd
  with torch.no_grad():lp=log_softmax(m(torch.tensor(x)[None])[0],dim=-1).numpy().astype(np.float64)
  q=list(qs[r['family']][r['role']]);fo=list(qs[r['family']][1-r['role']]);t=(np.arange(len(lp))+1)*160-640;a,b=[v+r['mark_offset']for v in r['span']];v=(t>=a)&(t<b);p=lp[v];u=len(q);n=len(p)
  if n<u:body.append(dict(key=r['pcm_key'],root=r['root'],condition=r['condition'],pair=r['pair'],role=r['role'],scores=None,pcm_sha=r['pcm_sha']));continue
  free=free_windows(p,np.array([n]),n,u)[0];allq=[q,fo]+[list(q0)for i,v0 in qs.items()for q0 in v0 if i!=r['family']and len(q0)==u];sc={}
  for q0 in allq:
   raw=forward_backward(p,q0)[0];delta=min(0.,raw-free);sc[tuple(q0)]=dict(raw=raw,raw_first=fixed_competing(p,q0),bg_frame=raw+delta,bg_phone=raw+delta*n/u)
  scores={mode:[sc[tuple(q)][mode],sc[tuple(fo)][mode],max([z[mode]for k,z in sc.items()if k not in (tuple(q),tuple(fo))],default=-1e6)]for mode in ('raw','raw_first','bg_frame','bg_phone')}
  body.append(dict(key=r['pcm_key'],root=r['root'],condition=r['condition'],pair=r['pair'],role=r['role'],scores=scores,pcm_sha=r['pcm_sha'],free=free))
 print('body',len(body),flush=True)
 for root in ('piper','kitten'):
  for co in ('clean','white5'):
   rr=[r for r in rows if r['root']==root and r['condition']==co];rng=np.random.default_rng(135802);rr=[rr[i]for i in rng.permutation(len(rr))];parts=[];ints=[];off=0
   for r in rr:
    y=Z[r['pcm_key']]
    if r['intent']:
     a,b=r['span'];ints.append((2*r['family']+r['role'],int(round(a+r['mark_offset']+off)),int(round(b+r['mark_offset']+off))))
    parts.extend([y,np.zeros(3200,np.int16)]);off+=len(y)+3200
   pcm=np.concatenate(parts)
   with torch.no_grad():lp=log_softmax(m(torch.tensor((extract(pcm)-mu)/sd)[None])[0],dim=-1).numpy()
   ends=np.arange(8,len(lp)+1,4);D=[evaluate(lp,q,ends)for q in Q];raw=np.stack([v['raw']for v in D],1);first=np.stack([v['raw_first']for v in D],1);bins=np.stack([v['raw_bin']for v in D],1);ff,a,b,n=score_bank(lp,ends,Q,raw,bins);cell+=n;k=root+'|'+co;g0[k]=dict(seconds=len(pcm)/16000,pcm_sha=H(pcm),intents=ints,keys=keys,queries=Q,windows=len(ends));stats[k]={}
   for mode,v in [('raw',raw),('raw_first',first),('bg_frame',a),('bg_phone',b)]:
    stats[k][mode]={str(t):dict(match(callbacks(v,ends,keys,np.log(t)),ints))for t in (.1,.125,.15,.2,.275,.4,1.)};trace[k+'|'+mode]=v
   trace[k+'|ends']=ends;trace[k+'|raw_bin']=bins;trace[k+'|free']=ff;print(k,len(ends),n,flush=True)
 np.savez_compressed(P/(arm+'-trace.npz'),**trace);(P/(arm+'-receipt.json')).write_text(json.dumps(dict(scope='fresh ordinary synthetic board fixed scores, .15 and .1 preselected TRAIN diagnostic cuts no fit; no product acceptance',body_forwards=len(body),stream_forwards=4,shared_free_partitions=cell,model_sha=f['sha'],body=body,streams=g0,events=stats,trace_sha=sha(P/(arm+'-trace.npz'))),separators=(',',':'))+'\n')
if __name__=='__main__':main()
