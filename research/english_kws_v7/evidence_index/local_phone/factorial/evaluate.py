"""Frozen student factorial: separate root, root-nested voice and carrier."""
from pathlib import Path
import sys,json,collections,numpy as np,torch,math
P=Path(__file__).resolve().parent;R=P.parent
sys.path.insert(0,str(R/'v1360_adaptive'))
from mine_all import base_model,J,sha,H,ids
from train_data import extract
sys.path[:0]=[str(R/'v1357_rerank'),str(R/'v1356_ownership'),str(R/'v1347_reciprocal')]
from torch.nn.functional import log_softmax
from runtime import callbacks,match
from ownership import forward_backward
from rerank import evaluate
from background import free_windows,score_bank
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);m,mu,sd,b=base_model();m.eval();d=J(P/'check-manifest.json');fp=P/'check-audio.npz';assert sha(fp)==d['audio_sha'];Z=np.load(fp);rows=d['rows'];qs={r['family']:[ids(q)for q in r['qs']]for r in rows};keys=[2*i+j for i in sorted(qs)for j in (0,1)if any(r['family']==i and r['intent']for r in rows)];Q=[list(qs[k//2][k%2])for k in keys];body=[];streams={};trace={};cell=0
 def forward(y):
  with torch.no_grad():return log_softmax(m(torch.tensor((extract(y)-mu)/sd)[None])[0],dim=-1).numpy().astype(np.float64)
 for r in rows:
  y=Z[r['pcm_key']];assert H(y)==r['pcm_sha'];lp=forward(y);q=list(qs[r['family']][r['role']]);fo=list(qs[r['family']][1-r['role']]);t=(np.arange(len(lp))+1)*160-640;a,b0=[v+r['mark_offset']for v in r['span']];v=(t>=a)&(t<b0);p=lp[v];u=len(q);n=len(p)
  z=dict(key=r['pcm_key'],family=r['family'],root=r['root'],voice=r['voice'],carrier=r['carrier'],condition=r['condition'],role=r['role'],qualified=r['qualified'],pcm_sha=r['pcm_sha'],local=None,body=None)
  if n>=u:
   raw=forward_backward(p,q)[0];wrong=forward_backward(p,fo)[0];free=free_windows(p,np.array([n]),n,u)[0];others=[list(w)for f,qps in qs.items()if f!=r['family']for w in qps if len(w)==u];other=max([forward_backward(p,w)[0]for w in others],default=-1e6)
   adj=lambda x:x+min(0.,x-free)*n/u
   z['body']=dict(raw=raw,foil=wrong,other=other,conditional=adj(raw),conditional_foil=adj(wrong),conditional_other=adj(other))
  if r['qualified'] and len(r['body_marks'])==u:
   i=r['critical'];a,b0,pid=r['body_marks'][i];w=(t>=a+r['mark_offset'])&(t<b0+r['mark_offset'])
   if w.any() and pid==q[i]:
    z['local']=dict(frames=int(w.sum()),margin=float(np.mean(lp[w,q[i]]-lp[w,fo[i]])),argmax=int(np.argmax(lp[w].mean(0)))==q[i])
  body.append(z)
 print('body',len(body),flush=True)
 for root in ('piper','kitten'):
  for v in (0,1):
   for c in (0,1):
    for co in ('clean','white5'):
     rr=[r for r in rows if (r['root'],r['voice'],r['carrier'],r['condition'])==(root,v,c,co)];assert len(rr)==12
     rng=np.random.default_rng(136100);rr=[rr[i]for i in rng.permutation(len(rr))];parts=[];ints=[];off=0
     for r in rr:
      y=Z[r['pcm_key']]
      if r['intent']:
       a,b0=r['span'];ints.append((2*r['family']+r['role'],int(round(a+r['mark_offset']+off)),int(round(b0+r['mark_offset']+off))))
      parts.extend([y,np.zeros(3200,np.int16)]);off+=len(y)+3200
     pcm=np.concatenate(parts);lp=forward(pcm);ends=np.arange(8,len(lp)+1,4);D=[evaluate(lp,q,ends)for q in Q];raw=np.stack([x['raw']for x in D],1);bins=np.stack([x['raw_bin']for x in D],1);ff,fr,ph,n=score_bank(lp,ends,Q,raw,bins);cell+=n;k=f'{root}|{v}|{c}|{co}';stats={}
     for mode,t0 in [('raw',raw),('bg_phone',ph)]:
      stats[mode]={str(th):dict(match(callbacks(t0,ends,keys,np.log(th)),ints))for th in (.1,.15,.2,.275,.4)};trace[k+'|'+mode]=t0
     trace[k+'|ends']=ends
     streams[k]=dict(seconds=len(pcm)/16000,pcm_sha=H(pcm),intents=ints,keys=keys,events=stats)
     print(k,n,flush=True)
 np.savez_compressed(P/'student-trace.npz',**trace);(P/'student-receipt.json').write_text(json.dumps(dict(scope='frozen ordinary synthetic factorial, no fit, nominal geometry',model_sha=b,model_params=sum(x.numel()for x in m.parameters()),body_forwards=len(body),streams=streams,body=body,shared_partitions=cell,trace_sha=sha(P/'student-trace.npz')),separators=(',',':'))+'\n')
if __name__=='__main__':main()
