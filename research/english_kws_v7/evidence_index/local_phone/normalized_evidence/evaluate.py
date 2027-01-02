"""Independent CHECK, frozen thresholds, paired root/voice/carrier and C parity."""
from pathlib import Path
import sys,json,collections,numpy as np,torch,math,time,resource
P=Path(__file__).resolve().parent;R=P.parent
sys.path.insert(0,str(R/'v1360_adaptive'))
from mine_all import base_model,J,sha,H,ids
from train_data import extract
sys.path.insert(0,str(P))
from bottleneck import Evidence,numpy_path
from normalized import NormalizedEvidence
from train_margin import load_init,INIT
from bn_runtime import runtime
sys.path[:0]=[str(R/'v1357_rerank'),str(R/'v1356_ownership'),str(R/'v1347_reciprocal')]
from runtime import callbacks,match
from rerank import evaluate
from background import score_bank
CUT=(-1.,0.,.5,1.,1.5,2.)
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);model,mu,sd,legacy_base=load_init();b=INIT;arm=sys.argv[1];f={'sha':b}
 if arm!='baseline':
  fp=P/(arm+'-model.pt');f=J(P/(arm+'-fit.json'));assert sha(fp)==f['sha'] and f['base']==b;model=NormalizedEvidence(model.trunk,arm);model.load_state_dict(torch.load(fp,weights_only=True))
 model.eval();d=J(P/'check/check-manifest.json');fp=P/'check/check-audio.npz';assert sha(fp)==d['audio_sha'];Z=np.load(fp);rows=d['rows'];qs={r['family']:[ids(q)for q in r['qs']]for r in rows};keys=[2*i+j for i in sorted(qs)for j in (0,1)if any(r['family']==i and r['intent']for r in rows)];Q=[list(qs[k//2][k%2])for k in keys];allQ=[list(q)for k,v in sorted(qs.items())for q in v];body=[];streams={};trace={};cpu=collections.Counter();parity=0.;nc=0;prefix_error=0.;state_bytes=0
 def forward(y):
  x=(extract(y)-mu)/sd
  with torch.no_grad():lp,e=model(torch.tensor(x)[None])
  return lp[0].numpy().astype(np.float64),e[0].numpy().astype(np.float64),x
 for r in rows:
  y=Z[r['pcm_key']];assert H(y)==r['pcm_sha'];lp,e,x=forward(y)
  end=r['span'][1]+r['mark_offset'];times=(np.arange(len(e))+1)*160;v=(times>=end)&(times<=end+2560)
  sc=np.stack([numpy_path(e,q)for q in allQ],1);values=sc[v].max(0)if v.any()else np.full(len(allQ),-1e4)
  t=2*r['family']+r['role'];s=values[t];fo=values[t^1];other=max(values[np.arange(len(values))//2!=r['family']]);critical=None
  if r['qualified'] and len(r['body_marks'])==len(qs[r['family']][r['role']]):
   pos=r['critical'];a,b0,pid=r['body_marks'][pos];centers=(np.arange(len(e))+1)*160-640;vm=(centers>=a+r['mark_offset'])&(centers<b0+r['mark_offset']);wrong=qs[r['family']][1-r['role']][pos]
   if vm.any() and pid==qs[r['family']][r['role']][pos]:
    critical=dict(frames=int(vm.sum()),expected=float(e[vm,pid].mean()),foil=float(e[vm,wrong].mean()))
  body.append(dict(critical=critical,key=r['pcm_key'],root=r['root'],voice=r['voice'],carrier=r['carrier'],family=r['family'],role=r['role'],condition=r['condition'],qualified=r['qualified'],pcm_sha=r['pcm_sha'],score=float(s),foil=float(fo),other=float(other)))
 print(arm,'body',len(body),flush=True)
 for root in ('piper','kitten'):
  for voice in (0,1):
   for carrier in (0,1):
    for co in ('clean','white5'):
     rr=[r for r in rows if (r['root'],r['voice'],r['carrier'],r['condition'])==(root,voice,carrier,co)];assert len(rr)==24
     rng=np.random.default_rng(136600);rr=[rr[i]for i in rng.permutation(len(rr))];parts=[];ints=[];off=0
     for r in rr:
      y=Z[r['pcm_key']]
      if r['intent']:
       a,b0=r['span'];ints.append((2*r['family']+r['role'],int(round(a+r['mark_offset']+off)),int(round(b0+r['mark_offset']+off))))
      parts.extend([y,np.zeros(3200,np.int16)]);off+=len(y)+3200
     pcm=np.concatenate(parts);t=time.process_time();lp,e,x=forward(pcm);t1=time.process_time();n=np.stack([numpy_path(e,q)for q in Q],1);t2=time.process_time();c,state_bytes=runtime(e,Q);t3=time.process_time();parity=max(parity,float(np.max(abs(n-c))));nc+=c.size
     if not np.allclose(n,c,atol=1e-8,rtol=1e-8):raise ValueError('C parity')
     # Causal encoder prefix on identical already observed feature bytes.
     i=len(x)//2
     with torch.no_grad():_,ee=model(torch.tensor(x[:i])[None])
     prefix_error=max(prefix_error,float(abs(ee[0].numpy()-e[:i]).max()))
     if prefix_error>1e-4:raise ValueError('causality')
     ends=np.arange(8,len(e)+1,4);s=n[ends-1];cs=c[ends-1];stats={}
     for th in CUT:
      ev=callbacks(s,ends,keys,th);assert ev==callbacks(cs,ends,keys,th);stats[str(th)]=dict(match(ev,ints))
     k=f'{root}|{voice}|{carrier}|{co}';trace[k+'|seq']=s;trace[k+'|ends']=ends;streams[k]=dict(seconds=len(pcm)/16000,pcm_sha=H(pcm),intents=ints,keys=keys,events=stats)
     cpu.update(encoder=t1-t,numpy_decoder=t2-t1,c_decoder=t3-t2,seconds=len(pcm)/16000)
     if False:
      D=[evaluate(lp,q,ends)for q in Q];raw=np.stack([v['raw']for v in D],1);bins=np.stack([v['raw_bin']for v in D],1);ff,fr,ph,n0=score_bank(lp,ends,Q,raw,bins);streams[k]['legacy']={mode:{str(th):dict(match(callbacks(z,ends,keys,np.log(th)),ints))for th in (.1,.15,.2,.275,.4)}for mode,z in [('raw',raw),('bg_phone',ph)]}
     print(arm,k,stats['0.0'],flush=True)
 np.savez_compressed(P/(arm+'-trace.npz'),**trace);(P/(arm+'-receipt.json')).write_text(json.dumps(dict(scope='fresh ordinary synthetic CHECK, no fitting; C11 decoder host only',model_sha=f['sha'],params=sum(v.numel()for v in model.parameters()),body_forwards=len(body),stream_forwards=len(streams),body=body,streams=streams,trace_sha=sha(P/(arm+'-trace.npz')),c_state_bytes=state_bytes,decoder_cells=nc,parity_max=parity,prefix_max=prefix_error,cpu={k:v for k,v in cpu.items()},peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),separators=(',',':'))+'\n')
if __name__=='__main__':main()
