"""All segmentations, frozen exposed audio/grid, full predictor-history cache."""
import json,sys,time,collections
from pathlib import Path
import numpy as np
from segmentation import enumerate_paths,aggregate,whole_spans,complete_in_window
from fast import mass
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1331_open_guard';sys.path.insert(0,str(R/'v1329_native_tdt'))
from native import NativeTDT,H,sha
sys.path.insert(0,str(R/'v1330_tdt_prefix'));from lattice import logsoftmax
J=lambda p:json.load(open(p))
def main(split):
 D=J(V/(split+'-receipt.json'));F=J(V/'frozen-cal.json');assert D['protocol_sha']==F['protocol_sha']and F['cal_receipt_sha']==sha(V/'CAL-receipt.json') and D['encoded_sha']==sha(V/(split+'-encoded.npz'));z=np.load(V/(split+'-encoded.npz'))
 m=NativeTDT(2);paths={q:enumerate_paths(q,m.tokens,m.blank)for q in D['paths']};assert sum(map(len,paths.values()))==(60 if split=='CAL'else 62);assert all(list(v[0])==D['paths'][q]for q,v in paths.items())
 selected=[r for r in D['rows']if r['condition']=='white5'and r['carrier']==0];assert len(selected)==24
 zero=np.zeros((2,1,640),np.float32);rows=[];calls=0;dp=0;checks=0;maxerr=0.;t0=time.monotonic()
 for r in selected:
  h=z[r['key']];assert H(h)==r['encoded_sha'];ids=tuple(r['free']['token_ids']);frames=r['free']['frame_indices'];d,s=m._dec(m.blank,(zero,zero.copy()));pred={(): (d,s)};jc={};out=[];top={a:{}for a in ('single','tied','all_max','all_sum')};spans=whole_spans(ids,frames,r['free']['durations'],m.tokens)
  # Entire token history is the key; do not merge rendered-text-equivalent histories.
  def state(hist):
   if hist not in pred:
    d,s=state(hist[:-1]);pred[hist]=m._dec(hist[-1],s)
   return pred[hist]
  def score(a,b,pre,path):
   nonlocal calls,dp
   U=len(path)+1;T=b-a;bl=np.empty((T,U));lab=np.zeros((T,U));dur=np.empty((T,U,5))
   for u in range(U):
    history=pre+path[:u];d,s=state(history)
    for j,t in enumerate(range(a,b)):
     k=history,t
     if k not in jc:
      raw=m.j.run(None,dict(encoder_outputs=h[t][None,:,None].copy(),decoder_outputs=d))[0].reshape(-1);jc[k]=(logsoftmax(raw[:1025]),logsoftmax(raw[1025:]));calls+=1
     l,dl=jc[k];bl[j,u]=l[m.blank];dur[j,u]=dl
     if u<U-1:lab[j,u]=l[path[u]]
   dp+=1;return mass(bl,lab,dur)
  for g in r['grid']:
   a,b=g['window'];pre=ids[:g['prefix_tokens']];assert g['prefix_tokens']==sum(t<a for t in frames)
   resc={};all_mass={}
   for q,pp in paths.items():
    mm=[score(a,b,pre,path)for path in pp];err=abs(mm[0]-g['masses'][q]);checks+=1;maxerr=max(maxerr,err);assert err<1e-9,(split,r['key'],q,g['window'],err)
    resc[q]=aggregate(pp,mm);all_mass[q]=mm
   # Verify cached fixed background with same actual model, then reuse its numerical value.
   empty=score(a,b,pre,());free=score(a,b,pre,tuple(g['free_ids'])) if g['free_ids'] else empty
   for v,w in ((empty,g['empty']),(free,g['free_mass'])):
    err=abs(v-w);maxerr=max(maxerr,err);checks+=1;assert err<1e-9
   ft=''.join(m.tokens[i]for i in g['free_ids']).replace('▁',' ').strip();hazard=ft in paths and not complete_in_window(spans,frames,a,b,ft)
   for arm,tab in top.items():
    vals={q:v[arm]for q,v in resc.items()}
    for q,v in vals.items():
     den=max([g['empty']]+[z for w,z in vals.items()if w!=q]+([g['free_mass']]if g['free_ids']and ft!=q else []));s=v-den
     prev=tab.get(q)
     if prev is None or s>prev['score']:tab[q]=dict(score=s,window=[a,b])
   out.append(dict(window=[a,b],all_mass=all_mass,aggregated=resc,free_text=ft,fragment_hazard=hazard))
  rows.append(dict(key=r['key'],kind=r['kind'],body=r['body'],family=r['family'],root=r['root'],source=r['source'],condition=r['condition'],carrier=r['carrier'],body_interval=r['body_interval'],top=top,greedy=r['greedy'],windows=out,free=r['free']))
  if len(rows)%4==0:print(split,len(rows),'joiner',calls,'dp',dp,'parity',maxerr,'seconds',round(time.monotonic()-t0,1),flush=True)
 (P/(split+'-receipt.json')).write_text(json.dumps(dict(split=split,base_receipt_sha=sha(V/(split+'-receipt.json')),base_encoded_sha=D['encoded_sha'],protocol_sha=sha(P/'protocol.json'),token_sha=sha(R/'v1320_grounded/assets/tdt/tokens.txt'),paths={q:[list(p)for p in v]for q,v in paths.items()},rows=rows,joiner_calls=calls,exact_paths=dp,parity_checks=checks,parity_maxerr=maxerr),indent=2,allow_nan=False)+'\n')
 print(split,'complete',len(rows),calls,dp,checks,maxerr,flush=True)
if __name__=='__main__':main(sys.argv[1])
