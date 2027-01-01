"""Independent whole-sentence CAL/LOCKED, stratified query novelty.
Exact frozen CAL zero-error threshold, no held tuning; unsupported timing remains missed."""
import sys,json,collections
from pathlib import Path
import numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from cache import load_encoder,sha,H
from runtime import score,features,callbacks,match
from head import Head
from train import ids
J=lambda p:json.loads(p.read_text());ARMS=('endpoint','grid')
def main():
 split=sys.argv[1]
 if split not in ('CAL','LOCKED'):raise ValueError('split')
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d=J(P/'manifest.json');a=P/'audio.npz';sel=J(P/'selection.json')
 if sha(a)!=d['audio_sha']:raise ValueError('archive')
 Z=np.load(a);t=J(P/'hidden-receipt.json');enc,mu,sd,esh=load_encoder('baseline');states={};fits={}
 for arm in ARMS:
  f=P/(arm+'-head.pt');fit=J(P/(arm+'-fit.json'))
  if fit['head_sha']!=sha(f)or fit['encoder_sha']!=esh or fit['hidden_sha']!=sha(P/'hidden-receipt.json')or fit['manifest_sha']!=sha(P/'manifest.json'):raise ValueError('identity')
  h=Head().eval();h.load_state_dict(torch.load(f,weights_only=True));states[arm]=(h,enc,mu,sd,np.array(t['mean'],np.float32),np.array(t['std'],np.float32));fits[arm]=sha(P/(arm+'-fit.json'))
 ks=[];Q=[]
 for i,p in enumerate(sel['held'][split]):
  if p['intent']:ks.extend([2*i,2*i+1]);Q.extend(ids(q)for q in p['phones'])
 if split=='LOCKED':
  cal=J(P/'calibration.json')
  if cal['fits']!=fits or cal['manifest_sha']!=sha(P/'manifest.json')or cal['evaluator_sha']!=sha(Path(__file__)):raise ValueError('freeze')
 streams={};paired={a:collections.defaultdict(collections.Counter)for a in ARMS};pairrec=[]
 for root in ('piper','kitten'):
  for cond in ('clean','white5'):
   rr=[r for r in d['rows']if r['split']==split and r['root']==root and r['condition']==cond];rng=np.random.default_rng(135001 if split=='CAL'else 135002);rr=[rr[i]for i in rng.permutation(len(rr))];parts=[];intent=[];targets=[];off=0;negsec=0.;unknown=0;D=collections.defaultdict(dict)
   for r in rr:
    y=Z[r['key']]
    if H(y)!=r['pcm_sha']:raise ValueError('PCM')
    D[r['pair']][r['role']]=(r,y);k=2*r['family']+r['role'];s=r['span']
    if k in ks:
     # Unknown timing is never silently omitted from total. It cannot qualify as matched.
     if s is None:unknown+=1
     else:intent.append((k,s[0]+off,s[1]+off));targets.append((k,s[0]+off,s[1]+off,r['stratum']))
    else:negsec+=(len(y)+1600)/16000
    parts.extend([y,np.zeros(1600,np.int16)]);off+=len(y)+1600
   y=np.concatenate(parts);group=root+'|'+cond;streams[group]=dict(intents=intent,targets=targets,unknown=unknown,seconds=len(y)/16000,negative_seconds=negsec,pcm_sha=H(y),arms={})
   for arm,state in states.items():
    h=features(state,y);ends=np.arange(8,len(h)+1,4);p=score(state,h,ends,Q);streams[group]['arms'][arm]=(p,ends);print(split,group,arm,p.shape,flush=True)
    for pair,z in D.items():
     r=z[0][0];q=[ids(v)for v in r['qs']];e=r['common_end'];vals=[]
     for role in (0,1):
      h=features(state,z[role][1]);vals.append(score(state,h,[min(e,len(h))],q)[0].tolist())
     x=vals[0][0]-vals[0][1];yy=vals[1][0]-vals[1][1];k=group+'|'+r['stratum'];g=paired[arm][k];g['pairs']+=1;g['direction']+=int(x>yy);g['both']+=int(x>0>yy);g['absolute_both']+=int(vals[0][0]>0>=vals[0][1] and vals[1][1]>0>=vals[1][0]);pairrec.append(dict(arm=arm,pair=pair,group=k,logits=vals))
 def total(a,th):
  c=collections.Counter()
  for v in streams.values():
   p,e=v['arms'][a];z=match(callbacks(p,e,ks,th),v['intents']);z['intents']+=v['unknown'];c.update(z)
  return c
 if split=='CAL':
  thresholds={};audit={}
  for arm in ARMS:
   grid=np.arange(-12,12.0001,.25).tolist()+[float(max(v['arms'][arm][0].max()for v in streams.values())+1)]
   rows=[dict(threshold=th,**dict(total(arm,th)))for th in grid];best=max((r for r in rows if r['false']==0),key=lambda r:(r['matched'],r['threshold']));thresholds[arm]=best['threshold'];audit[arm]=dict(chosen=best,grid=rows)
  cal=dict(fits=fits,manifest_sha=sha(P/'manifest.json'),evaluator_sha=sha(Path(__file__)),thresholds=thresholds,audit=audit)
  (P/'calibration.json').write_text(json.dumps(cal,indent=2)+'\n')
 out={};rec=[];margins={}
 for arm in ARMS:
  out[arm]={};margins[arm]={}
  for group,v in streams.items():
   p,e=v['arms'][arm];ev=callbacks(p,e,ks,cal['thresholds'][arm]);ct=match(ev,v['intents']);ct['intents']+=v['unknown'];out[arm][group]=dict(seconds=v['seconds'],negative_seconds=v['negative_seconds'],unknown_timing=v['unknown'],threshold=cal['thresholds'][arm],**ct);rec.append(dict(arm=arm,group=group,pcm_sha=v['pcm_sha'],intents=v['intents'],events=ev))
   ts=e*160;mask=np.ones(len(e),bool);vals=collections.defaultdict(list)
   for k,s,f,stratum in v['targets']:
    q=ks.index(k);valid=(ts>=f)&(ts<=f+8000);mask&=~((ts>=s)&(ts<=f+8000))
    if valid.any():vals[stratum].append(float(p[valid,q].max()))
   neg=p[mask].max(1);margins[arm][group]=dict(negative_windows=len(neg),negative_max=float(neg.max()),negative_p95=float(np.quantile(neg,.95)),positive_peak_median={k:float(np.median(z))for k,z in vals.items()},positive_windows={k:len(z)for k,z in vals.items()})
 prefix=split.lower();(P/(prefix+'-aggregate.json')).write_text(json.dumps(dict(scope='Short independent intact synthetic streams, nominal times not phone truth, no natural FAR',arms=out,paired=paired,grid_margins=margins,calibration_sha=sha(P/'calibration.json')),indent=2)+'\n');(P/(prefix+'-receipt.json')).write_text(json.dumps(dict(events=rec,pairs=pairrec),separators=(',',':'))+'\n')
if __name__=='__main__':main()
