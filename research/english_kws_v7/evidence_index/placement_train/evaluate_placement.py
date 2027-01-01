"""CAL-only freeze, then independent whole-sentence LOCKED panel.
Physical endpoint results on splice separate from primary intact continuous streams."""
import sys,json,collections
from pathlib import Path
import numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;D=R/'v1348_owned_body'
sys.path.insert(0,str(R/'v1347_reciprocal'))
from cache import load_encoder,sha,H
from runtime import score,features,callbacks,match
from head import Head
from train import ids
J=lambda p:json.loads(p.read_text());ARMS=('intact','splice','mixed')
def main():
 split=sys.argv[1]
 if split not in ('CAL','LOCKED'):raise ValueError('split')
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 d=J(D/'manifest.json');a=D/'audio.npz'
 if sha(a)!=d['audio_sha']:raise ValueError('archive')
 Z=np.load(a);t=J(P/'features-receipt.json');enc,mu,sd,esh=load_encoder('baseline')
 states={};fitsha={}
 for arm in ARMS:
  fit=J(P/(arm+'-fit.json'));f=P/(arm+'-head.pt')
  if sha(f)!=fit['head_sha']or esh!=fit['encoder_sha']or fit['manifest_sha']!=sha(D/'manifest.json')or fit['features_sha']!=sha(P/'features-receipt.json'):raise ValueError('identity')
  h=Head().eval();h.load_state_dict(torch.load(f,weights_only=True));states[arm]=(h,enc,mu,sd,np.array(t['mean'],np.float32),np.array(t['std'],np.float32));fitsha[arm]=sha(P/(arm+'-fit.json'))
 ks=list(range(6));Q=[ids(v.split())for f in d['families'][split][:3] for v in f[2:]]
 if split=='LOCKED':
  cal=J(P/'calibration.json')
  if cal['fit_sha']!=fitsha or cal['manifest_sha']!=sha(D/'manifest.json') or cal['evaluator_sha']!=sha(Path(__file__)):raise ValueError('calibration freeze')
 groups=collections.defaultdict(dict)
 for r in d['rows']:
  if r['split']==split and r['mode']=='intact':groups[r['pair']][r['role']]=r
 pcm={};rows=[]
 for pair,rg in groups.items():
  x=[]
  for role in (0,1):
   r=rg[role];y=Z[r['key']]
   if H(y)!=r['pcm_sha']:raise ValueError('PCM')
   x.append(y.astype(float))
  n=np.random.default_rng(np.random.SeedSequence([134900,pair])).normal(size=len(x[0]));n*=np.sqrt(np.mean(np.stack(x)**2)/10**.5/np.mean(n*n));gain=min(1.,32100/max(np.max(abs(y+u))for y in x for u in (0,n)))
  for cond,u in [('clean',0),('white5',n)]:
   for role,y in enumerate(x):
    r=rg[role];k=pair,cond,role;pcm[k]=np.rint((y+u)*gain).astype(np.int16);rows.append(dict(r,k=k,cond=cond))
 streams={};paired={a:collections.defaultdict(collections.Counter)for a in ARMS};pair_receipts=[]
 for root in ('piper','kitten'):
  for cond in ('clean','white5'):
   group=root+'|'+cond;rr=[r for r in rows if r['root']==root and r['cond']==cond]
   rng=np.random.default_rng(134901 if split=='CAL'else 134902);rr=[rr[i]for i in rng.permutation(len(rr))];parts=[];intent=[];off=0;negsec=0
   for r in rr:
    x=pcm[r['k']];i=2*r['family']+r['role'];s,e=r['span']
    if i in ks:intent.append((i,s+off,e+off))
    else:negsec+=(len(x)+1600)/16000
    parts.extend([x,np.zeros(1600,np.int16)]);off+=len(x)+1600
   y=np.concatenate(parts);streams[group]=dict(pcm_sha=H(y),intents=intent,seconds=len(y)/16000,negative_seconds=negsec,arms={})
   for arm,state in states.items():
    h=features(state,y);ends=np.arange(8,len(h)+1,4);p=score(state,h,ends,Q);streams[group]['arms'][arm]=(p,ends);print(split,group,arm,p.shape,flush=True)
    for pair,rg in groups.items():
     if rg[0]['root']!=root:continue
     r=rg[0];qs=[ids(q)for q in r['qs']];e=int(np.ceil(max(rg[i]['span'][1]for i in (0,1))/160));vv=[]
     for role in (0,1):
      h=features(state,pcm[pair,cond,role]);vv.append(score(state,h,[min(len(h),e)],qs)[0].tolist())
     x=vv[0][0]-vv[0][1];y0=vv[1][0]-vv[1][1];g=paired[arm][group];g['pairs']+=1;g['both_correct']+=int(x>0>y0);g['direction']+=int(x>y0);g['absolute_both_correct']+=int(vv[0][0]>0>=vv[0][1] and vv[1][1]>0>=vv[1][0]);pair_receipts.append(dict(arm=arm,pair=pair,group=group,logits=vv,end=e))
 if split=='CAL':
  th={};audit={}
  for arm in ARMS:
   grid=np.arange(-12,12.0001,.25).tolist()+[float(max(v['arms'][arm][0].max()for v in streams.values())+1)]
   cand=[]
   for x in grid:
    c=collections.Counter()
    for v in streams.values():
     p,e=v['arms'][arm];c.update(match(callbacks(p,e,ks,x),v['intents']))
    cand.append(dict(threshold=x,**c))
   best=max((x for x in cand if x['false']==0),key=lambda x:(x['matched'],x['threshold']));th[arm]=best['threshold'];audit[arm]=dict(chosen=best,grid=cand)
  cal=dict(fit_sha=fitsha,manifest_sha=sha(D/'manifest.json'),evaluator_sha=sha(Path(__file__)),thresholds=th,audit=audit,scope='synthetic CAL max recall under zero errors; highest threshold tie, not V3 FAR')
  (P/'calibration.json').write_text(json.dumps(cal,indent=2)+'\n')
 out={};rec=[]
 for a in ARMS:
  out[a]={}
  for k,v in streams.items():
   p,e=v['arms'][a];events=callbacks(p,e,ks,cal['thresholds'][a]);c=match(events,v['intents']);out[a][k]=dict(seconds=v['seconds'],negative_seconds=v['negative_seconds'],threshold=cal['thresholds'][a],**c);rec.append(dict(arm=a,group=k,pcm_sha=v['pcm_sha'],intents=v['intents'],events=events))
 prefix=split.lower()
 (P/(prefix+'-aggregate.json')).write_text(json.dumps(dict(scope='Intact independent synthetic sentences, nominal boundaries are not phoneme truth, no natural FAR',arms=out,paired=paired,calibration_sha=sha(P/'calibration.json')),indent=2)+'\n');(P/(prefix+'-receipt.json')).write_text(json.dumps(dict(events=rec,pairs=pair_receipts),separators=(',',':'))+'\n')
if __name__=='__main__':main()
