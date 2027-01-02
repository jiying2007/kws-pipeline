"""Research-only continuous causal callback evaluation with guarded nominal absence calibration.
All logits are causal. Wider release schedule fixed before reading held scores."""
import sys,time,json,collections,numpy as np,torch
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1373_factorial';sys.path[:0]=[str(B),str(R/'v1374_ctc')]
from train_margin import load_init,J,sha,H,extract,ids
from admit_context import ref
from fast_mass import score_windows
from occurrence import release_bank,label_windows
from proposal import near_mask
ROOTS=('piper','kitten','flite');ARMS=('base','control','occurrence','timing')
def events(scores,th):
 """At each release, max score among armed queries; per-query rearm after 2 below 0.8 threshold.
 Never use oracle marks to select a callback."""
 armed={q:True for q in scores};below=collections.Counter();by=collections.defaultdict(list)
 for q,(w,z)in scores.items():
  for (s,L),a in zip(w,z):by[int(s+L)].append((float(a),q,int(s),int(L)))
 out=[]
 for e,rows in sorted(by.items()):
  eligible=[]
  for val,q,s,L in rows:
   if val<=.8*th[q]:below[q]+=1
   else:below[q]=0
   if below[q]>=2:armed[q]=True
   if armed[q] and val>th[q]:eligible.append((val/th[q],q,s,L,val))
  if eligible:
   _,q,s,L,val=max(eligible);out.append((q,s,e,val));armed[q]=False;below[q]=0
 return out
def metrics(ev,truth):
 matched=set();counts=collections.Counter();lat=[]
 for q,s,e,v in ev:
  a=[(j,x)for j,x in enumerate(truth)if x[0]==q and max(0,min(e,x[2])-max(s,x[1]))/(e-s+x[2]-x[1]-max(0,min(e,x[2])-max(s,x[1])))>=.5 and abs(e-x[2])<=8]
  free=[(j,x)for j,x in a if j not in matched]
  if free:
   j,x=min(free,key=lambda x:abs(e-x[1][2]));matched.add(j);counts['matched']+=1;lat.append((e*160-x[3])/16)
  elif a:counts['duplicate']+=1
  elif any(x[0]==q and min(e,x[2])>max(s,x[1]) for x in truth):counts['same_query_overlap_offtime']+=1
  elif any(x[0]!=q and min(e,x[2])>max(s,x[1]) for x in truth):counts['wrong_query_overlap']+=1
  else:counts['nominal_absent']+=1
 counts['callbacks']=len(ev);counts['intents']=len(truth)
 assert sum(counts[k]for k in ('matched','duplicate','same_query_overlap_offtime','wrong_query_overlap','nominal_absent'))==len(ev)
 return dict(counts),lat
def main():
 torch.set_num_threads(2);torch.set_num_interop_threads(1);sel=J(P/'selection.json');D={};A={}
 for rt in ROOTS:
  d=J(P/rt/'check-manifest.json');f=P/rt/'check-audio.npz';assert sha(f)==d['audio_sha'];z=np.load(f)
  for r in d['rows']:
   k=(rt,r['pcm_key']);y=z[r['pcm_key']];assert H(y)==r['pcm_sha'];A[k]=y;D[k]=r
 streams=[];cells=0;t=time.monotonic()
 for arm in ARMS:
  m,mu,sd,_=load_init();m=m.trunk.eval();f=B/'sequence_ax-model.pt'if arm=='base'else P/(arm+'-model.pt');assert sha(f)==J(f.with_name(f.name.replace('-model.pt','-fit.json')))['sha'];m.load_state_dict(torch.load(f,weights_only=True))
  for sp in ('CAL','LOCKED'):
   bank=sorted({ids(q)for r in sel['families']if r['split']=='LOCKED' and r['intent']for q in r['phones']})
   for rt in ROOTS:
    for co in ('clean','white5'):
     for panel in ('familiar','novel'):
      keys=[k for k,r in D.items()if(r['root'],r['split'],r['condition'],r['panel'])==(rt,sp,co,panel)];rng=np.random.default_rng(1376);keys=[keys[i]for i in rng.permutation(len(keys))]
      wav=[];off=0;truth=[];path=[];expected=set();unknown=0
      for k in keys:
       r=D[k];y=A[k];pre,q,post=ref(r)
       if sp=='LOCKED' and r['intent']:
        expected.add((len(path)+len(pre),q))
        if r['span']is None:unknown+=1
        else:truth.append((q,(off+r['span'][0]+r['mark_offset']+640)/160-1,(off+r['span'][1]+r['mark_offset']+640)/160-1,off+r['span'][1]+r['mark_offset']))
       path.extend(pre+q+post);pad=(-len(y))%160;wav.append(np.pad(y,(0,pad)));off+=len(y)+pad
      found={(i,q)for q in bank for i in range(len(path)-len(q)+1)if tuple(path[i:i+len(q)])==q};accidental=len(found-expected);colliding={q for _,q in found-expected}
      with torch.no_grad():p=torch.softmax(m(torch.tensor((extract(np.concatenate(wav))-mu)/sd)[None]),-1)[0].numpy().astype(float)
      p/=p.sum(1,keepdims=True);scores={};strict={};alloff=[]
      for q in bank:
       w=release_bank(len(p),len(q));z=score_windows(p,q,w)[:,1];cells+=len(w);scores[q]=(w,z)
       absent=np.ones(len(w),bool);near=np.zeros(len(w),bool)
       for u,lo,hi,_ in truth:
        if q==u:
         _,dis,n=label_windows(w,lo,hi,4);absent&=dis;near|=n
       strict[q]=float(z[absent].max())if absent.any() and q not in colliding else None;alloff.append(float(z[~near].max())if (~near).any()else None)
      streams.append(dict(arm=arm,split=sp,root=rt,condition=co,panel=panel,seconds=off/16000,truth=truth,unknown=unknown,accidental=accidental,scores=scores,strict=strict,alloff=max(x for x in alloff if x is not None)))
  print(arm,len(streams),cells,time.monotonic()-t,flush=True)
 output=[];ag={}
 for arm in ARMS:
  cal=[s for s in streams if s['arm']==arm and s['split']=='CAL' and not s['unknown']]
  qs=sorted(cal[0]['scores']);per={q:max(s['strict'][q]for s in cal if s['strict'][q] is not None)for q in qs};assert all(v>0 for v in per.values())
  global_th=max(per.values())
  for mode,th in [('global_same_bank',{q:global_th for q in qs}),('per_query',per)]:
   for s in streams:
    if s['arm']!=arm:continue
    e=events(s['scores'],th);c,l=metrics(e,s['truth']);r={k:v for k,v in s.items()if k not in ('scores','truth','strict')};r.update(mode=mode,threshold_min=min(th.values()),threshold_max=max(th.values()),counts=c,latency_ms=l);output.append(r)
   for sp in ('CAL','LOCKED'):
    for co in ('clean','white5'):
     a=[r for r in output if (r['arm'],r['mode'],r['split'],r['condition'])==(arm,mode,sp,co)];ct=collections.Counter();L=[]
     for r in a:ct.update(r['counts']);L.extend(r['latency_ms'])
     ag['|'.join((arm,mode,sp,co))]=dict(counts=dict(ct),seconds=sum(r['seconds']for r in a),accidental=sum(r['accidental']for r in a),threshold_min=min(th.values()),threshold_max=max(th.values()),latency_p95_ms=float(np.percentile(L,95))if L else None)
 (P/'fixed-bank-aggregate.json').write_text(json.dumps(dict(scope='same predeclared LOCKED query bank on independent CAL negative-only audio. Per query nominal path collisions excluded from calibration; no target audio/positive LOCKED fit. Proxy synthetic event counts',cells=cells,forwards=len(streams),groups=ag,seconds=time.monotonic()-t),indent=2)+'\n')
 (P/'private-fixed-bank.json').write_text(json.dumps(output,separators=(',',':'))+'\n')
if __name__=='__main__':main()
