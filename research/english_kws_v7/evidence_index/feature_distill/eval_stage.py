"""Fresh ordinary-word board, all 12 queries, fixed gates. Continuous warm replay."""
import sys,json,time,collections,math
from pathlib import Path
import numpy as np,torch
from local_model import PHONES,Local
from piper_marks import targets
from train import sha,H
P=Path(__file__).resolve().parent;R=P.parent
sys.path.append(str(R/'v1341_feasible_path'));sys.path.append(str(R/'v1338_ordered_evidence'));sys.path.append(str(R/'v1337_joint_word'))
from feasible import batch_gates
from ordered import position_odds
from features import extract
J=lambda x:json.loads(x.read_text())
def strongest(lp,q):
 a=[]
 for i in q:
  x=lp.copy();x[:,i]=-np.inf;a.append(lp[:,i]-x.max(1))
 return np.asarray(a)
def pool_scan(logp,q,ends):
 # Exact uniform log-mean-exp over ordered slots; same placement prior as training.
 odds=position_odds(logp,q);idx=ends[:,None]-48+np.arange(48)[None,:]
 A=odds[:,np.clip(idx,0,len(logp)-1)];A=np.where(idx[None,:,:]>=0,A,-np.inf)
 d=A[0]
 for row in A[1:]:
  d=row+np.concatenate([np.full((len(ends),1),-np.inf),np.logaddexp.accumulate(d,axis=1)[:,:-1]],axis=1)
 z=np.logaddexp.reduce(d,axis=1)
 norm=np.array([math.log(math.comb(min(48,int(e)),len(q)))if e>=len(q)else np.inf for e in ends])
 return (z-norm)/len(q)>0
def scan(prob,Q):
 lp=np.log(np.maximum(prob,1e-30));ends=np.arange(8,len(prob)+1,4);events=[]
 for fn in (position_odds,strongest):
  held=np.stack([batch_gates(fn(lp,q),ends)[1]for q in Q],1)
  rises=held&~np.concatenate([np.zeros_like(held[:1]),held[:-1]],axis=0)
  events.append([[int(q),int(ends[i])*160]for i,q in zip(*np.where(rises))])
 held=np.stack([pool_scan(lp,q,ends)for q in Q],1);rises=held&~np.concatenate([np.zeros_like(held[:1]),held[:-1]],axis=0);events.append([[int(q),int(ends[i])*160]for i,q in zip(*np.where(rises))])
 return events

def match(events,intents):
 for a,b in zip(intents,intents[1:]):
  if a[2]+8000>=b[2]:raise ValueError('ambiguous intent windows')
 matched=set();c=collections.Counter()
 for q,t in events:
  x=[i for i,(k,s,e)in enumerate(intents)if q==k and e<=t<=e+8000]
  if x:
   if x[0]in matched:c['duplicate']+=1
   else:matched.add(x[0])
  elif any(k==q and s<=t<e for k,s,e in intents):c['early']+=1
  elif any(k^1==q and s<=t<=e+8000 for k,s,e in intents):c['sibling']+=1
  else:c['other_false']+=1
 c['matched']=len(matched);c['intents']=len(intents);c['callbacks']=len(events);return c
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 d=J(P/'manifest.json');f={'arms':{k:J(P/(k+'-fit.json'))for k in ('baseline','point','relation')}};fp=P/'features.npz';ap=P/'check-audio.npz'
 if sha(fp)!=d['feature_sha'] or sha(ap)!=d['check_audio_sha']:raise ValueError('archive')
 X=np.load(fp);A=np.load(ap);rows=[r for r in d['rows']if r['split']=='CHECK'];Q=[]
 for a,b,p,s,*_ in d['families']:Q.extend([[PHONES.index(v.rstrip('012'))for v in x.split()]for x in (p,p+' '+s)])
 prior=R/'v1344_interval_train';f['arms']['V1344_joint']=dict(J(prior/'fit.json')['arms']['joint'],path=str(prior/'joint-model.pt'),width=48)
 old=R/'v1340_crossroot_local';f['arms']['V1340_mixed']=dict(J(old/'fit.json')['arms']['mixed'],path=str(old/'mixed-model.pt'),width=48)
 result={};receipt=[]
 for arm,t in f['arms'].items():
  m=Local(t.get('width',64)).eval();mp=Path(t['path'])if 'path'in t else P/(arm+'-model.pt')
  if sha(mp)!=t['sha']:raise ValueError('model')
  m.load_state_dict(torch.load(mp,weights_only=True));mu=np.array(t['mean'],np.float32);sd=np.array(t['std'],np.float32)
  groups={};warms={};maxerr=0.;npre=0
  with torch.no_grad():
   for i,r in enumerate(rows):
    key=r['key'];x=X[key];a=A[key]
    if H(x)!=r['feature_sha'] or H(a)!=r['pcm_sha']:raise ValueError('row')
    u=torch.tensor((x-mu)/sd)[None];z=m(u)[0];p=z.softmax(-1).numpy();s,e=r['body_span'];q=2*r['family']+r['role'];ev=scan(p,Q);group=r['root']+'|'+r['condition'];g=groups.setdefault(group,dict(mark=collections.Counter(),absolute=collections.Counter(),relative=collections.Counter(),pool=collections.Counter()))
    y=targets(r['marks'],r['unknown'],len(p),0);valid=(y.sum(1)>0)&(y[:,39]==0);clock=(np.arange(len(p))+1)*160-640;body=(clock>=s)&(clock<e);ok=(y.argmax(1)==p.argmax(1))&valid
    g['mark'].update(dict(total=int(valid.sum()),correct=int(ok.sum()),body_total=int((body&valid).sum()),body_correct=int((body&ok).sum()),body_other=int((body&(y[:,39]>0)).sum())))
    for label,ee in zip(('absolute','relative','pool'),ev):g[label].update(match(ee,[(q,s,e)]))
    receipt.append(dict(arm=arm,key=key,events=ev))
    if i%12==0:
     cut=len(p)//2;maxerr=max(maxerr,float((m(u[:,:cut])[0]-z[:cut]).abs().max()));npre+=1
   for root in ('piper','kitten'):
    for cond in ('clean','white5'):
     rs=[r for r in rows if r['root']==root and r['condition']==cond];rng=np.random.default_rng(1342001);rs=[rs[i]for i in rng.permutation(len(rs))];parts=[];intent=[];off=0
     for r in rs:
      a=A[r['key']];parts.extend([a,np.zeros(1600,np.int16)]);s,e=r['body_span'];intent.append((2*r['family']+r['role'],s+off,e+off));off+=len(a)+1600
     audio=np.concatenate(parts);x=extract(audio);p=m(torch.tensor((x-mu)/sd)[None])[0].softmax(-1).numpy();ev=scan(p,Q);g=root+'|'+cond;warms[g]=dict(seconds=len(audio)/16000,absolute=match(ev[0],intent),relative=match(ev[1],intent),pool=match(ev[2],intent));receipt.append(dict(arm=arm,group=g,pcm_sha=H(audio),intents=intent,events=ev))
   samples=[];u=torch.zeros((1,100,40))
   for _ in range(80):
    st=time.perf_counter();m(u);samples.append(1000*(time.perf_counter()-st))
   result[arm]=dict(groups=groups,warm=warms,prefix_count=npre,prefix_max_abs=maxerr,host_network_ms_per_second_median=float(np.median(samples)),model_sha=t['sha'])
   print(arm,json.dumps(result[arm]),flush=True)
 (P/'aggregate.json').write_text(json.dumps(dict(arms=result,scope='new synthetic ordinary words, fixed queries, not independent new generator root or natural FAR; actual warm streams'),indent=2)+'\n');(P/'receipt.json').write_text(json.dumps(receipt,separators=(',',':'))+'\n')
if __name__=='__main__':main()
