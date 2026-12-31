"""Frozen CTC factor swap at identical sample indices; not a deployable front end."""
import collections,hashlib,json,sys
from pathlib import Path
import numpy as np,torch
from scipy.special import logsumexp
P=Path(__file__).resolve().parent;R=P.parent;C=R/'v1324_context'
sys.path.insert(0,str(R/'v1321_sequence'))
from student import collapse,sequence_matches
J=lambda p:json.loads(p.read_text())
H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def normalize(l):
 a=l.astype(np.float64)
 return a-logsumexp(a,axis=1,keepdims=True)
def split(l):
 a=normalize(l);m=logsumexp(a[:,1:],axis=1,keepdims=True)
 return np.concatenate([a[:,:1],m],axis=1),a[:,1:]-m
def join(m,c):
 return np.concatenate([m[:,:1],m[:,1:]+c],axis=1)
def factors(a,b):
 m,c=split(a);n,d=split(b)
 k=(np.exp(m)*(m-n)).sum(1);q=np.exp(m[:,1])*(np.exp(c)*(c-d)).sum(1)
 direct=(np.exp(normalize(a))*(normalize(a)-normalize(b))).sum(1)
 if not np.allclose(k+q,direct,atol=1e-10,rtol=1e-9):raise ValueError('factor decomposition')
 return k,q,np.exp(m[:,1])
def spikes(a):
 m=np.exp(split(a)[0][:,1]);ix=np.flatnonzero(m>=.5)
 groups=np.split(ix,np.flatnonzero(np.diff(ix)>1)+1)
 return [(int(g[np.argmax(m[g])]), int(np.argmax(a[g[np.argmax(m[g])],1:])+1))for g in groups if len(g)]
def spike_stats(a,b,lo,hi):
 keep=lambda z:[(i,t)for i,t in spikes(z) if lo<=200+320*i<hi]
 x,y=keep(a),keep(b);out=dict(clean_spikes=len(x),noisy_spikes=len(y),nearest=[],nearest_same=[])
 for i,t in x:
  if y:out['nearest'].append(min(abs(i-j)for j,u in y)*20)
  same=[abs(i-j)for j,u in y if u==t]
  if same:out['nearest_same'].append(min(same)*20)
 return out
def evaluate(logp,r,body,foil,queries,expected,alt):
 pp=collapse(logp.argmax(1)); own=sequence_matches(pp,body); wrong=sequence_matches(pp,foil)
 center=200+320*np.arange(len(logp));lo,hi=r['body_interval'];loc=collapse(logp[(center>=lo-1280)&(center<hi+1280)].argmax(1));lv=[i for i,_ in loc]
 l=torch.from_numpy(logp)[:,None];loss=lambda q:float(torch.nn.functional.ctc_loss(l,torch.tensor(q),torch.tensor([len(l)]),torch.tensor([len(q)]),blank=0,reduction='sum'))
 # Exclude queries actually specified in nominal transcript, not a continuous-event truth label.
 absent=[q for q in queries if not any(tuple(expected[i:i+len(q)])==q for i in range(len(expected)-len(q)+1))]
 return dict(unique=len(own)==1 and not wrong,foil=bool(wrong),foreign=sum(len(sequence_matches(pp,list(q)))for q in absent),onset=body[0] in lv,tail=bool(sequence_matches(loc,body[1:])),relative=loss(expected)<loss(alt))
def aggregate(rows):
 g=collections.defaultdict(list)
 for r in rows:g[r['pair']].append(r)
 if any(len(v)!=2 or {r['role']for r in v}!={0,1}for v in g.values()):raise ValueError('pair denominator')
 return dict(n=len(rows),pairs=len(g),**{f:sum(r[f]for r in rows)for f in ('unique','foil','foreign','onset','tail','relative')},complete=sum(all(r['unique']for r in v)for v in g.values()),relative_pairs=sum(all(r['relative']for r in v)for v in g.values()))
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 rec=J(C/'receipt.json')['results'];bd=J(C/'board.json');D=J(C/'design.json');fam={r['family']:r for r in D['families']}
 z=np.load(C/'audio.npz');fr=J(C/'feature-receipt.json')
 if sha(C/'audio.npz')!=bd['archive_sha']:raise ValueError('audio hash')
 frames={r['key']:r for r in fr['rows']}
 vocab=torch.load(C/'w2v_hidden12-frozen-model.pt',weights_only=False)['vocab'];idx={a:i for i,a in enumerate(vocab)};path=lambda q:[idx[x.rstrip('012')]for x in q]
 queries={tuple(path(q))for f in D['families']if f['split']=='held'for q in f['phones']}
 group=collections.defaultdict(dict)
 for r in bd['rows']:group[r['pair'],r['role']][r['condition']]=r
 if len(group)!=128 or any(set(g)!= {'clean','5dB'}for g in group.values()):raise ValueError('pair board')
 out={};receipt={};spikeall={};kl={};eligible={}
 for arm in ('w2v_hidden12-frozen','w2v_hidden12-full','w2v_hidden12-full_kd'):
  model=C/(arm+'-model.pt')
  if sha(model)!=rec[arm]['model_sha']:raise ValueError('model hash')
  pp=np.load(C/(arm+'-post.npz'));lookup={v['key']:v for s in ('onset','full','control','held')for v in rec[arm]['rows'][s]};rows=[];srows=[]
  for pair,rr in group.items():
   clean,noisy=rr['clean'],rr['5dB'];ac,an=(z[r['key']]for r in (clean,noisy))
   if any(H(x)!=r['pcm_sha'] or H(x)!=frames[r['key']]['pcm_sha']for x,r in ((ac,clean),(an,noisy))):raise ValueError('pcm drift')
   if len(ac)!=len(an) or clean['gain']!=noisy['gain'] or clean['noise_sha']!=noisy['noise_sha'] or clean['body_interval']!=noisy['body_interval']:raise ValueError('physical grid drift')
   a,b=(pp[r['split']+':'+r['key']]for r in (clean,noisy))
   if any(H(x)!=lookup[r['key']]['post_sha'] or len(x)!=frames[r['key']]['frames'] for x,r in ((a,clean),(b,noisy))) or a.shape!=b.shape:raise ValueError('posterior drift')
   am,ai=split(a);bm,bi=split(b);arms={'no_swap':normalize(b),'mass':join(am,bi),'identity':join(bm,ai),'both':join(am,ai)}
   if not np.allclose(arms['both'],normalize(a),atol=1e-12,rtol=1e-12) or not np.array_equal(arms['both'].argmax(1),a.argmax(1)):raise ValueError('clean parity')
   body=path(clean['parts'][clean['body_index']]);foil=path(fam[clean['family']]['phones'][1-clean['role']]);expected=path(clean['phones']);parts=clean['parts'];alt=path(sum(parts[:clean['body_index']]+[fam[clean['family']]['phones'][1-clean['role']]]+parts[clean['body_index']+1:],[]))
   k,q,m=factors(a,b);sp=spike_stats(a,b,clean['body_interval'][0]-1280,clean['body_interval'][1]+1280)
   srows.append(dict(split=clean['split'],family=clean['family'],root=clean['root'],pair=clean['pair'],role=clean['role'],**sp,kl_mass=float(k.mean()),kl_identity=float(q.mean())))
   for name,p in arms.items():
    e=evaluate(p,clean,body,foil,queries,expected,alt)
    if name in ('no_swap','both'):
     old=lookup[(noisy if name=='no_swap'else clean)['key']]
     if any(e[k]!=old[k]for k in ('unique','relative')) or e['foil']!=bool(old['foil']) or e['onset']!=old['onset_present'] or e['tail']!=old['tail_present']:raise ValueError('record replay differential')
    rows.append(dict(arm=name,split=clean['split'],family=clean['family'],root=clean['root'],pair=clean['pair'],role=clean['role'],**e))
  out[arm]={}
  for name in ('no_swap','mass','identity','both'):
   ar=[r for r in rows if r['arm']==name];g=collections.defaultdict(list)
   for r in ar:
    g[r['split']].append(r);g[f"{r['split']}|family{r['family']}"].append(r);g[f"{r['split']}|{r['root']}"].append(r)
   out[arm][name]={k:aggregate(v)for k,v in g.items()}
  receipt[arm]=rows
  ids=lambda name:{(r['pair'],r['role'])for r in rows if r['arm']==name and r['split']=='held' and r['unique']}
  e=ids('both');eligible[arm]=dict(n=len(e),arms={name:dict(within=len(ids(name)&e),outside=len(ids(name)-e))for name in ('no_swap','mass','identity','both')})
  g=collections.defaultdict(list)
  for r in srows:g[r['split']].append(r);g[f"{r['split']}|family{r['family']}"].append(r)
  def ss(rs):
   x=sum([r['nearest']for r in rs],[]);y=sum([r['nearest_same']for r in rs],[])
   return dict(n=len(rs),clean_spikes=sum(r['clean_spikes']for r in rs),noisy_spikes=sum(r['noisy_spikes']for r in rs),nearest_n=len(x),nearest_median_ms=float(np.median(x))if x else None,nearest_same_n=len(y),nearest_same_median_ms=float(np.median(y))if y else None)
  spikeall[arm]={k:ss(v)for k,v in g.items()}
  # Recompute the old all-valid-frame retention decomposition.
  frozen=np.load(C/'w2v_hidden12-frozen-post.npz'); old=rec[arm]['rows']['base'];ks=[];qs=[];ms=[]
  for r in old:
   key='base:'+r['key'];a,b=frozen[key],pp[key]
   if H(b)!=r['post_sha']:raise ValueError('old posterior drift')
   k,q,m=factors(a,b);ks.extend(k);qs.extend(q);ms.extend(m)
  k,q,m=map(np.asarray,(ks,qs,ms));v=float(np.mean(k+q));ref=rec[arm]['old_train_forward_kl']
  if not np.isclose(v,ref,atol=1e-6):raise ValueError('old retention parity')
  kl[arm]=dict(frames=len(k),mass=float(k.mean()),weighted_identity=float(q.mean()),total=v,active_frames=int((m>=.5).sum()),active_mass=float(k[m>=.5].mean()),active_weighted_identity=float(q[m>=.5].mean()))
  print(arm,{ar:{k:(v['unique'],v['onset'],v['tail'],v['relative'],v['foreign'])for k,v in d.items()if k.startswith('held')}for ar,d in out[arm].items()},flush=True)
 result=dict(base='0441af4b0084504dd9ee797cb3f34199c0b3afc2',scope='Exposed matched sample-index offline posterior oracles, no teacher calls or fit; same physical samples do not imply synchronized spikes, nearest matches not one-to-one; 5dB joint unpadded utterance RMS. No physical event or V3 acceptance.',evaluations=sum(map(len,receipt.values())),arms=out,spikes=spikeall,old_train_kl=kl,clean_eligible=eligible)
 (P/'aggregate.json').write_text(json.dumps(result,indent=2)+'\n');(P/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
if __name__=='__main__':main()
