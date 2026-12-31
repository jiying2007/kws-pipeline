"""Actual continuous check-stream replay, greedy exact phone-query events; no tuned threshold."""
import json,hashlib,collections,time
from pathlib import Path
import numpy as np,torch
from student import features,Model,collapse,sequence_matches
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
torch.set_num_threads(2)
D=J(P/'board.json');Z=np.load(P/'audio.npz');assert sha(P/'audio.npz')==D['archive_sha'];S=J(P/'blank-weighted-receipt.json');vocab=S['vocab'];idx={p:i for i,p in enumerate(vocab)}
F=J(P/'design.json')['families'];queries={(p['family'],i):[idx[q.rstrip('012')]for q in r]for p in F for i,r in enumerate(p['phones'])}
streams=[]
for root in ('kitten','piper'):
 for cond in ('clean','5dB'):
  rr=[r for r in D['rows']if r['root']==root and r['condition']==cond];assert len(rr)==32
  rng=np.random.default_rng(1321);rr=[rr[i]for i in rng.permutation(len(rr))]
  audio=[];events=[];offset=0
  for r in rr:
   x=Z[r['key']];assert H(x)==r['pcm_sha'];audio.append(x);events.append(dict(query=[r['family'],r['role']],start=offset+r['body_interval'][0],end=offset+r['body_interval'][1],key=r['key']));audio.append(np.zeros(3200,np.int16));offset+=len(x)+3200
  wave=np.concatenate(audio);f,t=features(wave);streams.append(dict(root=root,condition=cond,wave=wave,f=f,t=t,truth=events,wave_sha=H(wave)))
out={}
for arm,receipt in S['results'].items():
 p=P/(arm+'-model.pt');assert sha(p)==receipt['model_sha'];a=torch.load(p,weights_only=False);assert a['vocab']==vocab;m=Model(len(vocab));m.load_state_dict(a['state'],strict=True);m.eval();rows=[];allpost={}
 with torch.inference_mode():
  for st in streams:
   x=torch.tensor(((st['f']-a['mu'])/a['sd'])[None]);tt=time.monotonic();l=m(x).log_softmax(-1)[0].numpy();runtime=time.monotonic()-tt;t=st['t'];p=collapse(l.argmax(1));allpost[st['root']+'|'+st['condition']]=l
   events=[]
   for q,path in queries.items():
    for i in sequence_matches(p,path):events.append((int(t[i]),q))
   events.sort();used=set();hits=[];false=[];early=[]
   for release,q in events:
    matches=[(i,r)for i,r in enumerate(st['truth'])if tuple(r['query'])==q and i not in used and 0<=release-r['end']<=8000]
    if matches:
     i,r=min(matches,key=lambda a:release-a[1]['end']);used.add(i);hits.append(dict(key=r['key'],latency_ms=(release-r['end'])/16,release=release,query=q))
    else:
     false.append(dict(release=release,query=q))
     if any(tuple(r['query'])==q and r['start']<=release<r['end']for r in st['truth']):early.append((release,q))
   rows.append(dict(root=st['root'],condition=st['condition'],samples=len(st['wave']),wave_sha=st['wave_sha'],n_truth=len(st['truth']),hits=hits,false=false,early=early,host_nn_ms=runtime*1000,posterior_sha=H(l),frames=len(l),blank_rate=float(np.mean(l.argmax(1)==0)),query_count=len(queries)))
   print(arm,st['root'],st['condition'],len(hits),len(false),flush=True)
 np.savez_compressed(P/(arm+'-continuous-post.npz'),**allpost);out[arm]=rows
np.savez_compressed(P/'blank-weighted-continuous-pcm.npz',**{st['root']+'|'+st['condition']:st['wave']for st in streams})
(P/'blank-weighted-continuous-receipt.json').write_text(json.dumps(dict(results=out,stream_truth=[{k:v for k,v in st.items()if k not in ('wave','f','t')}for st in streams],scope='Four actual continuous synthetic streams, all eight query paths scored on free greedy output; no threshold/rearm fitting; one-to-one actual event matches after nominal body end within 500ms. Short synthetic exposure is not product FAR; early detections marked separately and count false under this diagnostic. True body markers not inference inputs.'),indent=2)+'\n')
