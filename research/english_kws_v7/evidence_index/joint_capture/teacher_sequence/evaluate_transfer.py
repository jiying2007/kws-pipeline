import json,hashlib,collections,sys
from pathlib import Path
import numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent/'v1321_sequence';T=P.parent/'v1320_grounded';sys.path.insert(0,str(R));from student import Model,features,collapse,sequence_matches
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest();torch.set_num_threads(2)
D=J(P/'board.json');Z=np.load(P/'audio.npz');assert sha(P/'audio.npz')==D['archive_sha'];orig=J(T/'board.json');lookup={r['key']:r for r in orig['rows']};F={r['family']:r for r in J(P/'design.json')['families']};S=J(R/'result.json')
out={};receipts={}
for arm in ('blank_prior','blank_weighted','blank_weighted_pair'):
 p=R/(arm+'-model.pt');assert sha(p)==S['students'][arm]['model_sha'];a=torch.load(p,weights_only=False);vocab=a['vocab'];idx={q:i for i,q in enumerate(vocab)};m=Model(len(vocab));m.load_state_dict(a['state'],strict=True);m.eval();rows=[];post={}
 with torch.inference_mode():
  for r in D['rows']:
   x=Z[r['key']];assert H(x)==r['pcm_sha'];f,t=features(x);l=m(torch.tensor(((f-a['mu'])/a['sd'])[None]))[0].log_softmax(-1).numpy();p=collapse(l.argmax(1));target=[idx[q.rstrip('012')]for q in r['parts'][r['body_index']]];foil=[idx[q.rstrip('012')]for q in F[r['family']]['phones'][1-r['role']]];b=sequence_matches(p,target);c=sequence_matches(p,foil)
   rows.append(dict(r,body=bool(b),foil=bool(c),unique_body=len(b)==1 and not c,blank_rate=float(np.mean(l.argmax(1)==0)),open_phones=[vocab[a]for a,i in p],posterior_sha=H(l)))
   post[r['key']]=l
 np.savez_compressed(P/(arm+'-post.npz'),**post);receipts[arm]=[dict(key=r['key'],unique_body=r['unique_body'],foil=r['foil'],posterior_sha=r['posterior_sha'],blank_rate=r['blank_rate'],open_phones=r['open_phones'])for r in rows];result={}
 for root in ('all','kitten','piper'):
  for cond in ('clean','5dB'):
   for v,c in ((False,False),(True,False),(False,True),(True,True)):
    q=[r for r in rows if r['condition']==cond and r['voice_new']==v and r['carrier_new']==c and(root=='all'or r['root']==root)]
    g=collections.defaultdict(list)
    for r in q:g[r['pair']].append(r)
    assert all(len(x)==2 for x in g.values())
    result['|'.join(map(str,(root,cond,v,c)))]=dict(n=len(q),unique_body=sum(r['unique_body']for r in q),foil=sum(r['foil']for r in q),pairs=len(g),complete=sum(all(r['unique_body']for r in a)for a in g.values()),blank_mean=float(np.mean([r['blank_rate']for r in q])))
 out[arm]=result
control=[r for r in D['rows']if not r['voice_new']and not r['carrier_new']and r['condition']=='clean'];same=sum(r['sha']==lookup[str(r['train_reference_id'])+'|original|clean']['sha']for r in control)
d=dict(base='1ce3edc405b8349674c211cf80c68f8d5b9ed475',source_count=len(D['rows'])//2,actual_examples=sum(len(r)for r in receipts.values()),rereproduced_clean=same,rereproduced_denominator=len(control),coverage=J(P/'coverage.json'),aggregate=out,scope='Exposed TRAIN words, 2x2 voice/carrier transfer, independent noise; no held new lexical content, no training or threshold fitting. New carrier only changes one prefix word. Both roots shared, not cross-engine holdout.')
(P/'result.json').write_text(json.dumps(d,indent=2)+'\n');(P/'receipt.json').write_text(json.dumps(receipts,indent=2)+'\n')
for arm,a in out.items():
 print(arm,{k:(v['unique_body'],v['n'],v['complete'])for k,v in a.items()if k.startswith('all|')})
print('control',same,len(control))
