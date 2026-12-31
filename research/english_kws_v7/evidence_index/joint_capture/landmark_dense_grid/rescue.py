"""Exposed CHECK paired mechanistic signal rescue at matched duration; no fit."""
import json,hashlib,sys,time
from pathlib import Path
import numpy as np,torch
from safetensors.torch import load_file
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'restore/older/v160/upstream'));from p4mbfa.model import MbfaCNN
J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
A=R/'v1316_foundation/assets/mbfa';prior=J(A.parent.parent/'mbfa-local.json');assert sha(A/'model.safetensors')==prior['model_sha'];cfg=J(A/'config.json');m=MbfaCNN();m.load_config_state_dict(cfg['model_config']);m.make_model();m.load_state_dict(load_file(str(A/'model.safetensors')),strict=True);m.eval().requires_grad_(False);torch.set_num_threads(3)
D=J(P/'board.json');Z=np.load(P/'full.npz');assert sha(P/'full.npz')==D['full_sha'];tokens=cfg['labels']['tokens'];v,b=tokens.index('v'),tokens.index('b')
Q=J(P/'mbfa-grid-receipt.json');post=np.load(P/'mbfa-grid.npz');assert sha(P/'mbfa-grid.npz')==Q['archive_sha'];lookup={r['key']:r for r in D['rows']};rows=[];outputs={}
# Fixed 40-ms intervals within 120-ms model window, identical raised-cosine taper.
alpha=np.ones(640);edge=.5-.5*np.cos(np.linspace(0,np.pi,80));alpha[:80]=edge;alpha[-80:]=edge[::-1]
with torch.inference_mode():
 for q in Q['rows']:
  k=q['key'];r=lookup[k]
  if r['part']!='check' or r['condition']!='5dB':continue
  a=Z[k].astype(float)/32768.;clean=Z[r['origin']+'|clean'].astype(float)/32768.;assert H(Z[k])==r['pcm_sha']
  releases=post[k+'|release'];i=int(np.argmin(abs(releases-960-sum(r['span'])//2)));release=int(releases[i]);start=release-1920;rms=max(float(np.sqrt(np.mean(a[:release]**2))),1e-4);x=a[start:release];y=clean[start:release];resid=y-x
  xs=[x.copy(),y.copy()];names=['noisy','all_clean'];energy=[0,float(np.sum(resid**2))]
  for name,s in [('early_sham',0),('center',640),('late_sham',1280)]:
   z=x.copy();delta=alpha*resid[s:s+640];z[s:s+640]+=delta;xs.append(z);names.append(name);energy.append(float(np.sum(delta**2)))
  w=(np.stack(xs)/rms).astype(np.float32);L=m.classify(m.encode(torch.from_numpy(w)))[0][:,12].numpy();assert np.max(abs(L[0]-post[k][i]))<1e-4
  for name,l,en in zip(names,L,energy):
   key=k+'|'+name;outputs[key]=l;c=v if r['role']==0 else b;f=b if r['role']==0 else v;rows.append(dict(key=key,family=r['family'],source=r['source'],carrier=r['carrier'],role=r['role'],root=r['root'],position=r['position'],arm=name,release=release,rescue_energy=en,relative=float(l[c]-l[f]),absolute=int(l.argmax())==c,margin=float(l[c]-np.max(np.delete(l,c))),v_minus_b=float(l[v]-l[b]),logit_sha=H(l)))
np.savez_compressed(P/'rescue-post.npz',**outputs)
res={}
for mode in ('noisy','all_clean','early_sham','center','late_sham'):
 a=[r for r in rows if r['arm']==mode];g={}
 for r in a:g.setdefault((r['family'],r['source'],r['carrier']),{})[r['role']]=r
 res[mode]=dict(n=len(a),absolute=[sum(r['role']==i and r['absolute']for r in a)for i in (0,1)],relative=[sum(r['role']==i and r['relative']>0 for r in a)for i in (0,1)],complete=sum(all(r['relative']>0 for r in p.values())for p in g.values()),positive_delta=sum(p[0]['v_minus_b']>p[1]['v_minus_b']for p in g.values()),median_B_margin=float(np.median([r['margin']for r in a if r['role']==1])),median_rescue_energy=float(np.median([r['rescue_energy']for r in a])))
(P/'rescue-receipt.json').write_text(json.dumps(dict(rows=rows,result=res,actual_examples=len(rows),archive_sha=sha(P/'rescue-post.npz'),scope='Exposed CHECK 24 sources, 5dB, exact frozen nearest corrected proxy-grid release; fixed same noisy prefix RMS all arms, 40ms equal-duration but unequal energy rescue segments. Center selected by reference mark, not online method. No fit.'),indent=2)+'\n');print(json.dumps(res,indent=2))
