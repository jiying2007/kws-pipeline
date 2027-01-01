"""Equal-budget three arms on the same selected synthetic content.
No CHECK fitting or teacher use. Fixed baseline class weights in all arms."""
import sys,json,time,collections,hashlib
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from alignment import align,mask_body,teacher_add
from local_model import Local,PHONES
from piper_marks import targets
def H(x):return hashlib.sha256(x.tobytes()).hexdigest()
def sha(p):return hashlib.file_digest(p.open("rb"),"sha256").hexdigest()
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1277_joint'))
from timit_contract import phones
J=lambda x:json.loads(x.read_text())
def main():
 torch.set_num_threads(3);torch.set_num_interop_threads(1)
 d=J(P/'manifest.json');t=J(P/'teacher.json');z=P/'features.npz';a=P/'teacher-post.npz'
 if sha(z)!=d['feature_sha'] or sha(a)!=t['posterior_archive_sha']:raise ValueError('archives')
 X=np.load(z);Z=np.load(a);selected=t['selected_pairs'];rows=[r for r in d['rows']if r['split']=='TRAIN'and r['pair']in selected]
 T={(r['pair'],r['root'],r['condition']):r for r in rows};meta={r['key']:r for r in t['rows']}
 vocab=J(R/'v1277_joint/timit/vocab.json');nuisance=[vocab[k]for k in ('[PAD]','bcl','dcl','gcl','kcl','pcl','tcl','h#','pau','epi','|')]
 Y={};audit=[];C={}
 for r in rows:
  k=r['key'];x=X[k]
  if H(x)!=r['feature_sha']:raise ValueError('feature SHA')
  C[k]=x;y=targets(r['marks'],r['unknown'],r['frames']);m=mask_body(y,r['body_span']);Y[k]=[y,m,m.copy()]
  if r['condition']!='clean':continue
  ref=meta[k];post=Z[k]
  if H(post)!=ref['post_sha'] or r['pcm_sha']!=ref['pcm_sha']:raise ValueError('teacher row')
  ph=r['parts'][ref['body_index']];s,e=r['body_span'];labels=[PHONES.index(v.rstrip('012'))for v in ph]
  mark=[(a,b,c)for a,b,c in r['marks']if a>=s-1e-5 and b<=e+1e-5]
  centers=200+320*np.arange(len(post));keep=(centers>=s-1280)&(centers<e+1280);center=centers[keep];p=post[keep];reason='unqualified';g=None;delta=None
  if r['qualified'][ref['body_index']] and [c for _,_,c in mark]==labels:
   seq=[vocab[v]for v in phones(ph)]
   allowed=np.stack([(center>=a-1280)&(center<b+1280)for a,b,c in mark],1)
   lp,g,empty=align(p,seq,nuisance,allowed);delta=lp-empty if np.isfinite(lp)else None
   direct=np.exp(p[:,seq]);reason='admitted' if g is not None and delta>0 and np.all(np.max(np.where(allowed,direct,0),axis=0)>=.2)else 'no independent support'
   if reason=='admitted':
    audit.append(dict(key=k,root=r['root'],reason=reason,delta=delta,centers=center.tolist(),labels=labels,post=g.tolist(),direct=direct.tolist()));continue
  audit.append(dict(key=k,root=r['root'],reason=reason,delta=delta))
 # Apply teacher adjustment to every view on same clean physical clock.
 for v in audit:
  if v['reason']!='admitted':continue
  base=v['key'].rsplit('|',1)[0]
  for cond in ('clean','white5','white10'):
   k=base+'|'+cond;y,m,_=Y[k];r=T[int(k.split('|')[1]),v['root'],cond]
   Y[k][2]=teacher_add(m,y,r['body_span'],v['labels'],np.asarray(v['centers']),np.asarray(v['post']),np.asarray(v['direct']))
 # All arms have same baseline class weighting and feature normalization.
 f=np.concatenate(list(C.values()));mean=f.mean(0);std=np.maximum(f.std(0),1e-4);mass=sum(y[0].sum(0)for y in Y.values());w=torch.tensor(np.clip(np.sqrt(mass.sum()/40/np.maximum(mass,1)),.35,4),dtype=torch.float32)
 rng=np.random.default_rng(1342);S=[[(int(p),('clean','white5','white10')[int(c)])for p,c in zip(rng.choice(selected,12),rng.integers(0,3,12))]for _ in range(384)]
 (P/'schedule.json').write_text(json.dumps(S)+'\n');tot=collections.defaultdict(collections.Counter)
 for r in rows:
  y,m,h=Y[r['key']];tot[r['root']]['baseline_other']+=float(y[:,39].sum());tot[r['root']]['removed_other']+=float(y[:,39].sum()-m[:,39].sum());tot[r['root']]['restored_phone_mass']+=float(h[:,:39].sum()-m[:,:39].sum());tot[r['root']]['restored_frames']+=int(np.sum(h[:,:39].sum(1)>m[:,:39].sum(1)+1e-6))
 (P/'alignment-audit.json').write_text(json.dumps(dict(rows=audit,totals=tot,reason_counts=dict(collections.Counter(r['reason']for r in audit))),separators=(',',':'))+'\n');print('alignment',dict(tot),collections.Counter(r['reason']for r in audit),flush=True)
 out={}
 for arm,index in [('native',0),('gap_mask',1),('teacher_gap',2)]:
  torch.manual_seed(1342);m=Local();opt=torch.optim.AdamW(m.parameters(),lr=.001);losses=[];st=time.monotonic()
  for step,sel in enumerate(S):
   rr=[T[p,('piper','kitten')[(i+step)%2],c]for i,(p,c)in enumerate(sel)];n=max(r['frames']for r in rr);xx=np.zeros((12,n,40),np.float32);yy=np.zeros_like(xx)
   for j,r in enumerate(rr):
    k=r['key'];a=C[k];xx[j,:len(a)]=(a-mean)/std;yy[j,:len(a)]=Y[k][index]
   x=torch.from_numpy(xx);y=torch.from_numpy(yy);z=m(x);loss=-(y*w*F.log_softmax(z,-1)).sum()/(y*w).sum();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();losses.append(float(loss.detach()))
   if (step+1)%96==0:print(arm,step+1,np.mean(losses[-32:]),time.monotonic()-st,flush=True)
  fp=P/(arm+'-model.pt');torch.save(m.state_dict(),fp);out[arm]=dict(sha=sha(fp),params=sum(v.numel()for v in m.parameters()),updates=384,examples=4608,last32=float(np.mean(losses[-32:])),mean=mean.tolist(),std=std.tolist(),seconds=time.monotonic()-st)
 (P/'fit.json').write_text(json.dumps(dict(arms=out,manifest_sha=sha(P/'manifest.json'),schedule_sha=sha(P/'schedule.json'),teacher_sha=sha(P/'teacher.json')),indent=2)+'\n')
if __name__=='__main__':main()
