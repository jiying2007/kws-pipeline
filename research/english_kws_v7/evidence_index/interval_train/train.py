"""Same synthetic schedule, same 14,488-param local model.
Objectives: local positive, full context + local, joint + query/word-boundary negatives.
No teacher pseudo-label fitting or CHECK use."""
import sys,json,time,hashlib,collections
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from local_model import Local,PHONES
from piper_marks import targets
from pool import score
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1342_unknown_alignment'
J=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
FOIL={'AA':'AE','AE':'EH','AH':'AE','AO':'OW','AW':'OW','AY':'EY','EH':'IH','ER':'AH','EY':'EH','IH':'IY','IY':'IH','OW':'UH','OY':'OW','UH':'UW','UW':'UH'}
def mask(y,span):
 y=y.copy();c=(np.arange(len(y))+1)*160-640;s,e=span;y[(c>=s)&(c<e),39]=0;return y
def ids(seq):return [PHONES.index(p.rstrip('012'))for p in seq]
def pack(qs,allowed,n):
 B=len(qs);M=max(map(len,qs));q=np.zeros((B,M),np.int64);a=np.zeros((B,M,n),bool)
 for i,(v,m)in enumerate(zip(qs,allowed)):q[i,:len(v)]=v;a[i,:len(v),:m.shape[1]]=m
 return torch.from_numpy(q),torch.from_numpy(a),torch.tensor(list(map(len,qs)))
def evaluate_query(z,qs,allow):
 return score(z,*pack(qs,allow,z.shape[1]))
def main():
 torch.set_num_threads(3);torch.set_num_interop_threads(1)
 d=J(P/'manifest.json');t=J(B/'teacher.json');old=J(B/'manifest.json');S=J(B/'schedule.json')
 z=P/'features.npz';X=np.load(z)
 if sha(z)!=d['feature_sha'] or [r for r in d['rows']if r['split']=='TRAIN']!=[r for r in old['rows']if r['split']=='TRAIN']:raise ValueError('frozen data')
 rows=[r for r in d['rows']if r['split']=='TRAIN'and r['pair']in t['selected_pairs']];T={(r['pair'],r['root'],r['condition']):r for r in rows};lookup={r['key']:r for r in t['rows']};Y={};C={};meta={};mass=0.;known=set()
 for r in rows:
  k=r['key'];x=X[k]
  if H(x)!=r['feature_sha']:raise ValueError('feature')
  C[k]=x;y=targets(r['marks'],r['unknown'],r['frames']);mass=mass+y.sum(0);Y[k]=mask(y,r['body_span'])
  key=k.rsplit('|',1)[0]+'|clean';bi=lookup[key]['body_index'];ph=r['parts'][bi];q=ids(ph);known.add(tuple(q));s,e=r['body_span'];fq=ids([v for p in r['parts']for v in p]);marks=r['marks'];full_ok=all(r['qualified']) and [m[2]for m in marks]==fq
  # Causal availability, no look-ahead: fixed 480ms window ends 160ms after nominal body.
  end=min(len(x),int(np.ceil((e+2560)/160)));local_start=max(0,end-48)
  if end-local_start<len(q):raise ValueError('too short')
  fv=list(q);idx=next((i for i,p in enumerate(ph)if p.rstrip('012')in FOIL),None)
  if idx is not None:fv[idx]=PHONES.index(FOIL[ph[idx].rstrip('012')])
  else:fv[0]=(fv[0]+1)%39
  meta[k]=dict(q=q,foil=fv,full_q=fq if full_ok else None,marks=marks if full_ok else None,end=end,start=local_start,body_start=s,body_end=e)
 # Explicit whole-word nested sibling competition only for true distinct paths from TRAIN.
 known=sorted(known)
 for v in meta.values():
  q=tuple(v['q']);near=[p for p in known if p!=q and abs(len(q)-len(p))<=2 and (p[:len(q)]==q or q[:len(p)]==p)]
  v['nested']=list(min(near,key=lambda p:(abs(len(q)-len(p)),p)))if near else None
  # Other query fixed by distinct length-compatible sequence; no target audio.
  others=[p for p in known if p!=q and p!=tuple(v['foil']) and not(p[:len(q)]==q or q[:len(p)]==p)];v['other']=list(min(others,key=lambda p:(abs(len(p)-len(q)),p)))
 f=np.concatenate(list(C.values()));mu=f.mean(0);sd=np.maximum(f.std(0),1e-4);w=torch.tensor(np.clip(np.sqrt(mass.sum()/40/np.maximum(mass,1)),.35,4),dtype=torch.float32)
 # Check exact same prior normalization as prior baseline (float tolerance)
 prev=J(B/'fit.json')['arms']['gap_mask']
 if not np.allclose(mu,prev['mean'],atol=1e-8)or not np.allclose(sd,prev['std'],atol=1e-8):raise ValueError('normalization')
 out={};audit=collections.Counter(full_context_origins=sum(v['full_q']is not None for k,v in meta.items()if k.endswith('|clean')),nested_origins=sum(v['nested']is not None for k,v in meta.items()if k.endswith('|clean')))
 print('design',dict(audit),flush=True)
 for arm in ('local','joint','joint_comp'):
  torch.manual_seed(1342);m=Local();opt=torch.optim.AdamW(m.parameters(),lr=.001);ls=[];ct=collections.Counter();st=time.monotonic()
  for step,sel in enumerate(S):
   rr=[T[p,('piper','kitten')[(i+step)%2],c]for i,(p,c)in enumerate(sel)];n=max(r['frames']for r in rr);xx=np.zeros((12,n,40),np.float32);yy=np.zeros_like(xx);vv=[]
   for j,r in enumerate(rr):
    k=r['key'];a=C[k];xx[j,:len(a)]=(a-mu)/sd;yy[j,:len(a)]=Y[k];vv.append(meta[k])
   x=torch.from_numpy(xx);y=torch.from_numpy(yy);z=m(x);ce=-(y*w*F.log_softmax(z,-1)).sum()/(y*w).sum()
   loc=[];allowed=[];qs=[]
   for j,v in enumerate(vv):
    a=z[j,v['start']:v['end']];n0=len(a);loc.append(F.pad(a,(0,0,48-n0,0)));qs.append(v['q']);allowed.append(np.tile(np.arange(48)>=48-n0,(len(v['q']),1)))
   lz=torch.stack(loc);ps=evaluate_query(lz,qs,allowed);lp=F.softplus(-ps).mean();loss=ce+.6*lp;ct['local_positive']+=len(qs)
   if arm!='local':
    ii=[i for i,v in enumerate(vv)if v['full_q'] is not None]
    if ii:
     fq=[vv[i]['full_q']for i in ii];fa=[]
     for i in ii:
      c=(np.arange(n)+1)*160-640;fa.append(np.stack([(c>=a-2560)&(c<b+2560)&(np.arange(n)<rr[i]['frames'])for a,b,_ in vv[i]['marks']]))
     fs=evaluate_query(z[ii],fq,fa);loss=loss+.4*F.softplus(-fs).mean();ct['full_positive']+=len(ii)
   if arm=='joint_comp':
    nq=[];na=[];nz=[]
    for i,v in enumerate(vv):
     # True positive/foil share full generic placement geometry; negatives are distinct phone paths.
     for typ in ('foil','other','nested'):
      q=v[typ]
      if q is None or len(q)>v['end']-v['start']:continue
      nq.append(q);na.append(np.tile(np.arange(48)>=48-(v['end']-v['start']),(len(q),1)));nz.append(lz[i]);ct['negative_'+typ]+=1
     # Early physical carrier-only window, at least 160ms before nominal body.
     ee=max(0,min(rr[i]['frames'],int((v['body_start']-2560)//160)));bb=max(0,ee-48)
     if ee-bb>=len(v['q']) and ee-bb>=12:
      nq.append(v['q']);na.append(np.tile(np.arange(48)>=48-(ee-bb),(len(v['q']),1)));nz.append(F.pad(z[i,bb:ee],(0,0,48-ee+bb,0)));ct['negative_early']+=1
    ns=evaluate_query(torch.stack(nz),nq,na);loss=loss+.6*F.softplus(ns).mean()
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();ls.append(float(loss.detach()))
   if (step+1)%96==0:print(arm,step+1,np.mean(ls[-32:]),time.monotonic()-st,flush=True)
  fp=P/(arm+'-model.pt');torch.save(m.state_dict(),fp);out[arm]=dict(sha=sha(fp),params=sum(p.numel()for p in m.parameters()),updates=len(S),examples=len(S)*12,counts=ct,last32=float(np.mean(ls[-32:])),mean=mu.tolist(),std=sd.tolist(),seconds=time.monotonic()-st);(P/'fit.json').write_text(json.dumps(dict(arms=out,design=audit,manifest_sha=sha(P/'manifest.json'),schedule_sha=sha(B/'schedule.json')),indent=2)+'\n')
if __name__=='__main__':main()
