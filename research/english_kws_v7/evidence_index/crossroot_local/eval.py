"""Same CHECK in all arms. Absolute gate and strongest-competitor diagnostic;
no fitting, no threshold sweep. Nominal span is not human truth."""
import sys,json,time,collections
from pathlib import Path
import numpy as np,torch
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'v1338_ordered_evidence'))
from ordered import ordered,position_odds
from local_model import Local,PHONES
from piper_marks import targets
from train import load,sha
def strongest(logp,ids):
 # Relative margin to strongest other phone (includes OTHER); not calibrated open probability.
 x=[]
 for c in ids:
  xx=logp.copy();xx[:,c]=-np.inf;x.append(logp[:,c]-xx.max(1))
 return np.asarray(x)
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d,X=load();fit=json.loads((P/'fit.json').read_text());check=[r for r in d['rows']if r['split']=='CHECK'];Q=[]
 for base,ext,ph,suf,*_ in d['families']:Q.extend([[PHONES.index(p.rstrip('012'))for p in seq.split()]for seq in (ph,ph+' '+suf)])
 report={};allrows=[];PST={}
 prior=P.parent/'v1339_nested_query';pm=json.loads((prior/'local-manifest.json').read_text());pf=json.loads((prior/'local-fit.json').read_text());fit['arms']['prior_soft']=dict(sha=pf['arms']['soft']['model_sha'],mean=pm['mean'],std=pm['std'],path=str(prior/'soft-local.pt'))
 for arm,t in fit['arms'].items():
  m=Local().eval();fp=Path(t['path']) if 'path' in t else P/(arm+'-model.pt');assert sha(fp)==t['sha'];m.load_state_dict(torch.load(fp,weights_only=True));mu=np.array(t['mean'],np.float32);sd=np.array(t['std'],np.float32);rows=[];prefix=0.
  with torch.no_grad():
   for i,r in enumerate(check):
    x=torch.tensor((X[r['key']]-mu)/sd)[None];z=m(x)[0];p=z.softmax(-1).numpy();lp=np.log(np.maximum(p,1e-30));PST[arm+'|'+r['key']]=p;n=len(p);s,e=r['body_span'];clock=(np.arange(n)+1)*160-640
    if i%12==0:
     cut=n//2;prefix=max(prefix,float((m(x[:,:cut])[0]-z[:cut]).abs().max()))
    y=targets(r['marks'],r['unknown'],n,0);v=(y.sum(1)>0)&(y[:,39]==0);pred=p.argmax(1);real=y.argmax(1);num=np.bincount(real[v],minlength=40);cor=np.bincount(real[v&(pred==real)],minlength=40);sel=np.flatnonzero((clock>=s)&(clock<e));abs0=[];rel0=[];abs_m=[position_odds(lp,q)for q in Q];rel_m=[strongest(lp,q)for q in Q]
    for qi,q in enumerate(Q):
     if len(sel)<len(q):abs0.append([-1e9,-1e9]);rel0.append([-1e9,-1e9]);continue
     abs0.append(ordered(abs_m[qi][:,sel])[:2]);rel0.append(ordered(rel_m[qi][:,sel])[:2])
    # Full 12 query scan using same 480ms tail & 40ms stride as V1339.
    ev=[[],[],[]];active=np.zeros((3,12),bool)
    for end in range(8,n+1,4):
     start=max(0,end-48);a=[];b=[]
     for qi,q in enumerate(Q):
      if end-start<len(q):a.append([-1e9,-1e9]);b.append([-1e9,-1e9]);continue
      a.append(ordered(abs_m[qi][:,start:end])[:2]);b.append(ordered(rel_m[qi][:,start:end])[:2])
     a=np.asarray(a);b=np.asarray(b);held=np.stack([a[:,0]>0,(a[:,0]>0)&(a[:,1]>0),(b[:,0]>0)&(b[:,1]>0)])
     for k in range(3):
      for qi in np.flatnonzero(held[k]&~active[k]):ev[k].append([int(qi),end*160])
     active=held
    rows.append(dict(key=r['key'],root=r['root'],condition=r['condition'],family=r['family'],role=r['role'],onset=r['onset'],body_qualified=r['qualified'][len(r['parts'])-3],marks_correct=cor.tolist(),marks_total=num.tolist(),body_span=[s,e],abs_scores=abs0,relative_scores=rel0,events=ev))
  def agg(a):
   c=collections.Counter();c['rows']=len(a);c['qualified_bodies']=sum(r['body_qualified']for r in a);n=np.sum([r['marks_total']for r in a],0);v=np.sum([r['marks_correct']for r in a],0);c['mark_total']=int(n.sum());c['mark_correct']=int(v.sum());c['mark_macro']=float(np.mean(v[n>0]/n[n>0]))
   for r in a:
    q=2*r['family']+r['role'];s,e=r['body_span'];x=np.asarray(r['abs_scores']);z=np.asarray(r['relative_scores']);c['absolute_rank']+=int(x[q,0]>max(x[k,0]for k in range(12)if k!=q)+1e-10);c['relative_rank']+=int(z[q,0]>max(z[k,0]for k in range(12)if k!=q)+1e-10)
    for k,name in enumerate(('mean_abs','weak_abs','weak_relative')):
     hit=False
     for qi,end in r['events'][k]:
      if qi==q and e<=end<=e+8000:
       if hit:c[name+'_duplicate']+=1
       else:hit=True
      elif qi==q and end<e:c[name+'_early']+=1
      else:
       c[name+'_false']+=1
       if qi==(q^1):c[name+'_sibling']+=1
       elif qi!=q:c[name+'_unrelated']+=1
       else:c[name+'_late']+=1
     c[name+'_hit']+=int(hit);c[name+'_events']+=len(r['events'][k])
   return dict(c)
  report[arm]=dict(groups={root+'|'+cond:agg([r for r in rows if r['root']==root and r['condition']==cond])for root in ('piper','kitten')for cond in ('clean','white5')},directional={f'{root}|{cond}|{role}|{onset}':agg([r for r in rows if r['root']==root and r['condition']==cond and r['role']==role and r['onset']==onset])for root in ('piper','kitten')for cond in ('clean','white5')for role in (0,1)for onset in (0,1)},prefix_max_abs=prefix);allrows.extend(dict(arm=arm,**r)for r in rows);print(arm,report[arm],flush=True)
 (P/'aggregate.json').write_text(json.dumps(dict(arms=report,scope='Fresh ordinary lexical panel; held source voices relative to TRAIN, both historical TTS roots. Exact token mappings are nominal, not physical labels. Strongest-competing-phone margin is a proposal diagnostic not an open probability. No calibration, no product claims.'),indent=2)+'\n');(P/'receipt.json').write_text(json.dumps(allrows,separators=(',',':'))+'\n');np.savez_compressed(P/'post.npz',**PST)
if __name__=='__main__':main()
