"""Fixed-threshold, all-query, no-nominated-span causal scan and diagnostic oracle masks."""
import sys,json,time,collections
from pathlib import Path
import numpy as np,torch
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'v1338_ordered_evidence'))
from ordered import ordered,position_odds
from local_model import Local,PHONES
from local_train import load
from local_data import targets,sha

def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d,X=load();fit=json.loads((P/'local-fit.json').read_text());check=[r for r in d['rows']if r['split']=='CHECK'];queries=[]
 for base,ext,ph,suf,*_ in d['families']:
  queries.extend([[PHONES.index(p.rstrip('012'))for p in seq.split()]for seq in (ph,ph+' '+suf)])
 report={};receipts=[];allposts={}
 for arm,t in fit['arms'].items():
  m=Local().eval();fp=P/(arm+'-local.pt');assert sha(fp)==t['model_sha'];m.load_state_dict(torch.load(fp,weights_only=True));rr=[];lat=[];prefixerr=0.;
  with torch.no_grad():
   for i,r in enumerate(check):
    x=torch.tensor(X[r['key']])[None];z=m(x)[0];p=z.softmax(-1).numpy();lp=np.log(np.maximum(p,1e-30));allposts[arm+'|'+r['key']]=p;N=len(p)
    if i<16:
     cut=N//2;prefixerr=max(prefixerr,float((z[:cut]-m(x[:,:cut])[0]).abs().max()))
    y=targets(r['marks'],N,0);valid=y[:,39]==0;pred=p.argmax(1);truth=y.argmax(1);ph_total=np.bincount(truth[valid],minlength=40);ph_correct=np.bincount(truth[valid&(pred==truth)],minlength=40)
    # Oracle intervals are used only for local diagnostic, not the all-query scan.
    s,e=r['body_span'];clock=(np.arange(N)+1)*160-640;sel=(clock>=s)&(clock<e);ii=np.flatnonzero(sel);q0=[]
    for ids in queries:
     if len(ii)<len(ids):q0.append([-1e9,-1e9]);continue
     a,b,_=ordered(position_odds(lp[ii],ids));q0.append([a,b])
    # Fixed 480ms trailing research proposal window, 40ms scan stride, no fit/cooldown.
    active=np.zeros((2,len(queries)),bool);events=[[],[]]
    for end in range(8,N+1,4):
     a=max(0,end-48);l=lp[a:end];sc=[]
     for ids in queries:
      if len(l)<len(ids):sc.append([-1e9,-1e9]);continue
      q=position_odds(l,ids);v,w,_=ordered(q);sc.append([v,w])
     s0=np.array(sc);now=np.stack([s0[:,0]>0,(s0[:,0]>0)&(s0[:,1]>0)])
     for j in range(2):
      for k in np.flatnonzero(now[j]&~active[j]):events[j].append([int(k),end*160])
     active=now
    rr.append(dict(key=r['key'],condition=r['condition'],family=r['family'],role=r['role'],onset=r['onset'],carrier=r['carrier'],mark_correct=ph_correct.tolist(),mark_total=ph_total.tolist(),body_span=[s,e],oracle_scores=q0,events=events))
   x=torch.zeros(1,100,40);m(x)
   for j in range(60):start=time.perf_counter();m(x);lat.append((time.perf_counter()-start)*1000)
  def agg(z):
   c=collections.Counter();c['rows']=len(z);a=np.sum([r['mark_correct']for r in z],0);b=np.sum([r['mark_total']for r in z],0)
   for r in z:
    k=2*r['family']+r['role'];s,e=r['body_span'];q=np.array(r['oracle_scores']);c['oracle_rank']+=int(q[k,0]>max(q[j,0]for j in range(len(queries))if j!=k)+1e-10)
    for i,n in enumerate(('mean','weak')):
     passed=(q[:,0]>0) if i==0 else ((q[:,0]>0)&(q[:,1]>0));c[n+'_oracle_right']+=int(passed[k]);c[n+'_oracle_sibling']+=int(passed[k^1]);c[n+'_oracle_unrelated']+=int(passed.sum()-passed[k]-passed[k^1]);hit=False
     for qi,end in r['events'][i]:
      if qi==k and e<=end<=e+8000:
       if hit:c[n+'_duplicate']+=1
       else:hit=True
      elif qi==k and end<e:c[n+'_early']+=1
      else:c[n+'_false']+=1
     c[n+'_hit']+=int(hit);c[n+'_events']+=len(r['events'][i])
   c['phone_mark_correct']=int(a.sum());c['phone_mark_total']=int(b.sum());c['macro_phone_mark_acc']=float(np.mean(a[b>0]/b[b>0]));return dict(c)
  report[arm]=dict(by_condition={k:agg([r for r in rr if r['condition']==k])for k in ('clean','white5')},prefix_max_abs=prefixerr,host_torch_ms_per_second_median=float(np.median(lat)),host_p95=float(np.percentile(lat,95)),rows=len(rr));receipts.extend([dict(arm=arm,**r)for r in rr]);print(arm,report[arm],flush=True)
 np.savez_compressed(P/'local-post.npz',**allposts);(P/'local-eval-receipt.json').write_text(json.dumps(receipts,separators=(',',':'))+'\n');(P/'local-aggregate.json').write_text(json.dumps(dict(arms=report,scope='Independent fresh ordinary synthetic words and held-out Kitten voice relative to training, one generator root only. Mark accuracy is not human truth. Fixed thresholds uncalibrated, 480ms trailing window, 40ms stride, strict nominal end to end+500ms, no reset within each clip; isolated carrier sentences are not continuous FAR.'),indent=2)+'\n')
if __name__=='__main__':main()
