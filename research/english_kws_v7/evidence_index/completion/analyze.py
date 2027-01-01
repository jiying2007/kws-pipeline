"""Exposed CAL diagnostic: winning, strength, persistence, terminal mass. No held tuning."""
from pathlib import Path
import sys,json,collections
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;D=R/'v1350_query_coverage'
sys.path.insert(0,str(R/'v1347_reciprocal'))
from runtime import callbacks,match,sha
J=lambda p:json.loads(p.read_text());BINS=(4,16,32);ARMS=('endpoint','grid')
MODES=('old',)+tuple(f'{stem}_{k}'for stem in ('recent_score','terminal_penalty')for k in BINS)
def category(p,t,q,start,end,threshold):
    v=(t>=end)&(t<=end+8000);winning=p.argmax(1)==q
    if not np.any(v&winning):return 'never_wins'
    a=winning&(p[:,q]>=threshold);prev=np.r_[False,a[:-1]]
    if not np.any(v&a):return 'wins_weak'
    if np.any(v&a&~prev):return 'newly_released'
    return 'early_persists'
def negmask(t,rr):
    v=np.ones(len(t),bool)
    for x in rr:v&=~((t>=x['start'])&(t<=x['end']+8000))
    return v
def main():
 d=J(P/'cal-trace.json');fp=P/'cal-trace.npz'
 if sha(fp)!=d['archive_sha']:raise ValueError('trace SHA')
 Z=np.load(fp);ks=d['keys'];results={};receipts=[]
 for arm in ARMS:
  data={}
  for g,r in d['arms'][arm].items():
   prefix=arm+'|'+g+'|';t=Z[prefix+'ends']*160;rr=r['intents'];arr={k:Z[prefix+k]for k in MODES};data[g]=(prefix,t,rr,negmask(t,rr),arr)
  thresholds={m:float(np.quantile(np.concatenate([a[m][mask].max(1)for _,t,rr,mask,a in data.values()]),.95))for m in MODES}
  old_thresholds={'frozen12':12.,'zero':0.,'background_p95':thresholds['old']};cats={};mass={};margin={}
  for g,(prefix,t,rr,mask,A) in data.items():
   p=A['old'];events=[]
   for x in rr:
    q=ks.index(x['query']);v=np.flatnonzero((t>=x['end'])&(t<=x['end']+8000))
    if len(v)==0:raise ValueError('intent windows')
    i=v[np.argmax(p[v,q])];j=v[0];row=dict(arm=arm,group=g,query=x['query'],key=x['key'],stratum=x['stratum'],start=x['start'],end=x['end'],peak_time=int(t[i]),peak_score=float(p[i,q]),peak_win=bool(p[i].argmax()==q),peak_margin=float(p[i,q]-max(np.delete(p[i],q))),categories={n:category(p,t,q,x['start'],x['end'],z)for n,z in old_thresholds.items()},mass={})
    for k in BINS:
     row['mass'][str(k)]={}
     for label,idx in [('first_post',j),('old_peak',i)]:
      m=float(Z[prefix+f'recent_mass_{k}'][idx,q]);n=float(Z[prefix+f'null_mass_{k}'][idx,q]);recent=float(Z[prefix+f'joint_recent_{k}'][idx,q]);stale=float(Z[prefix+f'joint_stale_{k}'][idx,q]);row['mass'][str(k)][label]=dict(recent=m,null=n,joint_recent=recent,joint_stale=stale,ratio=m/n)
    receipts.append(row)
   for name,th in old_thresholds.items():
    c=collections.Counter(category(p,t,ks.index(x['query']),x['start'],x['end'],th)for x in rr);ev=callbacks(p,t//160,ks,th);ct=match(ev,[(x['query'],x['start'],x['end'])for x in rr]);cats.setdefault(name,{})[g]=dict(c,**{f'event_{k}':v for k,v in ct.items()})
   for m in MODES:
    q=A[m];neg=q[mask].max(1);neg95=float(np.quantile(neg,.95));v={}
    for s in ('covered_trigram','novel_trigram'):
     a=[float(q[(t>=x['end'])&(t<=x['end']+8000),ks.index(x['query'])].max())for x in rr if x['stratum']==s]
     v[s]=dict(n=len(a),median=float(np.median(a)),positive_above_background_p95=sum(z>neg95 for z in a),median_minus_background_p95=float(np.median(a)-neg95))
    margin.setdefault(m,{})[g]=dict(background_p95=neg95,background_max=float(neg.max()),strata=v)
  for k in BINS:
   rec=[r for r in receipts if r['arm']==arm]
   for label in ('first_post','old_peak'):
    arr=[r['mass'][str(k)][label]for r in rec];mass[str(k)+'|'+label]=dict(n=len(arr),recent_median=float(np.median([r['recent']for r in arr])),null_median=float(np.median([r['null']for r in arr])),below_null=sum(r['recent']<r['null']for r in arr),recent_less_stale=sum(r['joint_recent']<r['joint_stale']for r in arr),median_ratio=float(np.median([r['ratio']for r in arr])))
  sweeps={}
  for m in MODES:
   def aggregate(th):
    c=collections.Counter()
    for g,(_,t,rr,mask,A) in data.items():c.update(match(callbacks(A[m],t//160,ks,th),[(x['query'],x['start'],x['end'])for x in rr]))
    return dict(c)
   # one fixed grid, includes all arms irrespective of outcome; post-hoc diagnostics only.
   bounds=list(np.arange(-12,12.0001,.25))+[float(max(A[m].max()for *_,A in data.values())+1)]
   vals=[dict(threshold=float(th),**aggregate(th))for th in bounds]
   opts={}
   for b in (0,1,5,10,20,50):
    best=max((v for v in vals if v['false']<=b),key=lambda v:(v['matched'],-v['false'],v['threshold']));opts[str(b)]=best
   sweeps[m]=dict(zero=aggregate(0.),background_p95=aggregate(thresholds[m]),background_threshold=thresholds[m],budget=opts)
  results[arm]=dict(categories=cats,terminal_mass=mass,grid_margins=margin,sweeps=sweeps)
 # Old LOCKED aggregate descriptive only, no waveform or new score.
 l=J(D/'locked-aggregate.json');cells=0;below=0
 for a,gs in l['grid_margins'].items():
  for g,v in gs.items():
   for s,x in v['positive_peak_median'].items():cells+=1;below+=int(x<v['negative_p95'])
 out=dict(scope='Exposed CAL diagnostic, no training, no LOCKED re-score, no threshold changes; nominal times not acoustic truth',old_locked_desc_cells=cells,old_locked_median_below_p95=below,arms=results,trace_sha=sha(fp))
 (P/'aggregate.json').write_text(json.dumps(out,indent=2)+'\n');(P/'intent-receipt.json').write_text(json.dumps(receipts,separators=(',',':'))+'\n')
 for a,r in results.items():
  print(a,r['terminal_mass'],flush=True)
  for k,d in r['categories'].items():print(k,{n:sum(g.get(n,0)for g in d.values())for n in ('never_wins','wins_weak','early_persists','newly_released','event_matched','event_false')},flush=True)
  for m,v in r['sweeps'].items():print(m,'P95',v['background_p95']['matched'],v['background_p95']['false'],'budgets',[(k,x['matched'],x['false'])for k,x in v['budget'].items()],flush=True)
if __name__=='__main__':main()
