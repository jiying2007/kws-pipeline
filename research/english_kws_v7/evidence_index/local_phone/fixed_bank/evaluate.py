"""Frozen same-bank dual head release and strict nominal post-end matching."""
from pathlib import Path
import json,collections,numpy as np
from fixed_prepare import J,sha
P=Path(__file__).resolve().parent;ARMS=('compact','tdt')
def callback(scores,rows,threshold):
 # Independent hysteresis per head, global normalized score excess arbitration.
 armed=np.ones(2,bool);below=np.zeros(2,int);out=[]
 for r,z in sorted(zip(rows,scores),key=lambda v:v[0]['end']):
  below=np.where(z<=threshold-.5,below+1,0);armed|=below>=2
  q=np.flatnonzero(armed&(z>threshold))
  if len(q):
   i=int(q[np.argmax((z-threshold)[q])]);out.append((i,r['end'],float(z[i])));armed[i]=False;below[i]=0
 return out
def metrics(events,truth,guard=1280):
 """Strict nominal post-end within 500ms; early within collar not credited.
 Native mark uncertainty ±80ms separate, not assumption of true acoustic endpoint."""
 matched=set();sym=set();first_seen=set();out=collections.Counter();lat=[];sym_lat=[];first_lat=[]
 for q,end,z in events:
  rel=[(j,t,(end-t[2])/16)for j,t in enumerate(truth)if t[0]==q and t[1]-guard<=end<=t[2]+8000]
  if rel:
   j,t,l=min(rel,key=lambda x:abs(x[2]))
   if j not in first_seen:
    first_seen.add(j)
    if 0<=l<=500:
     out['strict_first_match']+=1;first_lat.append(l)
     if l>=80 and t[3]:out['post_guard_first_match']+=1
    else:out['first_early']+=1
  strict=[(j,t,l)for j,t,l in rel if 0<=l<=500]
  eligible=[(j,t,l)for j,t,l in strict if j not in matched]
  near=[(j,t,l)for j,t,l in rel if -80<=l<=500 and j not in sym]
  if near:
   j,t,l=min(near,key=lambda x:abs(x[2]));sym.add(j);sym_lat.append(l)
  if eligible:
   j,t,l=min(eligible,key=lambda x:x[2]);matched.add(j);lat.append(l);out['strict_match']+=1
   if l<80 or not t[3]:out['end_uncertain_match']+=1
   else:out['post_guard_match']+=1
  elif strict:out['duplicate']+=1
  elif rel:
   out['early_or_late_same']+=1
   if any(-80<=l<0 for _,_,l in rel):out['early_collar']+=1
  elif any(t[1]-guard<=end<=t[2]+8000 for t in truth):out['wrong_query_time']+=1
  else:out['nominal_absent_time']+=1
 out['intents']=len(truth);out['callbacks']=len(events);out['symmetric_match']=len(sym)
 assert out['callbacks']==sum(out[k]for k in ('strict_match','duplicate','early_or_late_same','wrong_query_time','nominal_absent_time'))
 return dict(out),lat,sym_lat,first_lat
def main():
 meta=J(P/'feature-receipt.json');rows=meta['rows'];obs={r['key']:r for r in J(P/'observer-receipt.json')['rows']};g={};gates={};private=[]
 for arm in ARMS:
  f=P/(arm+'-scores.npy');assert sha(f)==J(P/(arm+'-fit.json'))['score_sha'];s=np.load(f);assert s.shape==(len(rows),2)
  # Only independently calibrated negative oracle windows: opposite positive also negative.
  cal=[i for i,r in enumerate(rows)if r['mode']in ('oracle','negative_end')and r['split']=='CAL'and r['whole_support']]
  th=np.array([max(float(s[i,q])for i in cal if rows[i]['label']!=q)for q in range(2)])
  for sp in ('CAL','LOCKED'):
   for rt in ('piper','kitten','flite'):
    for co in ('clean','white5'):
     for qualified in ('all','admitted'):
      ix=[i for i,r in enumerate(rows)if r['mode']in ('oracle','negative_end')and (r['split'],r['root'],r['condition'])==(sp,rt,co)and r['whole_support']and(qualified=='all'or obs[r['origin']]['admitted'])]
      c=collections.Counter();groups=collections.defaultdict(collections.Counter)
      for i in ix:
       r=rows[i];q=r['label'];a=groups[r['stratum']+('_fallback' if r['mode']=='negative_end'else '')];a['n']+=1
       if q>=0:
        a['target_pass']+=int(s[i,q]>th[q]);a['other_pass']+=int(s[i,1-q]>th[1-q]);a['correct_argmax']+=int(s[i,q]>s[i,1-q]);a['target_gt_zero']+=int(s[i,q]>0)
       else:a['either_pass']+=int((s[i]>th).any());a['either_gt_zero']+=int((s[i]>0).any())
      g['|'.join((arm,sp,rt,co,qualified))]=dict(oracle_threshold=th.tolist(),strata=groups,n=len(ix))
  # Same heads, actual PCM prefix releases, CAL separate negative audio with guarded windows.
  by={x['stream']:x for x in meta['streams']};cal=[]
  for i,r in enumerate(rows):
   if r['mode']!='release'or r['split']!='CAL':continue
   t=by[r['stream']]['truth'];end=r['end'];start=end-meta['window_samples'];cal.append((i,[all(u[0]!=q or end<=u[1]-1280 or start>=u[2]+1280 for u in t)for q in range(2)]))
  st=np.array([max(float(s[i,q])for i,a in cal if a[q])for q in range(2)])
  for key,v in by.items():
   ix=[i for i,r in enumerate(rows)if r['mode']=='release'and r['stream']==key];r=[rows[i]for i in ix];assert all(x['end']<=round(v['seconds']*16000)for x in r)
   ev=callback(s[ix],r,st);counts,l,sl,fl=metrics(ev,v['truth']);rec=dict(arm=arm,stream=key,split=v['split'],root=v['root'],condition=v['condition'],counts=counts,strict_lat_ms=l,symmetric_lat_ms=sl,strict_first_lat_ms=fl,seconds=v['seconds'],unknown=v['unknown'],threshold=st.tolist(),events=ev);private.append(rec)
  for sp in ('CAL','LOCKED'):
   for co in ('clean','white5'):
    a=[r for r in private if(r['arm'],r['split'],r['condition'])==(arm,sp,co)];c=collections.Counter();L=[];FL=[]
    for r in a:c.update(r['counts']);L.extend(r['strict_lat_ms']);FL.extend(r['strict_first_lat_ms'])
    gates['|'.join((arm,sp,co))]=dict(counts=dict(c),seconds=sum(r['seconds']for r in a),unknown=sum(r['unknown']for r in a),threshold=st.tolist(),strict_p95_ms=float(np.percentile(L,95))if L else None,strict_first_p95_ms=float(np.percentile(FL,95))if FL else None)
 (P/'eval-aggregate.json').write_text(json.dumps(dict(scope='ordinary fixed two-phrase synthetic pilot; oracle privileged, fixed crop physical prefixes only. CAL same bank negative calibration. strict nominal postend not acoustic truth or product FAR',groups=g,gates=gates),indent=2)+'\n')
 (P/'private-events.json').write_text(json.dumps(private,separators=(',',':'))+'\n')
if __name__=='__main__':main()
