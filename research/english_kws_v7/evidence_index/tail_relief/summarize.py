"""Paired acoustic evidence, no threshold selection."""
import json,collections,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda v:hashlib.sha256(v.tobytes()).hexdigest()
def main():
 B=J(P/'board.json');D=J(P/'phone-receipt.json');T=J(P/'tdt-receipt.json');assert sha(P/'audio.npz')==B['archive_sha']and sha(P/'phone-post.npz')==D['archive_sha'];z=np.load(P/'phone-post.npz');A=np.load(P/'audio.npz');groups=collections.defaultdict(list);actual=0
 for r in D['rows']:
  assert H(A[r['key']])==r['pcm_sha']
  if r['arm']!='white5':assert H(z[r['key']+'|'+r['normalization']])==r['posterior_sha'];actual+=1
  groups[r['split'],r['group'],r['normalization'],r['arm']].append(r)
 assert actual==D['actual_encoders']==128
 pairs=collections.defaultdict(list);lookup={}
 for (s,g,n,arm),rr in groups.items():
  assert len(rr)==2;rr=sorted(rr,key=lambda r:r['role']);a,b=rr;assert a['role']=='pos'and b['role']=='suffix'
  ma,mb=a['margin'],b['margin'];o=dict(split=s,group=g,root=a['root'],family=a['family'],norm=n,arm=arm,base=ma,suffix=mb);lookup[s,g,n,arm]=o
  for key in ('all',a['root'],'family'+str(a['family'])):pairs[s,n,arm,key].append(o)
 def calc(v):
  a=[x for x in v if x['base']is not None and x['suffix']is not None]
  return dict(n=len(v),valid=len(a),base_correct=sum(x['base']>0 for x in a),suffix_correct=sum(x['suffix']<0 for x in a),complete=sum(x['base']>0 and x['suffix']<0 for x in a),pair_rank=sum(x['base']>x['suffix']for x in a),median_delta=float(np.median([x['base']-x['suffix']for x in a]))if a else None,median_center=float(np.median([(x['base']+x['suffix'])/2 for x in a]))if a else None)
 out={'|'.join(k):calc(v)for k,v in pairs.items()};effects={}
 for s in ('CAL','CHECK'):
  for n in ('default','fixed'):
   r=[p for p in B['pairs']if p['split']==s];samp=[]
   for p in r:
    q={arm:lookup[s,p['group'],n,arm]for arm in ('white5','tail','sham')};v=q['tail'];w=q['sham'];ok=all(x['base']is not None and x['suffix']is not None for x in (v,w));samp.append(dict(valid=ok,root=p['root'],tail_delta=v['base']-v['suffix'] if ok else None,sham_delta=w['base']-w['suffix']if ok else None,tail_suffix=v['suffix'],sham_suffix=w['suffix']))
   for k in ('all','piper','kitten'):
    v=[x for x in samp if x['valid']and(k=='all'or x['root']==k)];effects['|'.join((s,n,k))]=dict(n=len(v),tail_delta_gt_sham=sum(x['tail_delta']>x['sham_delta']for x in v),tail_suffix_lower=sum(x['tail_suffix']<x['sham_suffix']for x in v),median_delta_gain=float(np.median([x['tail_delta']-x['sham_delta']for x in v]))if v else None)
 t=collections.defaultdict(list)
 for r in T['rows']:
  for k in ('all',r['root']):t[r['split'],r['arm'],k].append(r)
 tdt={}
 for k,v in t.items():
  p=collections.defaultdict(list)
  for r in v:p[r['group']].append(r)
  tdt['|'.join(k)]=dict(n=len(v),base_correct=sum(r['role']=='pos'and r['correct']for r in v),suffix_correct=sum(r['role']=='suffix'and r['correct']for r in v),complete=sum(all(r['correct']for r in a)for a in p.values()))
 acoustics={}
 for s in ('CAL','CHECK'):
  pp=[p for p in B['pairs']if p['split']==s]
  for role in ('pos','suffix'):
   for arm in ('white5','tail','sham'):
    acoustics['|'.join((s,role,arm))]={k:float(np.median([p['snr'][role][arm][k]for p in pp]))for k in ('broad','high')}
  acoustics[s+'|max_quantized_removed_relerr']=max(abs(v['tail']-v['sham'])/max(v['tail'],1)for p in pp for v in p['quantized_removed'].values())
 agg=dict(scope='Exposed tail nominal marks, fixed noise/gain, equal-energy sham; whole-input offline model; no active deployment or model promotion.',actual_timit_encoders=actual,ctc_paths=D['actual_ctc_paths'],actual_tdt_encoders=T['actual_encoders'],tdt_joiner_calls=T['joiner_calls'],baseline_bitwise_replay=B['replay_checks'],phone=out,effects=effects,tdt=tdt,acoustics=acoustics)
 (P/'aggregate.json').write_text(json.dumps(agg,indent=2)+'\n')
 for s in ('CAL','CHECK'):
  for n in ('default','fixed'):
   print(s,n,[(a,out['|'.join((s,n,a,'all'))])for a in ('white5','tail','sham')],effects['|'.join((s,n,'all'))])
  print(s,'TDT',[(a,tdt['|'.join((s,a,'all'))])for a in ('white5','tail','sham')])
if __name__=='__main__':main()
