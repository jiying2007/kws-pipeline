"""Frozen paired stream metrics and completion ceiling (no calibration)."""
from pathlib import Path
import sys,json,collections,numpy as np,hashlib
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from runtime import callbacks,match
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
CUT=(-1.,0.,.5,1.,1.5,2.)
ARMS=('baseline','dense','sequence','dense_long','sequence_long')
def main():
 obs=J(P/'check/observer-receipt.json');d=J(P/'check/check-manifest.json');O={r['key']:r for r in obs['rows']};D={r['pcm_key']:r for r in d['rows']};assert set(O)==set(D) and len(D)==192
 o=collections.defaultdict(collections.Counter);op=collections.defaultdict(dict)
 for k,r in D.items():
  a=O[k];assert a['pcm_sha']==r['pcm_sha'];group=r['root']+'|'+r['condition'];o[group]['count']+=1;o[group]['correct']+=int(a['expected_only']);op[group,r['pair']][r['role']]=a['expected_only']
 for (k,p),v in op.items():o[k]['pairs']+=1;o[k]['pair_both']+=int(len(v)==2 and all(v.values()))
 out={};matchsets=collections.defaultdict(dict);expected=None
 for arm in ARMS:
  r=J(P/(arm+'-receipt.json'));f=P/(arm+'-trace.npz');assert sha(f)==r['trace_sha'];Z=np.load(f);T=collections.defaultdict(collections.Counter);B=collections.defaultdict(collections.Counter);L=collections.defaultdict(list)
  for z in r['body']:
   row=D[z['key']];assert z['pcm_sha']==row['pcm_sha'];group=z['root']+'|'+z['condition']
   for th in CUT:
    k=group+'|'+str(th);B[k]['rows']+=1;B[k]['relative']+=int(z['score']>max(z['foil'],z['other']));B[k]['absolute']+=int(z['score']>=th and z['score']>max(z['foil'],z['other']))
  signature={k:(v['pcm_sha'],v['intents'],v['keys'])for k,v in r['streams'].items()}
  if expected is None:expected=signature
  else:assert signature==expected
  for k,v in r['streams'].items():
   sc=Z[k+'|seq'];ends=Z[k+'|ends'];times=ends*160;win=sc.argmax(1);top=sc.max(1)
   for th in CUT:
    key=str(th);ev=callbacks(sc,ends,v['keys'],th);assert dict(match(ev,v['intents']))==v['events'][key];T[key].update(v['events'][key]);T[key+'|'+k.split('|')[0]+'|'+k.split('|')[-1]].update(v['events'][key]);ms=matchsets[arm].setdefault(key,set())
    for i,(q,a,b)in enumerate(v['intents']):
     sel=(times>=b)&(times<=b+8000);j=v['keys'].index(q);own=(sc[:,j]>=th)&sel;comp=own&(win==j);hit=[t for z,t in ev if z==q and b<=t<=b+8000]
     T[key]['timely_own']+=int(own.any());T[key]['timely_winner']+=int(comp.any())
     if hit:ms.add((k,i));L[key].append((min(hit)-b)/16)
   if 'legacy' in v:
    for mode,ts in v['legacy'].items():
     for th,t in ts.items():T['legacy_'+mode+'|'+th].update(t)
  val=dict(model_sha=r['model_sha'],params=r['params'],student_body_forwards=r['body_forwards'],student_stream_forwards=r['stream_forwards'],cpu=r['cpu'],parity_max=r['parity_max'],prefix_max=r['prefix_max'],decoder_cells=r['decoder_cells'],c_state_bytes=r['c_state_bytes'],peak_rss_kib=r['peak_rss_kib'],body=B,events=T,latency_ms={k:np.percentile(v,[50,95]).tolist()for k,v in L.items()})
  if arm!='baseline':val['fit']=J(P/(arm+'-fit.json'))
  if (P/(arm+'-bench-aggregate.json')).exists():val['bench']=J(P/(arm+'-bench-aggregate.json'))
  out[arm]=val
 pairs={}
 for th in CUT:
  k=str(th);d0={}
  for a,b in [('baseline','dense'),('dense','sequence'),('dense','dense_long'),('sequence','sequence_long'),('dense_long','sequence_long')]:
   x=matchsets[a][k];y=matchsets[b][k];d0[a+'->'+b]=dict(both=len(x&y),lost=len(x-y),gained=len(y-x),neither=96-len(x|y),false_delta=out[b]['events'][k]['false']-out[a]['events'][k]['false'])
  pairs[k]=d0
 p=dict(scope='new independent lexical/voice/carrier synthetic board, fixed cut grid only; nominal event timing; no natural FAR',observer=o,arms=out,paired=pairs,split=J(P/'split-aggregate.json'),frozen=dict(check_manifest_sha=sha(P/'check/check-manifest.json'),train_manifest_sha=sha(P/'train/check-manifest.json')),decision='RESEARCH_ONLY_NO_PROMOTION')
 (P/'public-aggregate.json').write_text(json.dumps(p,indent=2)+'\n')
 for a,r in out.items():
  print(a,[(str(t),r['events'][str(t)]['matched'],r['events'][str(t)]['false'],r['events'][str(t)]['timely_winner'])for t in CUT],flush=True)
 print('observer',o,flush=True)
if __name__=='__main__':main()
