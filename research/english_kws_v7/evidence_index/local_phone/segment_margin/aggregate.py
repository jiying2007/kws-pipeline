"""Fresh frozen CHECK, fixed cut event matching and absolute segment support."""
from pathlib import Path
import sys,json,collections,hashlib,numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from runtime import callbacks,match
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
ARMS=('baseline','dense','margin','margin_event');CUT=(-1.,0.,.5,1.,1.5,2.)
def main():
 d=J(P/'check/check-manifest.json');O={r['key']:r for r in J(P/'check/observer-receipt.json')['rows']};D={r['pcm_key']:r for r in d['rows']};assert set(O)==set(D) and len(D)==384
 obs=collections.defaultdict(collections.Counter);op=collections.defaultdict(dict)
 for k,r in D.items():
  a=O[k];assert a['pcm_sha']==r['pcm_sha'];g=r['root']+'|'+r['condition'];obs[g]['count']+=1;obs[g]['correct']+=int(a['expected_only']);op[g,r['pair']][r['role']]=a['expected_only']
 for (k,p),v in op.items():obs[k]['pairs']+=1;obs[k]['pair_both']+=int(len(v)==2 and all(v.values()))
 out={};matchsets=collections.defaultdict(dict);expected=None
 for arm in ARMS:
  r=J(P/(arm+'-receipt.json'));f=P/(arm+'-trace.npz');assert sha(f)==r['trace_sha'];Z=np.load(f);T=collections.defaultdict(collections.Counter);B=collections.defaultdict(collections.Counter);L=collections.defaultdict(list);local=collections.defaultdict(collections.Counter);pair=collections.defaultdict(dict)
  for z in r['body']:
   row=D[z['key']];assert z['pcm_sha']==row['pcm_sha'];g=z['root']+'|'+z['condition'];a=z['critical'];local[g]['rows']+=1;local[g]['supported']+=int(a is not None);rr=False if a is None else a['expected']>a['foil'];ab=False if a is None else rr and a['expected']>=1 and a['foil']<=-1;local[g]['relative']+=int(rr);local[g]['absolute']+=int(ab);pair[g,row['pair']][row['role']]=(rr,ab)
   for t in CUT:
    k=g+'|'+str(t);B[k]['rows']+=1;B[k]['relative']+=int(z['score']>max(z['foil'],z['other']));B[k]['absolute']+=int(z['score']>=t and z['score']>max(z['foil'],z['other']))
  for (g,p),v in pair.items():
   local[g]['pairs']+=1;local[g]['pair_relative']+=int(len(v)==2 and all(x[0]for x in v.values()));local[g]['pair_absolute']+=int(len(v)==2 and all(x[1]for x in v.values()))
  sig={k:(v['pcm_sha'],v['intents'],v['keys'])for k,v in r['streams'].items()}
  if expected is None:expected=sig
  else:assert sig==expected
  for k,v in r['streams'].items():
   sc=Z[k+'|seq'];ends=Z[k+'|ends'];times=ends*160;win=sc.argmax(1)
   for th in CUT:
    key=str(th);ev=callbacks(sc,ends,v['keys'],th);assert dict(match(ev,v['intents']))==v['events'][key];T[key].update(v['events'][key]);T[key+'|'+k.split('|')[0]+'|'+k.split('|')[-1]].update(v['events'][key]);ms=matchsets[arm].setdefault(key,set())
    for i,(q,a,b)in enumerate(v['intents']):
     sel=(times>=b)&(times<=b+8000);j=v['keys'].index(q);own=(sc[:,j]>=th)&sel;comp=own&(win==j);hit=[t for z,t in ev if z==q and b<=t<=b+8000];T[key]['timely_own']+=int(own.any());T[key]['timely_winner']+=int(comp.any())
     if hit:ms.add((k,i));L[key].append((min(hit)-b)/16)
  val=dict(model_sha=r['model_sha'],params=r['params'],student_body_forwards=r['body_forwards'],student_stream_forwards=r['stream_forwards'],cpu=r['cpu'],parity_max=r['parity_max'],prefix_max=r['prefix_max'],decoder_cells=r['decoder_cells'],c_state_bytes=r['c_state_bytes'],peak_rss_kib=r['peak_rss_kib'],body=B,critical=local,events=T,latency_ms={k:np.percentile(v,[50,95]).tolist()for k,v in L.items()})
  if arm!='baseline':val['fit']=J(P/(arm+'-fit.json'))
  out[arm]=val
 paired={}
 for th in CUT:
  k=str(th);d0={}
  for a,b in [('baseline','dense'),('dense','margin'),('dense','margin_event'),('margin','margin_event')]:
   x=matchsets[a][k];y=matchsets[b][k];d0[a+'->'+b]=dict(both=len(x&y),lost=len(x-y),gained=len(y-x),neither=192-len(x|y),false_delta=out[b]['events'][k]['false']-out[a]['events'][k]['false'])
  paired[k]=d0
 p=dict(scope='fresh independent ordinary synthetic board, fixed logit cut grid; no fitting/threshold selection, native nominal intervals not truth',observer=obs,arms=out,paired=paired,split=J(P/'split-aggregate.json'),frozen=dict(check_manifest_sha=sha(P/'check/check-manifest.json'),selection_sha=sha(P/'check/check-selection.json')),decision='RESEARCH_ONLY_NO_PROMOTION')
 (P/'public-aggregate.json').write_text(json.dumps(p,indent=2)+'\n')
 for a,r in out.items():print(a,[(t,r['events'][str(t)]['matched'],r['events'][str(t)]['false'],r['events'][str(t)]['timely_winner'])for t in CUT],flush=True);print('critical',r['critical'],flush=True)
 print('observer',obs,flush=True)
if __name__=='__main__':main()
