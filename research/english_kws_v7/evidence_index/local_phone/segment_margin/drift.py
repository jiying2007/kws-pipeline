"""Fixed-board paired absolute vs discriminative margin shifts (no fitting)."""
from pathlib import Path
import json,collections,numpy as np
P=Path(__file__).resolve().parent;J=lambda p:json.loads(p.read_text())
def stats(v):
 a=np.asarray(v,float)
 if not len(a):return {}
 return dict(rows=len(a),median_expected_delta=float(np.median(a[:,0])),median_competitor_delta=float(np.median(a[:,1])),median_margin_delta=float(np.median(a[:,0]-a[:,1])),both_rise=int(((a[:,0]>0)&(a[:,1]>0)).sum()),margin_up=int((a[:,0]>a[:,1]).sum()))
def main():
 D={a:J(P/(a+'-receipt.json'))for a in ('baseline','dense','margin','margin_event')};A={a:{r['key']:r for r in d['body']}for a,d in D.items()};out={}
 for x,y in [('baseline','dense'),('dense','margin'),('dense','margin_event'),('margin','margin_event')]:
  loc=collections.defaultdict(list);body=collections.defaultdict(list);neg=collections.defaultdict(list)
  for k,a in A[x].items():
   b=A[y][k];assert a['pcm_sha']==b['pcm_sha'];g=a['root']+'|'+a['condition']
   if a['critical']and b['critical']:loc[g].append((b['critical']['expected']-a['critical']['expected'],b['critical']['foil']-a['critical']['foil']))
   body[g].append((b['score']-a['score'],max(b['foil'],b['other'])-max(a['foil'],a['other'])))
  X=np.load(P/(x+'-trace.npz'));Y=np.load(P/(y+'-trace.npz'))
  for k,r in D[x]['streams'].items():
   a=X[k+'|seq'];b=Y[k+'|seq'];ends=X[k+'|ends'];t=ends*160;assert np.array_equal(ends,Y[k+'|ends'])
   # Remove any annotated positive interval and +/-500ms, leaving conservative outside windows.
   mask=np.ones(len(t),bool)
   for q,st,en in r['intents']:mask&=~((t>=st-8000)&(t<=en+8000))
   g=k.split('|')[0]+'|'+k.split('|')[-1];neg[g].extend((float(aa),float(bb))for aa,bb in zip(a[mask].max(1),b[mask].max(1)))
  out[x+'->'+y]=dict(local={k:stats(v)for k,v in loc.items()},body={k:stats(v)for k,v in body.items()},outside={k:dict(windows=len(v),median_max_delta=float(np.median(np.array(v)[:,1]-np.array(v)[:,0])),p90_delta=float(np.percentile(np.array(v)[:,1]-np.array(v)[:,0],90)),old_above_zero=sum(a>=0 for a,b in v),new_above_zero=sum(b>=0 for a,b in v))for k,v in neg.items()})
 (P/'drift-aggregate.json').write_text(json.dumps(dict(scope='paired same-waveform score drift on exposed CHECK, outside nominal intents +/-500ms not guaranteed lexical absence, no fitting',comparisons=out),indent=2)+'\n')
 for k,v in out.items():print(k,'body',v['body'],'outside',v['outside'])
if __name__=='__main__':main()
