"""Actual render seconds, signal duration, and estimated-cost correlation."""
from pathlib import Path
import json,collections
import numpy as np
P=Path(__file__).resolve().parent;J=lambda p:json.loads(p.read_text())
def main():
 s=J(P/'selection.json');g={};c={}
 for root in ('piper','kitten'):
  d=J(P/(root+'-renders.json'));rs=d['rows'];g[root]={'renders':len(rs),'graph_plus_feature_seconds':sum(r['seconds']for r in rs),'elapsed':d['elapsed'],'audio_seconds':sum(r['samples']for r in rs)/16000,'rail_samples':sum(r['rail']for r in rs),'parity':d['parity'],'by_split':{}};z=collections.defaultdict(list)
  for k in ('TRAIN','CAL','LOCKED'):
   a=[r for r in rs if r['split']==k];g[root]['by_split'][k]={'renders':len(a),'audio_seconds':sum(r['samples']for r in a)/16000,'native_qualified':sum(r['native_qualified']for r in a),'missing_span':sum(r['nominal_span'] is None for r in a)}
  for r in rs:
   if r['split']=='TRAIN':z[r['family']].append(r['samples']/16000)
  x=np.array([p['estimated_seconds']for p in s['train']]);y=np.array([sum(z[i])/2 for i in range(len(x))]);c[root]={'families':len(x),'estimate_vs_real_pair_audio_seconds_pearson':float(np.corrcoef(x,y)[0,1]),'total_train_original_audio_sec':float(sum(sum(v)for v in z.values()))}
 for name,d in [('render-aggregate',g),('cost-aggregate',c)]:(P/(name+'.json')).write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
