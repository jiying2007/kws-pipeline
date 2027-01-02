"""Compare frozen thresholds with all unqualified cases retained; no fit."""
from pathlib import Path
import json,collections
P=Path(__file__).resolve().parent
J=lambda n:json.loads((P/n).read_text())
def main():
 arms=('baseline','raw_hard','partition_hard');ds={a:J(a+'-aggregate.json') for a in arms}
 b=ds['baseline'];out=dict(scope='ordinary synthetic independent fixed board; no target training/no product acceptance',teacher=b['teacher'],seconds=b['seconds'],arms={})
 for k,d in ds.items():
  row=dict(model_sha=d['model_sha'],body_forwards=d['body_forwards'],stream_forwards=d['stream_forwards'],shared_free_partitions=d['shared_free_partitions'],stream=d['stream'],body=d['body'],nominal_latency_percentiles_ms=d['nominal_latency_percentiles_ms'],sparse=J(k+'-sparse-aggregate.json'))
  if k!='baseline':row['fit']=J(k+'-fit.json')
  out['arms'][k]=row
 # Prespecified cut and source-stratum counts; no CHECK threshold selection.
 for k,d in ds.items():
  print(k,'sha',d['model_sha'],'seconds',d['seconds'])
  for mode in ('raw','raw_first','bg_frame','bg_phone'):
   print(mode,{t:d['stream'][mode+'|'+t]for t in ('0.1','0.15','0.2','0.275','0.4')})
  print('body_abs',{m:[sum(v['absolute']for g,v in d['body'].items()if g.endswith('|'+c+'|'+m))for c in ('clean','white5')]for m in ('raw','raw_first','bg_frame','bg_phone')})
 print('teacher',b['teacher'])
 (P/'compare-aggregate.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
