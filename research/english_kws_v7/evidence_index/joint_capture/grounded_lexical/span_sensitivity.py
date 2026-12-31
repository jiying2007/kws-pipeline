import json,collections,sys
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent/'v1320_grounded';sys.path.insert(0,str(R));from tdt_spans import word_spans
J=lambda p:json.load(open(p));d=J(R/'board.json');lookup={r['key']:r for r in d['rows']};T=J(R/'tdt-receipt.json')['rows']+J(R/'tdt-noise-mask-receipt.json')['rows'];group=collections.defaultdict(list)
for q in T:
 r=lookup[q['key']];assert q['pcm_sha']==r['pcm_sha'];sp=word_spans(q['tokens'],q['timestamps'],q['durations']);x,y=r['body_interval'];hit=[a for a in sp if a['word']==r['body']];v={'unique_body':q['unique_body'],'width':None,'iou':None,'center':None,'out_of_pcm':False}
 if len(hit)==1 and q['unique_body']:
  a,b=hit[0]['start'],hit[0]['end'];over=max(0,min(b,y)-max(a,x));union=max(b,y)-min(a,x);v.update(width=b-a,iou=over/max(1,union),center=(a+b-x-y)/2,out_of_pcm=b>r['physical_release']or b<=a)
 group[r['root'],r['condition'],r['arm']].append(v);group['all',r['condition'],r['arm']].append(v)
out={}
for k,v in group.items():
 q=[a for a in v if a['iou']is not None];out['|'.join(k)]=dict(n=len(v),unique_span=len(q),iou_05=sum(a['iou']>=.5 and not a['out_of_pcm']for a in q),iou_median=float(np.median([a['iou']for a in q]))if q else None,width_ms_median=float(np.median([a['width']for a in q])/16)if q else None,center_abs_ms_median=float(np.median([abs(a['center'])for a in q])/16)if q else None,invalid=sum(a['out_of_pcm']for a in q))
(P/'span-sensitivity.json').write_text(json.dumps(out,indent=2)+'\n')
for k,v in out.items():
 if k.startswith('all|'):print(k,v)
