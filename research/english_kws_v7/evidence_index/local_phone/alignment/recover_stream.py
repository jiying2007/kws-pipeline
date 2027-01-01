"""Recover completed stream aggregate from frozen score trace after JSON scalar error."""
from stream import *
def main():
 keys,Q,streams=read_streams();z=np.load(P/'stream-trace.npz');ag={};scored=0;calls=0
 for a in ARMS:
  ag[a]={}
  for k,s in streams.items():
   ends=z[a+'|'+k+'|ends'];ints=[(i['query'],i['start'],i['end'])for i in s['intents']]
   row=dict(seconds=len(s['pcm'])/16000,pcm_sha=s['pcm_sha'],unknown=s['unknown'],windows=len(ends),intents=len(ints),modes={});ag[a][k]=row;calls+=1
   for mode in ('all64','recent4'):
    q=z[a+'|'+k+'|'+mode];scored+=q.size
    rr={str(t):dict(match(callbacks(q,ends,keys,np.log(t)),ints))for t in (.025,.05,.1,.2)}
    peaks=[];background=np.ones(len(ends),bool)
    for query,st,en in ints:
     v=(ends*160>=en)&(ends*160<=en+8000);background&=~((ends*160>=st)&(ends*160<=en+8000))
     if v.any():peaks.append(float(q[v,keys.index(query)].max()))
    bg=q[background].max(1);row['modes'][mode]=dict(fixed=rr,correct_peak_median=float(np.median(peaks)),background_p95=float(np.percentile(bg,95)),peak_exceeds_background_p95=int(sum(v>np.percentile(bg,95)for v in peaks)))
 fits={'frozen':load_encoder('baseline')[-1]}
 for a in ARMS[1:]:
  fit=J(B/(a+'-fit.json'));p=B/(a+'-model.pt')
  if sha(p)!=fit['sha']or fit['base_encoder_sha']!=fits['frozen']or fit['manifest_sha']!=sha(B/'manifest.json'):raise ValueError('fit')
  fits[a]=fit['sha']
 (P/'stream-aggregate.json').write_text(json.dumps(dict(scope='V1350 exposed CAL; fixed score cuts, not locked evaluation; normalized ordered posterior evidence, no query head, no KWS acceptance',forwards=calls,query_mode_scores=scored,fitsha=fits,arms=ag,trace_sha=sha(P/'stream-trace.npz')),indent=2)+'\n')
if __name__=='__main__':main()
