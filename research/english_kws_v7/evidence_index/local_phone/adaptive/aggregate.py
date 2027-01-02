from pathlib import Path
import sys,json,collections,numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from runtime import callbacks,match
J=lambda p:json.loads(p.read_text())
def main():
 arm=sys.argv[1];d=J(P/(arm+'-receipt.json'));o=J(P/'observer-receipt.json');m=J(P/'check-manifest.json');z=np.load(P/(arm+'-trace.npz'));obs={r['key']:r for r in o['rows']};source={r['pcm_key']:r for r in m['rows']};T=collections.defaultdict(collections.Counter);pairs=collections.defaultdict(dict);B=collections.defaultdict(collections.Counter);bp=collections.defaultdict(dict)
 for r in o['rows']:
  s=source[r['key']]
  if s['pcm_sha']!=r['pcm_sha']:raise ValueError('observer')
  # source and carrier are coupled, diagnostic per source within current board.
  k=r['root']+'|'+r['condition'];T[k]['rows']+=1;T[k]['correct']+=int(r['expected_only']);T[k]['foil']+=int(r['foil_present']);pairs[k,r['pair']][r['role']]=r['expected_only'];s0=k+'|source='+s['source'];T[s0]['rows']+=1;T[s0]['correct']+=int(r['expected_only'])
 for (k,p),v in pairs.items():T[k]['pairs']+=1;T[k]['pair_both']+=int(len(v)==2 and all(v.values()))
 for r in d['body']:
  if source[r['key']]['pcm_sha']!=r['pcm_sha']:raise ValueError('PCM')
  for mode in ('raw','raw_first','bg_frame','bg_phone'):
   k=r['root']+'|'+r['condition']+'|'+mode;s=r['scores'][mode]if r['scores'] else None;B[k]['rows']+=1;B[k]['supported']+=int(s is not None);v=s is not None and s[0]>max(s[1],s[2]);h=v and s[0]>=np.log(.2);B[k]['winner']+=int(v);B[k]['absolute']+=int(h);B[k]['teacher_correct_absolute']+=int(h and obs[r['key']]['expected_only']);bp[k,r['pair']][r['role']]=(v,h)
 for (k,p),v in bp.items():B[k]['pairs']+=1;B[k]['pair_winner']+=int(len(v)==2 and all(s[0]for s in v.values()));B[k]['pair_abs']+=int(len(v)==2 and all(s[1]for s in v.values()))
 A=collections.defaultdict(collections.Counter);delay=collections.defaultdict(list)
 for k,r in d['streams'].items():
  for mode,ts in d['events'][k].items():
   ends=z[k+'|ends'];v=z[k+'|'+mode]
   for th,c in ts.items():
    ev=callbacks(v,ends,r['keys'],np.log(float(th)));res=match(ev,r['intents'])
    if dict(res)!=c:raise ValueError('event parity')
    A[mode+'|'+th].update(res);seen=set()
    for q,t in ev:
     hit=[i for i,(u,a,b)in enumerate(r['intents'])if u==q and b<=t<=b+8000]
     if hit and hit[0]not in seen:seen.add(hit[0]);delay[mode+'|'+th].append((t-r['intents'][hit[0]][2])/16)
 out=dict(scope='fresh frozen synthetic ordinary words; no adaptation; per-source carrier confounded; nominal boundaries and conditional segment score not actual KWS truth',model_sha=d['model_sha'],teacher_forwards=o['actual'],body_forwards=d['body_forwards'],stream_forwards=d['stream_forwards'],shared_free_partitions=d['shared_free_partitions'],seconds=sum(r['seconds']for r in d['streams'].values()),teacher=T,body=B,stream=A,nominal_latency_percentiles_ms={k:np.percentile(v,[50,95]).tolist()for k,v in delay.items()},groups=d['events'])
 (P/(arm+'-aggregate.json')).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
