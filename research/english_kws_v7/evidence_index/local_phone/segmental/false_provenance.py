"""Exposed fresh-board failure attribution from saved score trace, no model reruns."""
from pathlib import Path
import json,sys,collections,numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from runtime import callbacks,match
J=lambda p:json.loads(p.read_text())
def main():
 d=J(P/'check-manifest.json');e=J(P/'stream-aggregate.json');z=np.load(P/'stream-trace.npz');Q=sorted(set(i[0]for s in e['streams'].values()for i in s['intents']));L={2*r['family']+r['role']:len(r['qs'][r['role']])for r in d['rows']};g=collections.defaultdict(collections.Counter)
 for a in e['arms']:
  for group,s in e['streams'].items():
   root,co=group.split('|');r=[r for r in d['rows']if r['root']==root and r['condition']==co];rng=np.random.default_rng(135501);r=[r[i]for i in rng.permutation(len(r))];off=0;sp=[]
   for v in r:
    start,end=v['span'];sp.append((off,off+v['samples'],off+v['samples']+3200,int(round(off+v['mark_offset']+start)),int(round(off+v['mark_offset']+end)),v));off+=v['samples']+3200
   ints=s['intents'];ends=z[a+'|'+group+'|ends']
   for mode in ('singleton','contiguous'):
    events=callbacks(z[a+'|'+group+'|'+mode],ends,Q,np.log(.2));seen=set();c=g[a+'|'+mode]
    for q,t in events:
     correct=[i for i,(u,st,en)in enumerate(ints)if q==u and en<=t<=en+8000]
     if correct and correct[0]not in seen:seen.add(correct[0]);c['correct']+=1;continue
     c['false']+=1;c['false_query_len_'+str(L[q])]+=1
     clip=next((v for v in sp if v[0]<=t<v[2]),None)
     if clip is None:c['stream_end']+=1;continue
     st,en,gap,bs,be,r0=clip
     if t>=en:c['gap']+=1
     elif bs<=t<be:
      c['intent_body'if r0['intent']else'nonintent_body']+=1
      if 2*r0['family']+r0['role']==q:c['own_body_early']+=1
      elif r0['family']==q//2:c['same_family_wrong']+=1
      else:c['different_query_on_body']+=1
     elif t<bs:c['pre_body']+=1
     else:c['post_body']+=1
    if c['false']<0:raise ValueError('count')
 (P/'false-aggregate.json').write_text(json.dumps(dict(scope='exposed new CHECK provenance at fixed .2, callback release placement vs nominal body; score may use earlier frames, not causal localization',groups=g),indent=2)+'\n')
if __name__=='__main__':main()
