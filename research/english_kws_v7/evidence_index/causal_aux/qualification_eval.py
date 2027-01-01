"""Independent clean CHECK observer support, no filtering or tuning of held scores."""
import json,collections
from pathlib import Path
from summarize import calc
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p))
def main():
 T=J(P/'tdt-receipt.json');M=J(P/'timit-receipt.json');assert T['actual_encoders']==M['actual_encoders']==96;mm={r['key']:r for r in M['rows']};g=collections.defaultdict(list);out={}
 for r in T['rows']:assert r['condition']=='clean';g[r['group'],r['onset']].append(r)
 quals={};G=collections.defaultdict(list)
 for k,rr in g.items():
  rr=sorted(rr,key=lambda r:r['role']);assert len(rr)==2
  ok=all((r['scores']['full']['margin']>0 if r['role']==0 else r['scores']['full']['margin']<0)and (mm[r['key']]['scores']['full']['margin']>0 if r['role']==0 else mm[r['key']]['scores']['full']['margin']<0)for r in rr);quals[k]=ok;r=rr[0]
  for q in ('all',str(r['onset']),r['root'],'family'+str(r['family']),'repeat_consonant'if r['family']<4 else'syllabic_overlap'):G[q].append(ok)
 out['qualification']={k:dict(pairs=len(v),qualified=sum(v))for k,v in G.items()};E=J(P/'eval-receipt.json')
 for arm,d in E['arms'].items():
  groups=collections.defaultdict(list)
  for r in d['rows']:
   if r['split']=='CHECK':
    ok=quals[r['group'],r['onset']];groups['qualified'if ok else'not_qualified'].append(r);groups[('qualified'if ok else'not_qualified')+'|'+r['condition']].append(r)
  out[arm]={k:calc(v)for k,v in groups.items()}
 (P/'qualification-aggregate.json').write_text(json.dumps(dict(scope='Independent clean observational qualification on fresh held, nominal test denominator never filtered; post-hoc subset sensitivity only.',actual_timit=T['actual_encoders'],actual_tdt=T['actual_encoders'],timit_paths=M['exact_paths'],tdt_paths=T['exact_paths'],tdt_joiner_calls=T['joiner_calls'],results=out),indent=2)+'\n');print(out['qualification'])
if __name__=='__main__':main()
