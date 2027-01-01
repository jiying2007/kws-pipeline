"""Nominal frontend contracts and same-chain juncture; not acoustic truth."""
import json,collections,sys
from pathlib import Path
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'v1329_native_tdt'));from frontend_audit import expected
J=lambda p:json.load(open(p));norm=lambda s:s.replace('ˈ','').replace('ˌ','').replace('ɫ','l').replace('ᵻ','ɪ').replace('ː','')
def main():
 p=J(P/'piper-renders.json')['rows'];k=J(P/'kitten-renders.json')['rows'];g=collections.defaultdict(list);mismatch=[];j=collections.defaultdict(list)
 for r in p:
  n=r['body_index'];w=r['symbols'].split(' ');b=norm(w[n]);f=norm(w[n+1]);a=expected(r);z=expected(dict(r,body_index=n+1));ok=b==a and f==z;g[r['kind']].append(ok)
  if not ok:mismatch.append(dict(i=r['i'],family=r['family'],body=r['body'],follower=r['follower'],actual=[b,f],nominal=[a,z]))
  if r['kind']=='juncture':j[r['family'],r['carrier']].append((r['role'],b+f))
 same=sum(len(v)==2 and v[0][1]==v[1][1]for v in j.values())
 kpair=collections.defaultdict(list)
 for r in k:
  if r['kind']=='juncture':
   n=r['body_index'];kpair[r['family'],r['carrier']].append((sum(r['parts'][n:n+2],[]),r['ids']))
 kout=sum(len(v)==2 and v[0][0]==v[1][0] and v[0][1]!=v[1][1]for v in kpair.values())
 rhotic=sum(r['kind']=='extension' for r in p)-sum(m['family']<6 and [x.replace('ɚɹ','ɚ')for x in m['nominal']]!=m['actual'] for m in mismatch)
 out=dict(piper_extension_rhotic_convention_match=rhotic,piper={s:dict(n=len(v),strict=sum(v))for s,v in g.items()},piper_mismatches=mismatch,piper_juncture_equal_chain=same,piper_juncture_pairs=len(j),kitten_nominal_equal_ids_differ=kout,kitten_juncture_pairs=len(kpair),scope='Nominal marker/phones are not independent acoustic truth; no exclusions.')
 (P/'frontend-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
