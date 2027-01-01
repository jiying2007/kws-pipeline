"""Nominal frontend inputs, not independent acoustic truth. No rows excluded."""
import collections,json,sys
from pathlib import Path
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'v1329_native_tdt'))
from frontend_audit import expected
J=lambda p:json.load(open(p))
def main():
 p=J(P/'piper-renders.json')['rows'];k=J(P/'kitten-renders.json')['rows'];g=collections.defaultdict(list);mismatch=[]
 for r in p:
  got=r['symbols'].split(' ')[r['body_index']].replace('ˈ','').replace('ˌ','').replace('ɫ','l').replace('ᵻ','ɪ').replace('ː','')
  ok=got==expected(r);g[r['split'],r['kind']].append(ok)
  if not ok:mismatch.append(dict(i=r['i'],body=r['body'],actual=got,expected=expected(r),split=r['split']))
 pairs=collections.defaultdict(list)
 for r in k:
  if r['kind']=='pos':pairs[r['family'],r['source'],r['carrier']].append(r)
 out=collections.defaultdict(list)
 for rs in pairs.values():
  assert len(rs)==2;a,b=rs;u,v=a['parts'][a['body_index']],b['parts'][b['body_index']];assert len(u)==len(v)
  out[a['split']].append((sum(x!=y for x,y in zip(u,v)),a['ids']==b['ids']))
 res=dict(piper={'|'.join(key):dict(n=len(v),strict=sum(v))for key,v in g.items()},kitten={key:dict(pairs=len(v),one_phone=sum(n==1 for n,b in v),same_ids=sum(b for n,b in v))for key,v in out.items()},piper_mismatch=mismatch,scope='No exclusion; nominal IPA contract and direct recipe, not phonetic truth.')
 (P/'frontend-receipt.json').write_text(json.dumps(res,indent=2)+'\n');print(res)
if __name__=='__main__':main()
