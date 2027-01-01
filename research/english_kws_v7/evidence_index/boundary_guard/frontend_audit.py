"""Nominal generator recipe/phonemization check, no independent pronunciation truth."""
import json,collections,sys
from pathlib import Path
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'v1329_native_tdt'));from frontend_audit import expected
J=lambda p:json.load(open(p))
def main():
 p=J(P/'piper-renders.json')['rows'];k=J(P/'kitten-renders.json')['rows'];g=collections.defaultdict(list);miss=[]
 for r in p:
  got=r['symbols'].split(' ')[r['body_index']].replace('ˈ','').replace('ˌ','').replace('ɫ','l').replace('ᵻ','ɪ').replace('ː','')
  ok=got==expected(r);g[r['split'],r['kind']].append(ok)
  if not ok:miss.append(dict(i=r['i'],body=r['body'],got=got,expected=expected(r),split=r['split']))
 out=collections.defaultdict(list);pairs=collections.defaultdict(list)
 for r in k:
  if r['kind']!='unrelated':pairs[r['split'],r['family'],r['role'],r['source']].append(r)
 for rs in pairs.values():
  assert len(rs)==2;a,b=sorted(rs,key=lambda r:r['kind']);assert a['kind']=='pos'and b['kind']=='suffix';out[a['split']].append(a['ids']!=b['ids'] and a['parts'][a['body_index']]==b['parts'][b['body_index']][:len(a['parts'][a['body_index']])])
 res=dict(piper={'|'.join(k):dict(n=len(v),strict=sum(v))for k,v in g.items()},piper_mismatch=miss,kitten={s:dict(pairs=len(v),distinct_suffix_recipe=sum(v))for s,v in out.items()},scope='Nominal recipe, no exclusion or claim human boundary truth.')
 (P/'frontend-aggregate.json').write_text(json.dumps(res,indent=2)+'\n');print(res)
if __name__=='__main__':main()
