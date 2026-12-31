import json,collections
from pathlib import Path
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p))
IPA=dict(zip('AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH'.split(),'ɑ æ ʌ ɔ aʊ aɪ b tʃ d ð ɛ ɚɹ eɪ f ɡ h ɪ i dʒ k l m n ŋ oʊ ɔɪ p ɹ s ʃ t θ ʊ u v w j z ʒ'.split()))
def expected(r):return ''.join('ə' if p=='AH0' else IPA[p.rstrip('012')]for p in r['parts'][r['body_index']])
def main():
 p=J(P/'piper-renders.json')['rows'];k=J(P/'kitten-renders.json')['rows'];g=collections.defaultdict(list);mismatch=[]
 for r in p:
  got=r['symbols'].split(' ')[r['body_index']].replace('ˈ','').replace('ˌ','').replace('ɫ','l').replace('ᵻ','ɪ').replace('ː','')
  ok=got==expected(r);g[r['split']].append(ok)
  if not ok:mismatch.append(dict(i=r['i'],body=r['body'],actual=got,expected=expected(r),split=r['split']))
 pairs=collections.defaultdict(list)
 for r in k:pairs[r['family'],r['source'],r['carrier']].append(r)
 same=collections.defaultdict(list)
 for rs in pairs.values():
  assert len(rs)==2;a,b=rs;own=a['parts'][a['body_index']];foil=b['parts'][b['body_index']];assert len(own)==len(foil)
  same[a['split']].append(dict(nominal_diff=sum(x!=y for x,y in zip(own,foil)),ids_equal=a['ids']==b['ids'],token_lengths_equal=len(a['ids'])==len(b['ids'])))
 D=J(P/'design.json');added=set(D['new_vocab'][1:])-set(D['old_vocab'][1:]);bad={x['i']for x in mismatch};new_support={}
 for root in ('piper','kitten'):
  rr=[r for r in D['rows']if r['split']=='broad'and r['root']==root and r['i']not in bad];covered={q.rstrip('012')for r in rr for q in r['parts'][r['body_index']]}
  new_support[root]=dict(rows=len(rr),nominal_new_phones_covered=sorted(added&covered),missing=sorted(added-covered))
 out=dict(new_support=new_support,piper={s:dict(n=len(v),strict=sum(v))for s,v in g.items()},piper_mismatch=mismatch,kitten={s:dict(pairs=len(v),same_ids=sum(x['ids_equal']for x in v),equal_token_length=sum(x['token_lengths_equal']for x in v),one_phone=sum(x['nominal_diff']==1 for x in v))for s,v in same.items()},scope='Strict nominal body IPA normalized stress/length, flap and dialect variants retained not filtered. Kitten direct phoneme recipe; not independent phone truth.')
 (P/'frontend-receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
