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
  rr=[r for r in D['rows']if r['split'] in ('HH','TH')and r['root']==root and r['i']not in bad];covered={q.rstrip('012')for r in rr for q in r['parts'][r['body_index']]}
  new_support[root]=dict(rows=len(rr),nominal_new_phones_covered=sorted(added&covered),missing=sorted(added-covered))
 target_contract=collections.defaultdict(list)
 for r in p:
  sp=r['split'];q='HH'if sp in ('HH','held_HH')else'TH'if sp in ('TH','held_TH')else None
  if q is None:continue
  sym='h'if q=='HH'else'θ';a=r['symbols'].split(' ')[r['body_index']].replace('ˈ','').replace('ˌ','')
  target_contract[sp].append((r['role'],sym in a))
 target_position={}
 for s in ('HH','TH','held_HH','held_TH'):
  phone=s.split('_')[-1];rr=[r for r in D['rows']if r['split']==s and r['role']==0]
  target_position[s]=dict(origins=len(rr),families=len({r['family']for r in rr}),position=dict(collections.Counter('initial'if r['parts'][r['body_index']][0]==phone else'final'if r['parts'][r['body_index']][-1]==phone else'medial'for r in rr)))
 out=dict(target_position=target_position,target_presence={s:dict(target_n=sum(i==0 for i,h in v),target_present=sum(i==0 and h for i,h in v),foil_n=sum(i==1 for i,h in v),foil_contains=sum(i==1 and h for i,h in v))for s,v in target_contract.items()},new_support=new_support,piper={s:dict(n=len(v),strict=sum(v))for s,v in g.items()},piper_mismatch=mismatch,kitten={s:dict(pairs=len(v),same_ids=sum(x['ids_equal']for x in v),equal_token_length=sum(x['token_lengths_equal']for x in v),one_phone=sum(x['nominal_diff']==1 for x in v))for s,v in same.items()},scope='Strict nominal body IPA normalized stress/length, flap and dialect variants retained not filtered. Kitten direct phoneme recipe; not independent phone truth.')
 (P/'frontend-receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
