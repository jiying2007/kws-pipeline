"""New CAL/CHECK ordinary-word lexical groups with shared, held-out synthetic roots/voices."""
import json,glob,sys
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1325_vocab_migration'))
from vocab_migration import encode,normalized_phone
J=lambda p:json.load(open(p))
F=[
 ('CAL','coat','goat','K OW1 T','G OW1 T'),('CAL','seal','zeal','S IY1 L','Z IY1 L'),('CAL','bill','pill','B IH1 L','P IH1 L'),('CAL','fine','vine','F AY1 N','V AY1 N'),
 ('CHECK','cap','cab','K AE1 P','K AE1 B'),('CHECK','joke','choke','JH OW1 K','CH OW1 K'),('CHECK','rice','rise','R AY1 S','R AY1 Z'),('CHECK','tuck','duck','T AH1 K','D AH1 K')]
N={'CAL':[('lamp','L AE1 M P'),('pond','P AA1 N D'),('snail','S N EY1 L'),('mug','M AH1 G')],'CHECK':[('bench','B EH1 N CH'),('cloud','K L AW1 D'),('drum','D R AH1 M'),('flag','F L AE1 G')]}
C=[(['please','say'],['now'],['P L IY1 Z','S EY1'],['N AW1']),(['tell','me'],['again'],['T EH1 L','M IY1'],['AH0 G EH1 N'])]
D=J(R/'v1329_native_tdt/design.json');vocab=D['new_vocab'];rows=[];fam=[];priorwords=set();priorpaths=[]
for f in R.glob('v13*/design.json'):
 if f.parent==P:continue
 try:
  for r in J(f)['rows']:
   priorwords.add(r.get('body',''))
   if 'phones'in r:priorpaths.append(tuple(normalized_phone(x)for x in r['phones']))
 except (KeyError,TypeError):pass
for i,(split,a,b,x,y) in enumerate(F):
 u,v=x.split(),y.split();assert len(u)==len(v)and sum(normalized_phone(a)!=normalized_phone(b)for a,b in zip(u,v))==1
 fam.append(dict(family=i,split=split,words=[a,b],phones=[u,v]))
 for w,z in [(a,u),(b,v)]:assert w not in priorwords,w
for split,neg in N.items():
 for j,(w,ph) in enumerate(neg):fam.append(dict(family=8+(split=='CHECK')*4+j,split=split,words=[w],phones=[ph.split()]))
for f in fam:
 i=f['family'];split=f['split'];voices=[('piper','612'),('kitten','otis')]if split=='CAL'else[('piper','613'),('kitten','frank')]
 for root,voice in voices:
  for ci,(pre,suf,pp,sp)in enumerate(C):
   for role,(w,body)in enumerate(zip(f['words'],f['phones'])):
    parts=[q.split()for q in pp]+[body]+[q.split()for q in sp];phones=sum(parts,[]);encode(phones,vocab)
    rows.append(dict(i=len(rows),split=split,family=i,role=role,kind='pos'if i<8 else'negative',root=root,source=root+'-'+voice,carrier=ci,words=pre+[w]+suf,expected=' '.join(pre+[w]+suf),body=w,body_index=len(pre),parts=parts,phones=phones,prior_body_subpath=any(tuple(normalized_phone(x)for x in body)==q[j:j+len(body)]for q in priorpaths for j in range(len(q)-len(body)+1))))
assert len(rows)==96
(P/'design.json').write_text(json.dumps(dict(families=fam,rows=rows,new_vocab=vocab,scope='CAL/CHECK disjoint lexical families and voices; shared two synthesis roots, previously exposed voices possible. No target wake words.'),indent=2)+'\n')
print('new origins',len(rows),'body subpath overlap',sorted({r['body']for r in rows if r['prior_body_subpath']}))
