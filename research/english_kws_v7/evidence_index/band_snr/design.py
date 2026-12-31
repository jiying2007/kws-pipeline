"""Prospective ordinary HH/TH lexical board for spectral interventions."""
import json,sys
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1325_vocab_migration'))
from vocab_migration import encode,normalized_phone
J=lambda p:json.load(open(p));n=lambda p:tuple(normalized_phone(x)for x in p)
F=[('held_HH','heel','feel','HH IY1 L','F IY1 L'),('held_HH','hate','late','HH EY1 T','L EY1 T'),('held_TH','thief','leaf','TH IY1 F','L IY1 F'),('held_TH','teeth','tease','T IY1 TH','T IY1 Z')]
C=[(['tell','me'],['again'],['T EH1 L','M IY1'],['AH0 G EH1 N']),(['please'],['now'],['P L IY1 Z'],['N AW1'])]
D=J(R/'v1327_context_diversity/design.json');vocab=D['new_vocab'];prior=[]
for f in ('v1320_grounded','v1321_sequence','v1321_transfer_pilot','v1322_new_board','v1323_curriculum','v1323_tail_support','v1324_context','v1325_factor_kd','v1326_broad_phone','v1327_context_diversity'):prior+=J(R/f/'design.json')['rows']
priorpaths=[n(r['phones'])for r in prior];priorwords={str(r.get('body','')).lower()for r in prior}
rows=[];fam=[]
for i,(s,a,b,x,y)in enumerate(F):
 u,v=x.split(),y.split();assert len(u)==len(v) and sum(x!=y for x,y in zip(n(u),n(v)))==1
 for w,z in [(a,u),(b,v)]:
  q=n(z);assert w not in priorwords,w
  assert not any(q==t[j:j+len(q)]for t in priorpaths for j in range(len(t)-len(q)+1)),w
 fam.append(dict(family=i,split=s,words=[a,b],phones=[u,v]))
 for root,voice in [('piper','610'),('kitten','frank')]:
  for ci,(pre,suf,pp,sp)in enumerate(C):
   for role,body in enumerate((u,v)):
    w=(a,b)[role];foil=(b,a)[role];parts=[q.split()for q in pp]+[body]+[q.split()for q in sp];phones=sum(parts,[]);encode(phones,vocab)
    rows.append(dict(i=len(rows),split=s,family=i,role=role,root=root,source=root+'-'+voice,carrier=ci,words=pre+[w]+suf,expected=' '.join(pre+[w]+suf),foil=' '.join(pre+[foil]+suf),body=w,foil_body=foil,body_index=len(pre),parts=parts,phones=phones,selected_for_mask=False))
assert len(rows)==32
(P/'design.json').write_text(json.dumps(dict(families=fam,rows=rows,new_vocab=vocab,scope='New ordinary held full paths absent inspected prior transcripts; two shared roots, held voices disjoint current task training voices, previously exposed in other diagnostic boards.'),indent=2)+'\n')
print('new held',len(rows))
