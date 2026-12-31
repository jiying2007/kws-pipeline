"""Fresh held 39-phone ordinary lexical board, no target words."""
import json,sys
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1325_vocab_migration'))
from vocab_migration import encode,normalized_phone
J=lambda p:json.load(open(p));n=lambda p:tuple(normalized_phone(x)for x in p)
F=[('held_HH','hook','look','HH UH1 K','L UH1 K'),('held_HH','hair','fair','HH EH1 R','F EH1 R'),('held_HH','hose','rose','HH OW1 Z','R OW1 Z'),('held_TH','thank','tank','TH AE1 NG K','T AE1 NG K'),('held_TH','throne','drone','TH R OW1 N','D R OW1 N'),('held_TH','wreath','reef','R IY1 TH','R IY1 F')]
C=[(['tell','me'],['now'],['T EH1 L','M IY1'],['N AW1']),(['now','say'],['again'],['N AW1','S EY1'],['AH0 G EH1 N'])]
D=J(R/'v1328_band_snr/design.json');vocab=D['new_vocab'];prior=[]
for f in ('v1320_grounded','v1321_sequence','v1321_transfer_pilot','v1322_new_board','v1323_curriculum','v1323_tail_support','v1324_context','v1325_factor_kd','v1326_broad_phone','v1327_context_diversity','v1328_band_snr'):prior+=J(R/f/'design.json')['rows']
priorpaths=[n(r['phones'])for r in prior];priorwords={str(r.get('body','')).lower()for r in prior};rows=[];fam=[]
for i,(s,a,b,x,y)in enumerate(F):
 u,v=x.split(),y.split();assert len(u)==len(v) and sum(x!=y for x,y in zip(n(u),n(v)))==1
 for w,z in [(a,u),(b,v)]:
  q=n(z);assert w not in priorwords,w
  assert not any(q==t[j:j+len(q)]for t in priorpaths for j in range(len(t)-len(q)+1)),w
 fam.append(dict(family=i,split=s,words=[a,b],phones=[u,v]))
 for root,voice in [('piper','611'),('kitten','eleanor')]:
  for ci,(pre,suf,pp,sp)in enumerate(C):
   for role,body in enumerate((u,v)):
    w=(a,b)[role];foil=(b,a)[role];parts=[q.split()for q in pp]+[body]+[q.split()for q in sp];phones=sum(parts,[]);encode(phones,vocab)
    rows.append(dict(i=len(rows),split=s,family=i,role=role,root=root,source=root+'-'+voice,carrier=ci,words=pre+[w]+suf,expected=' '.join(pre+[w]+suf),foil=' '.join(pre+[foil]+suf),body=w,foil_body=foil,body_index=len(pre),parts=parts,phones=phones,selected_for_mask=False))
assert len(rows)==48
(P/'design.json').write_text(json.dumps(dict(families=fam,rows=rows,new_vocab=vocab,scope='Fresh complete ordinary held paths absent all inspected prior sentences. Two shared TTS roots, held voices disjoint current TRAIN sources but previously exposed.'),indent=2)+'\n')
print('new held',len(rows))
