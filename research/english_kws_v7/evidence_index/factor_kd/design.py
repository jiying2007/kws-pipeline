"""Prospective ordinary lexical board: full sequences not in inspected prior panels."""
import json
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;J=lambda p:json.load(open(p));norm=lambda p:p.rstrip('012')
F=[('VB','vane','bane','V EY1 N','B EY1 N'),('RM','rude','mood','R UW1 D','M UW1 D')]
C=[(['now','say'],['today'],['N AW1','S EY1'],['T AH0 D EY1']),(['tell','me'],['again'],['T EH1 L','M IY1'],['AH0 G EH1 N'])]
old=[J(R/f/'design.json')for f in ('v1320_grounded','v1321_sequence','v1321_transfer_pilot','v1322_new_board','v1323_curriculum','v1323_tail_support','v1324_context') if (R/f/'design.json').exists()]
vocab={norm(a)for r in old[0]['rows']for a in r['phones']}
priorpaths=[tuple(map(norm,r['phones']))for d in old for r in d['rows']]
priorwords={str(r.get('body','')).lower()for d in old for r in d['rows']}
rows=[];fam=[]
for i,(contrast,a,b,x,y)in enumerate(F):
 u,v=x.split(),y.split();assert len(u)==len(v) and sum(a!=b for a,b in zip(u,v))==1
 for w,q in [(a,u),(b,v)]:
  assert w not in priorwords;qq=tuple(map(norm,q));assert not any(qq==t[j:j+len(qq)]for t in priorpaths for j in range(len(t)-len(qq)+1)),w
 fam.append(dict(family=i,split='held',contrast=contrast,words=[a,b],phones=[u,v]))
 for root,voice in [('piper','610'),('piper','612'),('kitten','eleanor'),('kitten','frank')]:
  for ci,(pre,suf,pp,sp)in enumerate(C):
   for role,body in enumerate((u,v)):
    w=(a,b)[role];foil=(b,a)[role];words=pre+[w]+suf;parts=[q.split()for q in pp]+[body]+[q.split()for q in sp];phones=sum(parts,[])
    assert set(map(norm,phones))<=vocab,set(map(norm,phones))-vocab
    rows.append(dict(i=len(rows),split='held',family=i,contrast=contrast,role=role,root=root,source=root+'-'+voice,carrier=ci,words=words,expected=' '.join(words),foil=' '.join(pre+[foil]+suf),body=w,foil_body=foil,body_index=len(pre),parts=parts,phones=phones,selected_for_mask=False))
assert len(rows)==32
(P/'design.json').write_text(json.dumps(dict(families=fam,rows=rows,scope='New ordinary word paths absent in inspected prior boards; shared TTS roots and some previously exposed voices, not independent renderer. No target words.'),indent=2)+'\n')
