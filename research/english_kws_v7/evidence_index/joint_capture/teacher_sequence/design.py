"""Held CHECK same phone inventory, new lexical families/voices/sequences relative to V1320 TRAIN."""
import json
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent
F=[
('VB','gavel','gabble','G AE1 V AH0 L','G AE1 B AH0 L'),
('VB','ravel','rabble','R AE1 V AH0 L','R AE1 B AH0 L'),
('RM','road','mode','R OW1 D','M OW1 D'),
('SZ','suit','zoot','S UW1 T','Z UW1 T')]
# Phone-controlled ordinary words including uncommon zoot. Two role families gavel/ravel share rhyme.
C=[(['now','say','the','word'],['again'],['N AW1','S EY1','DH AH0','W ER1 D'],['AH0 G EH1 N']),
   (['read','the','word'],['today'],['R IY1 D','DH AH0','W ER1 D'],['T AH0 D EY1'])]
train=json.load(open(R/'v1320_grounded/design.json'));old={tuple(r['parts'][r['body_index']])for r in train['rows']};vocab={p.rstrip('012')for r in train['rows']for p in r['phones']}
voices={r['source']for r in train['rows']};rows=[];fam=[]
for i,(contrast,a,b,x,y)in enumerate(F):
 u,v=x.split(),y.split();assert len(u)==len(v)and sum(a!=b for a,b in zip(u,v))==1 and tuple(u)not in old and tuple(v)not in old
 fam.append(dict(family=i,contrast=contrast,words=[a,b],phones=[u,v]))
 for root,voice in [('piper','610'),('piper','611'),('kitten','eleanor'),('kitten','frank')]:
  source=root+'-'+voice;assert source not in voices
  for ci,(pre,suf,pp,sp)in enumerate(C):
   for role,body in enumerate((u,v)):
    word=(a,b)[role];foil=(b,a)[role];words=pre+[word]+suf;parts=[x.split()for x in pp]+[body]+[x.split()for x in sp]
    phones=sum(parts,[]);assert {p.rstrip('012')for p in phones}<=vocab
    rows.append(dict(i=len(rows),family=i,contrast=contrast,role=role,root=root,source=source,carrier=ci,words=words,expected=' '.join(words),foil=' '.join(pre+[foil]+suf),body=word,foil_body=foil,body_index=len(pre),parts=parts,phones=phones,selected_for_mask=False,selected_for_prefix=voice in ('610','eleanor')and ci==0))
assert len(rows)==64 and sum(r['selected_for_prefix']for r in rows)==16
(P/'design.json').write_text(json.dumps(dict(families=fam,rows=rows,scope='CHECK families, speaker IDs, complete phrases disjoint from V1320 TRAIN only; prior historical exposures outside inspected train not ruled out. Same two engines, different frontends, ordinary phone control including less-common zoot. No actual target words.'),indent=2)+'\n')
