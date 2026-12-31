"""New ordinary-word families; shared carriers, paired roles, two roots and two voices each."""
import json
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent
F=[
('VB','very','berry','V EH1 R IY0','B EH1 R IY0'),
('VB','vanish','banish','V AE1 N IH0 SH','B AE1 N IH0 SH'),
('RM','race','mace','R EY1 S','M EY1 S'),
('RM','rash','mash','R AE1 SH','M AE1 SH'),
('SZ','sue','zoo','S UW1','Z UW1'),
('SZ','sewn','zone','S OW1 N','Z OW1 N')]
C=[(['please','say','the','word'],['again'],['P L IY1 Z','S EY1','DH AH0','W ER1 D'],['AH0 G EH1 N']),
   (['please','repeat','the','word'],['now'],['P L IY1 Z','R IH0 P IY1 T','DH AH0','W ER1 D'],['N AW1'])]
old=set()
for p in ['v1317_new_roots/design.json','v1318_landmarks/design.json','v1319_lexical/design.json']:
 for r in json.load(open(R/p))['rows']:old.add(tuple(r['parts'][1]))
rows=[];fam=[]
for i,(contrast,a,b,x,y) in enumerate(F):
 u,v=x.split(),y.split();assert len(u)==len(v) and sum(a!=b for a,b in zip(u,v))==1 and tuple(u)not in old and tuple(v)not in old
 fam.append(dict(family=i,contrast=contrast,words=[a,b],phones=[u,v]))
 for root,voice in [('piper','608'),('piper','609'),('kitten','edith'),('kitten','otis')]:
  for ci,(pre,suf,pp,sp)in enumerate(C):
   for role,body in enumerate((u,v)):
    word=(a,b)[role];foil=(b,a)[role];words=pre+[word]+suf;parts=[x.split()for x in pp]+[body]+[x.split()for x in sp]
    rows.append(dict(i=len(rows),family=i,contrast=contrast,role=role,root=root,source=root+'-'+voice,carrier=ci,words=words,expected=' '.join(words),foil=' '.join(pre+[foil]+suf),body=word,foil_body=foil,body_index=len(pre),parts=parts,phones=sum(parts,[]),selected_for_mask=(voice in ('608','edith')and ci==0)))
assert len(rows)==96 and sum(r['selected_for_mask']for r in rows)==24
(P/'design.json').write_text(json.dumps(dict(families=fam,rows=rows,scope='New phone bodies relative to inspected V1317/18/19, not full history guarantee. Two TTS model roots; Piper current text/ID API, Kitten explicit native phoneme graph; frontends differ. 24 preselected mask sources no observer filtering.'),indent=2)+'\n')
