"""Predeclared lexical board, factorial official/text versus explicit phones and BOS pad."""
import json
from pathlib import Path
P=Path(__file__).resolve().parent
F=[
('VB','vote','boat','V OW1 T','B OW1 T'),
('VB','van','ban','V AE1 N','B AE1 N'),
('VB','fiver','fiber','F AY1 V ER0','F AY1 B ER0'),
('VB','vowels','bowels','V AW1 AH0 L Z','B AW1 AH0 L Z'),
('RM','rail','mail','R EY1 L','M EY1 L'),
('SZ','sip','zip','S IH1 P','Z IH1 P')]
C=[('say','now','S EY1','N AW1'),('repeat','please','R IH0 P IY1 T','P L IY1 Z')]
rows=[];fam=[]
for i,(contrast,a,b,x,y)in enumerate(F):
 u,v=x.split(),y.split();assert len(u)==len(v) and sum(a!=b for a,b in zip(u,v))==1
 fam.append(dict(family=i,contrast=contrast,words=[a,b],phones=[u,v]))
 for sid in (606,607):
  for ci,(p,s,pp,sp)in enumerate(C):
   for role,body in enumerate((u,v)):
    word=(a,b)[role];foil=(b,a)[role];words=[p,word,s];rows.append(dict(i=len(rows),family=i,contrast=contrast,role=role,source=str(sid),carrier=ci,words=words,expected=' '.join(words),foil=' '.join([p,foil,s]),body=word,foil_body=foil,parts=[pp.split(),body,sp.split()]))
assert len(rows)==48
(P/'design.json').write_text(json.dumps(dict(families=fam,rows=rows,scope='Previously used and new ordinary families: no target audio, no training. New voices 606/607 relative to V1317/1318. Factorial same model graph, four deterministic frontends.'),indent=2)+'\n')
