"""Predeclared ordinary V/B phonetic families, no target words. Split by family."""
import json
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent
# Phone-control words include uncommon lexical items, not claims of observed natural pronunciation.
F=[
('fit','initial','van','ban','V AE1 N','B AE1 N'),
('fit','initial','vest','best','V EH1 S T','B EH1 S T'),
('cal','initial','veer','beer','V IH1 R','B IH1 R'),
('check','initial','vat','bat','V AE1 T','B AE1 T'),
('check','initial','vase','base','V EY1 S','B EY1 S'),
('check','initial','vent','bent','V EH1 N T','B EH1 N T'),
('fit','medial','fiver','fiber','F AY1 V ER0','F AY1 B ER0'),
('fit','medial','hovel','hobble','HH AA1 V AH0 L','HH AA1 B AH0 L'),
('cal','medial','lover','lubber','L AH1 V ER0','L AH1 B ER0'),
('check','medial','liver','libber','L IH1 V ER0','L IH1 B ER0'),
('check','medial','caver','caber','K EY1 V ER0','K EY1 B ER0'),
('check','medial','loaves','lobes','L OW1 V Z','L OW1 B Z')]
C=[('S EY1','N AW1'),('P L IY1 Z T R AY1','AH0 G EH1 N')]
old=set()
for d,f in [('v1308_pairs','renders.json'),('v1310_kitten','renders.json'),('v1317_new_roots','design.json')]:
 for r in json.load(open(R/d/f))['rows']:old.add(tuple(r['parts'][1]))
rows=[];fam=[]
for i,(part,pos,a,b,x,y) in enumerate(F):
 u,v=x.split(),y.split();j=[k for k,(a0,b0)in enumerate(zip(u,v))if a0!=b0];assert len(u)==len(v)and len(j)==1 and (u[j[0]],v[j[0]])==('V','B') and tuple(u)not in old and tuple(v)not in old
 assert (j[0]==0)==(pos=='initial')
 fam.append(dict(family=i,part=part,position=pos,words=[a,b],body=[u,v],critical=j[0]))
 voices=[('kitten','edith'),('kitten','frank'),('piper','602'),('piper','603')] if part!='check' else [('kitten','eleanor'),('kitten','otis'),('piper','604'),('piper','605')]
 for root,voice in voices:
  for c,(p,s)in enumerate(C):
   for role,w in enumerate((u,v)):
    parts=[p.split(),w,s.split()];rows.append(dict(i=len(rows),family=i,part=part,position=pos,role=role,contrast='VB',source=root+'-'+voice,carrier=c,parts=parts,phones=sum(parts,[]),critical=len(parts[0])+j[0]))
assert len(rows)==192
for a,b in [('fit','cal'),('fit','check'),('cal','check')]:
 assert not {r['family']for r in rows if r['part']==a}&{r['family']for r in rows if r['part']==b}
(P/'design.json').write_text(json.dumps(dict(families=fam,rows=rows,scope='New relative to three inspected boards; two engines shared across splits, CHECK voices and families disjoint from FIT/CAL, both position strata crossed contexts and roots. Position is a lexical stratum, not pure intervention.'),indent=2)+'\n')
