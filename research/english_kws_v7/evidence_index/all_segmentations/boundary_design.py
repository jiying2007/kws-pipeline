"""New clean ordinary base/inflection waveform fixtures for whole-word boundary."""
import json
from pathlib import Path
P=Path(__file__).resolve().parent/'boundary'
F=[('choke','choked','CH OW1 K','CH OW1 K T'),('joke','joked','JH OW1 K','JH OW1 K T'),('tuck','tucked','T AH1 K','T AH1 K T'),('duck','ducked','D AH1 K','D AH1 K T')]
C=[(['please','say'],['now'],['P L IY1 Z','S EY1'],['N AW1']),(['tell','me'],['again'],['T EH1 L','M IY1'],['AH0 G EH1 N'])]
rows=[]
for i,(a,b,x,y)in enumerate(F):
 for root,voice in [('piper','614'),('kitten','edith')]:
  for ci,(pre,suf,pp,sp)in enumerate(C):
   for role,(w,ph)in enumerate(((a,x),(b,y))):
    parts=[v.split()for v in pp]+[ph.split()]+[v.split()for v in sp]
    rows.append(dict(i=len(rows),split='EXPOSED_BOUNDARY',family=i,role=role,kind='pos'if role==0 else'negative',root=root,source=root+'-'+voice,carrier=ci,words=pre+[w]+suf,expected=' '.join(pre+[w]+suf),body=w,query=a,body_index=len(pre),parts=parts,phones=sum(parts,[])))
assert len(rows)==32
(P/'design.json').write_text(json.dumps(dict(rows=rows),indent=2)+'\n')
