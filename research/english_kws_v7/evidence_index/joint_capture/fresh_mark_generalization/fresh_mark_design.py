"""New to V1308/V1310 families, fixed no-fit challenge; explicit normative phone paths."""
from pathlib import Path
import json
P=Path(__file__).resolve().parent;R=P.parent
families=[
('VB','vote','boat','V OW1 T','B OW1 T'),('VB','vane','bane','V EY1 N','B EY1 N'),('VB','vigor','bigger','V IH1 G ER0','B IH1 G ER0'),('VB','vow','bough','V AW1','B AW1'),
('RM','rake','make','R EY1 K','M EY1 K'),('RM','rate','mate','R EY1 T','M EY1 T'),('RM','rind','mind','R AY1 N D','M AY1 N D'),('RM','root','moot','R UW1 T','M UW1 T'),
('SZ','seal','zeal','S IY1 L','Z IY1 L'),('SZ','sip','zip','S IH1 P','Z IH1 P'),('SZ','rice','rise','R AY1 S','R AY1 Z'),('SZ','loose','lose','L UW1 S','L UW1 Z')]
C=[('R IH0 P IY1 T','W AH1 N S'),('T EH1 L M IY0','T AH0 D EY1')]
old=set()
for d in ('v1308_pairs','v1310_kitten'):
 for r in json.load(open(R/d/'renders.json'))['rows']:old.add(tuple(r['parts'][1]))
rows=[];fam=[]
for i,(contrast,a,b,x,y) in enumerate(families):
 u,v=x.split(),y.split();j=[k for k,(a0,b0)in enumerate(zip(u,v))if a0!=b0];assert len(u)==len(v)and len(j)==1 and tuple(u)not in old and tuple(v)not in old
 assert (u[j[0]],v[j[0]])==tuple(contrast)
 fam.append(dict(family=i,contrast=contrast,words=[a,b],body=[u,v],critical=j[0]))
 for root,voice in [('kitten','edith'),('kitten','frank'),('piper','600'),('piper','601')]:
  for c,(p,s)in enumerate(C):
   for role,w in enumerate((u,v)):
    parts=[p.split(),w,s.split()];rows.append(dict(i=len(rows),family=i,part='confirm',role=role,contrast=contrast,source=root+'-'+voice,carrier=c,parts=parts,phones=sum(parts,[]),critical=len(parts[0])+j[0]))
(P/'design.json').write_text(json.dumps(dict(families=fam,rows=rows,scope='Fixed no-fit ordinary lexical paths new to V1308/V1310, not claimed full-history unseen. Two new carrier contexts crossed both roles and voices; Kitten voices previously exposed; Piper 600/601 fresh to inspected recent panel. No user targets.'),indent=2)+'\n')
