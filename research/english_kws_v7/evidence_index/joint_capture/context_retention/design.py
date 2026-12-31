"""Paired whole-path trigram coverage without any complete held path in training."""
import json
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent
J=lambda p:json.load(open(p));norm=lambda p:p.rstrip('012')
F=[
 ('onset','VB','vend','bend','V EH1 N D','B EH1 N D'),
 ('onset','RM','rent','meant','R EH1 N T','M EH1 N T'),
 ('full','VB','tender','sender','T EH1 N D ER0','S EH1 N D ER0'),
 ('full','RM','dental','lentil','D EH1 N T AH0 L','L EH1 N T AH0 L'),
 ('control','VB','tended','mended','T EH1 N D IH0 D','M EH1 N D IH0 D'),
 ('control','RM','dented','scented','D EH1 N T IH0 D','S EH1 N T IH0 D'),
 ('held','VB','vendor','bender','V EH1 N D ER0','B EH1 N D ER0'),
 ('held','RM','rental','mental','R EH1 N T AH0 L','M EH1 N T AH0 L'),
]
C=[(['now','say'],['again'],['N AW1','S EY1'],['AH0 G EH1 N']),(['please'],['today'],['P L IY1 Z'],['T AH0 D EY1'])]
base=J(R/'v1320_grounded/design.json');vocab={norm(a)for r in base['rows']for a in r['phones']}
rows=[];fam=[]
for i,(split,contrast,a,b,x,y)in enumerate(F):
 u,v=x.split(),y.split();assert len(u)==len(v)and sum(a!=b for a,b in zip(u,v))==1
 fam.append(dict(family=i,split=split,contrast=contrast,words=[a,b],phones=[u,v]))
 voices=[('piper','608'),('piper','609'),('kitten','edith'),('kitten','otis')]if split!='held'else [('piper','611'),('piper','613'),('kitten','eleanor'),('kitten','frank')]
 for root,voice in voices:
  source=root+'-'+voice
  for ci,(pre,suf,pp,sp)in enumerate(C):
   for role,body in enumerate((u,v)):
    word=(a,b)[role];foil=(b,a)[role];words=pre+[word]+suf;parts=[q.split()for q in pp]+[body]+[q.split()for q in sp];phones=sum(parts,[])
    assert set(map(norm,phones))<=vocab
    rows.append(dict(i=len(rows),split=split,family=i,contrast=contrast,role=role,root=root,source=source,carrier=ci,words=words,expected=' '.join(words),foil=' '.join(pre+[foil]+suf),body=word,foil_body=foil,body_index=len(pre),parts=parts,phones=phones,selected_for_mask=False))
def templates(rr):
 return list({(r['family'],r['role'],r['carrier']):r for r in rr}.values())
def grams(rr,n):
 return {tuple(map(norm,r['phones'][i:i+n]))for r in templates(rr)for i in range(len(r['phones'])-n+1)}
contexts={name:base['rows']+[r for r in rows if r['split']in ('onset',name)] for name in ('full','control')}
cov=[]
for r in templates([r for r in rows if r['split']=='held']):
 y=list(map(norm,r['phones']));a=sum(len(p)for p in r['parts'][:r['body_index']]);b=a+len(r['parts'][r['body_index']]);q=tuple(y[a:b]);z={}
 for arm,rs in contexts.items():
  g=grams(rs,3);inside=[tuple(y[i:i+3])in g for i in range(a,b-2)]
  assert q not in grams(rs,len(q)),(arm,q)
  z[arm]=dict(left=tuple(y[a-1:a+2])in g,internal=sum(inside),n=len(inside),right=tuple(y[b-2:b+1])in g)
  if arm=='full':assert all(inside) and z[arm]['left'] and z[arm]['right'],(r,z)
  else:assert not all(inside),(r,z)
 cov.append(dict(family=r['family'],role=r['role'],carrier=r['carrier'],coverage=z))
assert len(rows)==128 and len(cov)==8
(P/'design.json').write_text(json.dumps(dict(families=fam,rows=rows,coverage=cov,scope='Matched prospective full trigram coverage vs alternate tail; both arms have same onset, equal pair budget. Held word paths forbidden anywhere in TRAIN sentences. Two ordinary lexical families; lexical composition and length differences remain confounds.'),indent=2)+'\n')
print(cov)
