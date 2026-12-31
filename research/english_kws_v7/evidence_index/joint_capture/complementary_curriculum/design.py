"""Prospective complementary coverage pilot, eight disjoint families, one frozen held board."""
import json
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent
J=lambda p:json.load(open(p));norm=lambda p:p.rstrip('012')
# Exactly one VB and one RM, 4+3 body phones per addition, same sources and carriers.
# Two distinct held families per intervention. Carrier last phoneme EY or Z, rather than the old fixed D.
F=[
 ('A','VB','vent','bent','V EH1 N T','B EH1 N T','A'),
 ('A','RM','rug','mug','R AH1 G','M AH1 G','A'),
 ('B','VB','volt','bolt','V OW1 L T','B OW1 L T','B'),
 ('B','RM','reel','meal','R IY1 L','M IY1 L','B'),
 ('held','VB','vest','best','V EH1 S T','B EH1 S T','A'),
 ('held','RM','rush','mush','R AH1 SH','M AH1 SH','A'),
 ('held','VB','vote','boat','V OW1 T','B OW1 T','B'),
 ('held','RM','reed','mead','R IY1 D','M IY1 D','B'),
]
C=[(['now','say'],['again'],['N AW1','S EY1'],['AH0 G EH1 N']),(['please'],['today'],['P L IY1 Z'],['T AH0 D EY1'])]
old={tuple(map(norm,r['parts'][r['body_index']]))for n in ('v1320_grounded','v1321_sequence','v1322_new_board')for r in J(R/n/'design.json')['rows']}
base=J(R/'v1320_grounded/design.json');vocab={norm(a)for r in base['rows']for a in r['phones']}
rows=[];fam=[];paths=set()
for i,(split,contrast,a,b,x,y,support)in enumerate(F):
 u,v=x.split(),y.split();assert len(u)==len(v)and sum(a!=b for a,b in zip(u,v))==1
 for q in (u,v):
  key=tuple(map(norm,q));assert key not in old and key not in paths;paths.add(key)
 fam.append(dict(family=i,split=split,contrast=contrast,words=[a,b],phones=[u,v],support=support))
 voices=[('piper','608'),('piper','609'),('kitten','edith'),('kitten','otis')]if split!='held'else [('piper','610'),('piper','612'),('kitten','eleanor'),('kitten','frank')]
 for root,voice in voices:
  source=root+'-'+voice
  for ci,(pre,suf,pp,sp)in enumerate(C):
   for role,body in enumerate((u,v)):
    word=(a,b)[role];foil=(b,a)[role];words=pre+[word]+suf;parts=[q.split()for q in pp]+[body]+[q.split()for q in sp];phones=sum(parts,[])
    assert set(map(norm,phones))<=vocab
    rows.append(dict(i=len(rows),split=split,support=support,family=i,contrast=contrast,role=role,root=root,source=source,carrier=ci,words=words,expected=' '.join(words),foil=' '.join(pre+[foil]+suf),body=word,foil_body=foil,body_index=len(pre),parts=parts,phones=phones,selected_for_mask=False))
assert len(rows)==128 and sum(r['split']=='A'for r in rows)==32 and sum(r['split']=='B'for r in rows)==32
def templates(rr):
 return list({(r['family'],r['role'],r['carrier']):r for r in rr}.values())
def grams(rr,n):
 return {tuple(map(norm,r['phones'][i:i+n]))for r in templates(rr)for i in range(len(r['phones'])-n+1)}
contexts={name:{n:grams(base['rows']+( [r for r in rows if r['split']==name] if name!='base' else []),n)for n in (2,3)}for name in ('base','A','B')}
cov=[]
for r in templates([r for r in rows if r['split']=='held']):
 y=list(map(norm,r['phones']));a=sum(len(p)for p in r['parts'][:r['body_index']]);b=a+len(r['parts'][r['body_index']])
 g=tuple(y[a-1:a+2]);assert (g in contexts[r['support']][3]) and g not in contexts['B'if r['support']=='A'else 'A'][3] and g not in contexts['base'][3]
 z={}
 for arm,sets in contexts.items():
  z[arm]=dict(onset=g in sets[3],internal_bigrams=sum(tuple(y[i:i+2])in sets[2] for i in range(a,b-1)),internal_bigram_n=b-a-1,internal_trigrams=sum(tuple(y[i:i+3])in sets[3]for i in range(a,b-2)),internal_trigram_n=b-a-2,tail_bigram=tuple(y[b-2:b])in sets[2],right_boundary=tuple(y[b-2:b+1])in sets[3])
 cov.append(dict(family=r['family'],role=r['role'],carrier=r['carrier'],support=r['support'],contexts=z))
(P/'design.json').write_text(json.dumps(dict(families=fam,rows=rows,coverage=cov,scope='Complementary nominal context support, 32/32 new training originals and 64 held originals; bodies disjoint from V1320/V1321/V1322, train speakers old, held disjoint from task TRAIN; all synthetic, two roots shared, no product gate.'),indent=2)+'\n')
print('design',len(rows),'contexts',len(cov))
