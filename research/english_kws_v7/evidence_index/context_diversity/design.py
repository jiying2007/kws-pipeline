"""Prospective HH/TH context diversity, all 39 phones retained."""
import json,sys,collections
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1325_vocab_migration'))
from vocab_migration import PHONES,normalized_phone,encode
from manifest_coverage import coverage
J=lambda p:json.load(open(p));n=lambda p:tuple(normalized_phone(x)for x in p)
F=[
 ('HH','heat','seat','HH IY1 T','S IY1 T'),
 ('HH','high','tie','HH AY1','T AY1'),
 ('HH','hint','mint','HH IH1 N T','M IH1 N T'),
 ('HH','behave','believe','B IH0 HH EY1 V','B IH0 L IY1 V'),
 ('TH','thumb','bum','TH AH1 M','B AH1 M'),
 ('TH','thrice','price','TH R AY1 S','P R AY1 S'),
 ('TH','birth','bird','B ER1 TH','B ER1 D'),
 ('TH','method','medal','M EH1 TH AH0 D','M EH1 D AH0 L'),
 ('TH','author','offer','AO1 TH ER0','AO1 F ER0'),
 ('TH','path','pass','P AE1 TH','P AE1 S'),
 ('other','keep','deep','K IY1 P','D IY1 P'),
 ('other','ride','tide','R AY1 D','T AY1 D'),
 ('other','sight','light','S AY1 T','L AY1 T'),
 ('other','sinned','pinned','S IH1 N D','P IH1 N D'),
 ('other','binder','minder','B AY1 N D ER0','M AY1 N D ER0'),
 ('other','pump','jump','P AH1 M P','JH AH1 M P'),
 ('other','dry','try','D R AY1','T R AY1'),
 ('other','arrive','alive','AH0 R AY1 V','AH0 L AY1 V'),
 ('other','verse','verb','V ER1 S','V ER1 B'),
 ('other','work','word','W ER1 K','W ER1 D'),
 ('held_HH','heap','leap','HH IY1 P','L IY1 P'),
 ('held_HH','hide','side','HH AY1 D','S AY1 D'),
 ('held_HH','hinder','cinder','HH IH1 N D ER0','S IH1 N D ER0'),
 ('held_TH','thump','bump','TH AH1 M P','B AH1 M P'),
 ('held_TH','thrive','drive','TH R AY1 V','D R AY1 V'),
 ('held_TH','worth','worse','W ER1 TH','W ER1 S'),
]
Ctrain=[(['now','say'],['again'],['N AW1','S EY1'],['AH0 G EH1 N']),(['please'],['today'],['P L IY1 Z'],['T AH0 D EY1'])]
Cheld=[(['tell','me'],['today'],['T EH1 L','M IY1'],['T AH0 D EY1']),(['now','say'],['please'],['N AW1','S EY1'],['P L IY1 Z'])]
D=J(R/'v1326_broad_phone/design.json');vocab=D['new_vocab'];old=D['old_vocab'];rows=[];fam=[];prior=[]
for f in ('v1320_grounded','v1321_sequence','v1321_transfer_pilot','v1322_new_board','v1323_curriculum','v1323_tail_support','v1324_context','v1325_factor_kd','v1326_broad_phone'):prior+=J(R/f/'design.json')['rows']
for i,(s,a,b,x,y)in enumerate(F):
 u,v=x.split(),y.split();assert len(u)==len(v) and n(u)!=n(v)
 if s in ('HH','TH'):assert n(u).count(s)==1 and s not in n(v)
 if s=='other':assert not set(n(u)+n(v))&{'HH','TH'}
 fam.append(dict(family=i,split=s,words=[a,b],phones=[u,v]))
 voices=[('piper','608'),('kitten','edith')]if not s.startswith('held')else [('piper','613'),('kitten','eleanor')]
 for root,voice in voices:
  for ci,(pre,suf,pp,sp)in enumerate(Cheld if s.startswith('held')else Ctrain):
   for role,body in enumerate((u,v)):
    w=(a,b)[role];foil=(b,a)[role];parts=[q.split()for q in pp]+[body]+[q.split()for q in sp];phones=sum(parts,[]);encode(phones,vocab)
    rows.append(dict(i=len(rows),split=s,family=i,role=role,root=root,source=root+'-'+voice,carrier=ci,words=pre+[w]+suf,expected=' '.join(pre+[w]+suf),foil=' '.join(pre+[foil]+suf),body=w,foil_body=foil,body_index=len(pre),parts=parts,phones=phones,selected_for_mask=False))
train=[r for r in rows if not r['split'].startswith('held')];held=[r for r in rows if r['split'].startswith('held')];seen=[n(r['phones'])for r in train+prior];old_words={str(r.get('body','')).lower()for r in prior}
for r in held:
 w=r['body'];q=n(r['parts'][r['body_index']]);assert w not in old_words,w
 assert not any(q==z[j:j+len(q)]for z in seen for j in range(len(z)-len(q)+1)),w
assert len(rows)==208
base=J(R/'v1320_grounded/design.json')['rows'];br=[r for r in D['rows']if r['split']=='broad']
report={}
for split in ('held_HH','held_TH'):
 h=[r for r in held if r['split']==split]
 for a,t in [('repeat',base+br),('diverse',base+br+train)]:
  z=coverage([dict(r,split='train')for r in t]+[dict(r,split='held')for r in h]);report[a+'|'+split]=z
(P/'design.json').write_text(json.dumps(dict(families=fam,rows=rows,coverage=report,old_vocab=old,new_vocab=vocab,scope='Balanced HH/TH target role exposures; context lexical families differ, length and novel phonetic contexts not pure single-factor intervention. Same roots, new held physical rows and disjoint task training voices.'),indent=2)+'\n')
print({k:v['transfer']for k,v in report.items()})
