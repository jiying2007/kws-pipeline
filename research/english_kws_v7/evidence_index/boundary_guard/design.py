"""Frozen fresh ordinary queries, suffix foils and unrelated negatives."""
import json,glob,sys
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1325_vocab_migration'));from vocab_migration import encode
J=lambda p:json.load(open(p))
F=[
 ('CAL','pack','back','P AE1 K','B AE1 K','packed','backed','P AE1 K T','B AE1 K T'),
 ('CAL','pike','bike','P AY1 K','B AY1 K','pikes','bikes','P AY1 K S','B AY1 K S'),
 ('CAL','cane','gain','K EY1 N','G EY1 N','canes','gains','K EY1 N Z','G EY1 N Z'),
 ('CAL','bus','buzz','B AH1 S','B AH1 Z','buses','buzzes','B AH1 S IH0 Z','B AH1 Z IH0 Z'),
 ('CHECK','dime','time','D AY1 M','T AY1 M','dimes','times','D AY1 M Z','T AY1 M Z'),
 ('CHECK','town','down','T AW1 N','D AW1 N','towns','downs','T AW1 N Z','D AW1 N Z'),
 ('CHECK','pale','bale','P EY1 L','B EY1 L','pales','bales','P EY1 L Z','B EY1 L Z'),
 ('CHECK','face','phase','F EY1 S','F EY1 Z','faced','phased','F EY1 S T','F EY1 Z D')]
N={'CAL':[('mitten','M IH1 T AH0 N'),('corn','K AO1 R N'),('spoon','S P UW1 N'),('glove','G L AH1 V')],'CHECK':[('brick','B R IH1 K'),('leaf','L IY1 F'),('rope','R OW1 P'),('desk','D EH1 S K')]}
C={'CAL':[(['please','say'],['today'],['P L IY1 Z','S EY1'],['T AH0 D EY1']),(['say'],['clearly'],['S EY1'],['K L IH1 R L IY0'])],'CHECK':[(['can','you','say'],['now'],['K AE1 N','Y UW1','S EY1'],['N AW1']),(['repeat'],['please'],['R IH0 P IY1 T'],['P L IY1 Z'])]}
vocab=J(R/'v1329_native_tdt/design.json')['new_vocab'];rows=[];fam=[];prior=set()
for p in R.glob('v13*/design.json'):
 if p.parent==P:continue
 try:prior.update(r.get('body','')for r in J(p)['rows'])
 except (KeyError,TypeError):pass
for i,(s,a,b,x,y,c,d,u,v)in enumerate(F):
 assert all(w not in prior for w in (a,b)),(a,b)
 fam.append(dict(family=i,split=s,queries=[a,b],extensions={a:c,b:d},items=[(a,x,'pos',a,0),(b,y,'pos',b,1),(c,u,'suffix',a,0),(d,v,'suffix',b,1)]))
for s,neg in N.items():
 for j,(w,ph)in enumerate(neg):fam.append(dict(family=8+(s=='CHECK')*4+j,split=s,queries=[],extensions={},items=[(w,ph,'unrelated','',0)]))
for f in fam:
 split=f['split'];ci=f['family']%2;pre,suf,pp,sp=C[split][ci];voices=[('piper','615'),('kitten','eleanor')]if split=='CAL'else[('piper','616'),('kitten','edith')]
 for root,voice in voices:
  for w,phone,kind,q,role in f['items']:
   body=phone.split();parts=[v.split()for v in pp]+[body]+[v.split()for v in sp];phones=sum(parts,[]);encode(phones,vocab)
   rows.append(dict(i=len(rows),split=split,family=f['family'],role=role,kind=kind,query=q,root=root,source=root+'-'+voice,carrier=ci,words=pre+[w]+suf,expected=' '.join(pre+[w]+suf),body=w,body_index=len(pre),parts=parts,phones=phones))
assert len(rows)==80
(P/'design.json').write_text(json.dumps(dict(families=fam,rows=rows,new_vocab=vocab,scope='Disjoint new lexical families, carrier sets and voice IDs per split, shared roots and past-exposed Kitten voices; family parity selects carrier, balanced not crossed.'),indent=2)+'\n')
print('origins',len(rows))
