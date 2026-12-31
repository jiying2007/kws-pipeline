"""Fixed ordinary synthetic curriculum, old-phone shared vs broad 39-phone."""
import json,sys,collections
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1325_vocab_migration'))
from vocab_migration import PHONES,normalized_phone,encode,expand
from manifest_coverage import coverage
J=lambda p:json.load(open(p));n=lambda p:tuple(normalized_phone(x)for x in p)
F=[
 ('broad','father','rather','F AA1 DH ER0','R AE1 DH ER0'),
 ('broad','choice','voice','CH OY1 S','V OY1 S'),
 ('broad','judge','dutch','JH AH1 JH','D AH1 CH'),
 ('broad','king','sing','K IH1 NG','S IH1 NG'),
 ('broad','book','cook','B UH1 K','K UH1 K'),
 ('broad','thin','fin','TH IH1 N','F IH1 N'),
 ('broad','height','night','HH AY1 T','N AY1 T'),
 ('broad','vision','mission','V IH1 ZH AH0 N','M IH1 SH AH0 N'),
 ('broad','yawn','dawn','Y AO1 N','D AO1 N'),
 ('shared','ram','lamb','R AE1 M','L AE1 M'),
 ('shared','map','mat','M AE1 P','M AE1 T'),
 ('shared','mess','less','M EH1 S','L EH1 S'),
 ('shared','well','bell','W EH1 L','B EH1 L'),
 ('shared','rope','robe','R OW1 P','R OW1 B'),
 ('shared','deem','beam','D IY1 M','B IY1 M'),
 ('shared','mole','bowl','M OW1 L','B OW1 L'),
 ('shared','rattle','battle','R AE1 T AH0 L','B AE1 T AH0 L'),
 ('shared','rest','zest','R EH1 S T','Z EH1 S T'),
 ('held_broad','faint','paint','F EY1 N T','P EY1 N T'),
 ('held_broad','coin','join','K OY1 N','JH OY1 N'),
 ('held_broad','thick','tick','TH IH1 K','T IH1 K'),
 ('held_broad','hill','mill','HH IH1 L','M IH1 L'),
 ('held_shared','roast','most','R OW1 S T','M OW1 S T'),
 ('held_shared','rave','wave','R EY1 V','W EY1 V'),
 ('held_shared','rib','bib','R IH1 B','B IH1 B'),
 ('held_shared','red','bed','R EH1 D','B EH1 D'),
 ('held_broad_extension','kings','sings','K IH1 NG Z','S IH1 NG Z'),
 ('held_shared_extension','maps','mats','M AE1 P S','M AE1 T S'),
]
Ctrain=[(['now','say'],['again'],['N AW1','S EY1'],['AH0 G EH1 N']),(['please'],['today'],['P L IY1 Z'],['T AH0 D EY1'])]
Cheld=[(['tell','me'],['today'],['T EH1 L','M IY1'],['T AH0 D EY1']),(['now','say'],['please'],['N AW1','S EY1'],['P L IY1 Z'])]
prior=[]
for f in ('v1320_grounded','v1321_sequence','v1321_transfer_pilot','v1322_new_board','v1323_curriculum','v1323_tail_support','v1324_context','v1325_factor_kd'):
 prior+=J(R/f/'design.json')['rows']
old=['<blank>']+sorted({q for r in J(R/'v1320_grounded/design.json')['rows']for q in n(r['phones'])})
vocab=expand(old);rows=[];fam=[]
for i,(s,a,b,x,y)in enumerate(F):
 u,v=x.split(),y.split();assert len(u)==len(v) and n(u)!=n(v)
 if s in ('shared','held_shared'):assert set(n(u)+n(v))<=set(old)
 fam.append(dict(family=i,split=s,words=[a,b],phones=[u,v]))
 voices=[('piper','608'),('kitten','edith')]if not s.startswith('held')else [('piper','612'),('kitten','frank')]
 for root,voice in voices:
  for ci,(pre,suf,pp,sp)in enumerate(Cheld if s.startswith('held')else Ctrain):
   for role,body in enumerate((u,v)):
    w=(a,b)[role];foil=(b,a)[role];parts=[q.split()for q in pp]+[body]+[q.split()for q in sp];phones=sum(parts,[]);encode(phones,vocab)
    rows.append(dict(i=len(rows),split=s,family=i,role=role,root=root,source=root+'-'+voice,carrier=ci,words=pre+[w]+suf,expected=' '.join(pre+[w]+suf),foil=' '.join(pre+[foil]+suf),body=w,foil_body=foil,body_index=len(pre),parts=parts,phones=phones,selected_for_mask=False))
train=[r for r in rows if not r['split'].startswith('held')];held=[r for r in rows if r['split'].startswith('held')];seen=[n(r['phones'])for r in train+prior];old_words={str(r.get('body','')).lower()for r in prior}
for r in held:
 w=r['body'];q=n(r['parts'][r['body_index']]);assert w not in old_words,w
 assert not any(q==z[j:j+len(q)]for z in seen for j in range(len(z)-len(q)+1)),w
assert len(rows)==224
d=coverage([dict(r,split='held'if r['split'].startswith('held')else'train')for r in rows]+[dict(r,split='train')for r in J(R/'v1320_grounded/design.json')['rows']])
assert set(d['train']['all_phones'])==set(PHONES)
d2=coverage([dict(r,split=r['split'])for r in rows])
(P/'design.json').write_text(json.dumps(dict(families=fam,rows=rows,coverage=d,split_coverage=d2,old_vocab=old,new_vocab=vocab,scope='Two synth roots, TRAIN and held voice separation for new corpus only. Historical encoder/roots exposed. Broad/shared matched paired origins, differing lexical content/phone counts; not pure inventory intervention.'),indent=2)+'\n')
print('rows',len(rows),'coverage',d,'split', {k:v['origins']for k,v in d2.items()})
