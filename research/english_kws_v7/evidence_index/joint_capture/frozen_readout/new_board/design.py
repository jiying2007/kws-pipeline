"""New ordinary families relative to V1320/V1321 only; contrast triphone seen/novel, including longer-prefix foils."""
import json
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent
J=lambda p:json.load(open(p));train=J(R/'v1320_grounded/design.json');check=J(R/'v1321_sequence/design.json');norm=lambda p:p.rstrip('012')
F=[('VB','vet','bet','V EH1 T','B EH1 T'),('VB','veil','bail','V EY1 L','B EY1 L'),('RM','ray','may','R EY1','M EY1'),('RM','rain','main','R EY1 N','M EY1 N'),('RM','rum','mum','R AH1 M','M AH1 M')]
C=[(['read','the','word'],['again'],['R IY1 D','DH AH0','W ER1 D'],['AH0 G EH1 N']),(['say','that','word'],['today'],['S EY1','DH AE1 T','W ER1 D'],['T AH0 D EY1'])]
tp=set();vocab=set()
for r in train['rows']:
 q=[norm(p)for p in r['phones']];tp.update(tuple(q[i:i+3])for i in range(len(q)-2));vocab.update(q)
old={tuple(norm(p)for p in r['parts'][r['body_index']])for d in (train,check)for r in d['rows']}
rows=[];fam=[]
for i,(contrast,a,b,x,y)in enumerate(F):
 u,v=x.split(),y.split();assert len(u)==len(v)and sum(a!=b for a,b in zip(u,v))==1
 assert tuple(map(norm,u))not in old and tuple(map(norm,v))not in old
 covered=[('D',norm(z[0]),norm(z[1]))in tp for z in (u,v)]
 assert covered[0]==covered[1]
 fam.append(dict(family=i,contrast=contrast,words=[a,b],phones=[u,v],covered=covered[0],prefix_group='ray-rain'if i in (2,3)else None))
 for root,voice in [('piper','612'),('kitten','eleanor')]:
  source=root+'-'+voice
  assert source not in {r['source']for r in train['rows']}
  for ci,(pre,suf,pp,sp)in enumerate(C):
   for role,body in enumerate((u,v)):
    word=(a,b)[role];foil=(b,a)[role];words=pre+[word]+suf;parts=[x.split()for x in pp]+[body]+[x.split()for x in sp];phones=sum(parts,[])
    assert set(map(norm,phones))<=vocab
    rows.append(dict(i=len(rows),family=i,contrast=contrast,role=role,root=root,source=source,carrier=ci,words=words,expected=' '.join(words),foil=' '.join(pre+[foil]+suf),body=word,foil_body=foil,body_index=len(pre),parts=parts,phones=phones,selected_for_mask=False,covered=covered[0]))
assert len(rows)==40
(P/'design.json').write_text(json.dumps(dict(families=fam,rows=rows,scope='New ordinary paired words relative to inspected V1320/V1321 family set only. Two roots, one speaker each unseen in task TRAIN (Kitten previously CHECK exposed). Triphone coverage nominal; different lexical tails confounded. Ray/rain and may/main form true phonetic-prefix family, separate negatives after distinguishable continuation. Not final independent target gate.'),indent=2)+'\n')
