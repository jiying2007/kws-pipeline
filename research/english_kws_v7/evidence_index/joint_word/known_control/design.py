"""Cross extension presence, following onset, carrier and synthesis root; juncture stratum."""
import json,sys
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent
F=[
 ('walk','walked','W AO1 K','W AO1 K T','today','T AH0 D EY1','T'),
 ('grab','grabbed','G R AE1 B','G R AE1 B D','down','D AW1 N','D'),
 ('clip','clips','K L IH1 P','K L IH1 P S','soon','S UW1 N','S'),
 ('bag','bags','B AE1 G','B AE1 G Z','zero','Z IH1 R OW0','Z'),
 ('want','wanted','W AA1 N T','W AA1 N T IH0 D','inside','IH0 N S AY1 D','IH0 D'),
 ('wish','wishes','W IH1 SH','W IH1 SH IH0 Z','inside','IH0 N S AY1 D','IH0 Z')]
J0=[('grey','tie','G R EY1','T AY1','great','eye','G R EY1 T','AY1'),('play','taught','P L EY1','T AO1 T','plate','ought','P L EY1 T','AO1 T')]
C=[(['repeat'],['thanks'],['R IH0 P IY1 T'],['TH AE1 NG K S']),(['would','you','say'],['once'],['W UH1 D','Y UW1','S EY1'],['W AH1 N S'])]
roots=[('piper','621'),('kitten','eleanor')];rows=[];fam=[]
for i,(a,b,x,y,n,np,suf)in enumerate(F):
 u,v=x.split(),y.split();assert v[:len(u)]==u and v[len(u):]==suf.split()
 fam.append(dict(family=i,kind='extension',words=[a,b],phones=[u,v],extension=suf,followers=['over',n],follower_phones=['OW1 V ER0',np]))
 for root,voice in roots:
  for carrier,(pre,post,pp,sp)in enumerate(C):
   for onset,(follow,fph)in enumerate((('over','OW1 V ER0'),(n,np))):
    for role,(word,ph)in enumerate(((a,u),(b,v))):
     parts=[q.split()for q in pp]+[ph,fph.split()]+[q.split()for q in sp]
     rows.append(dict(i=len(rows),family=i,kind='extension',role=role,root=root,source=root+'-'+voice,carrier=carrier,onset=onset,body=word,follower=follow,words=pre+[word,follow]+post,body_index=len(pre),parts=parts,expected=' '.join(pre+[word,follow]+post),phones=sum(parts,[])))
for ii,(a,n,x,np,b,m,y,mp)in enumerate([]):
 i=6+ii;u=x.split()+np.split();v=y.split()+mp.split();assert u==v
 fam.append(dict(family=i,kind='juncture',words=[a,b],followers=[n,m],parts=[[x.split(),np.split()],[y.split(),mp.split()]],chain=u))
 for root,voice in roots:
  for carrier,(pre,post,pp,sp)in enumerate(C):
   for role,(word,follow,ph,fph)in enumerate(((a,n,x,np),(b,m,y,mp))):
    parts=[q.split()for q in pp]+[ph.split(),fph.split()]+[q.split()for q in sp]
    rows.append(dict(i=len(rows),family=i,kind='juncture',role=role,root=root,source=root+'-'+voice,carrier=carrier,onset=-1,body=word,follower=follow,words=pre+[word,follow]+post,body_index=len(pre),parts=parts,expected=' '.join(pre+[word,follow]+post),phones=sum(parts,[])))
assert len(rows)==96
(P/'design.json').write_text(json.dumps(dict(rows=rows,families=fam,scope='New held ordinary extension 96 origins, crossed root/carrier/follower/role, no target or training. Shared TTS roots, different voice IDs/carriers from TRAIN.'),indent=2)+'\n')
print('origins',len(rows))
