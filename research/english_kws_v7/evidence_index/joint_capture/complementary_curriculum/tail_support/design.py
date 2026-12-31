"""Additional matched tail support for one held family per complementary arm, frozen before evaluation."""
import json
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;J=lambda p:json.load(open(p));norm=lambda p:p.rstrip('012')
D=J(R/'v1323_curriculum/design.json');base=J(R/'v1320_grounded/design.json')
old={tuple(map(norm,r['parts'][r['body_index']]))for n in ('v1320_grounded','v1321_sequence','v1322_new_board','v1323_curriculum')for r in J(R/n/'design.json')['rows']}
F=[(8,'A','lush','gush','L AH1 SH','G AH1 SH',5),(9,'B','note','dote','N OW1 T','D OW1 T',6)]
C=[(['now','say'],['again'],['N AW1','S EY1'],['AH0 G EH1 N']),(['please'],['today'],['P L IY1 Z'],['T AH0 D EY1'])]
rows=[];fam=[]
for i,s,a,b,x,y,target in F:
 u,v=x.split(),y.split();assert len(u)==len(v)==3 and u[1:]==v[1:] and u[0]!=v[0]
 fam.append(dict(family=i,split=s,contrast='tail_support',words=[a,b],phones=[u,v],support=s,held_family=target))
 for q in (u,v):assert tuple(map(norm,q))not in old
 for root,voice in [('piper','608'),('piper','609'),('kitten','edith'),('kitten','otis')]:
  for ci,(pre,suf,pp,sp)in enumerate(C):
   for role,body in enumerate((u,v)):
    word=(a,b)[role];foil=(b,a)[role];parts=[p.split()for p in pp]+[body]+[p.split()for p in sp];words=pre+[word]+suf
    rows.append(dict(i=len(rows),split=s,support=s,family=i,contrast='tail_support',role=role,root=root,source=root+'-'+voice,carrier=ci,words=words,expected=' '.join(words),foil=' '.join(pre+[foil]+suf),body=word,foil_body=foil,body_index=len(pre),parts=parts,phones=sum(parts,[]),selected_for_mask=False))
assert len(rows)==32
def uniq(rr):return list({(r['family'],r['role'],r['carrier']):r for r in rr}.values())
def grams(rr,n):return {tuple(map(norm,r['phones'][i:i+n]))for r in uniq(rr)for i in range(len(r['phones'])-n+1)}
sets={name:{n:grams(base['rows']+[r for r in D['rows']+rows if r['split']==name],n)for n in (2,3)}for name in ('base','A','B')}
cov=[]
for r in uniq([r for r in D['rows']if r['split']=='held']):
 p=list(map(norm,r['phones']));a=sum(map(len,r['parts'][:r['body_index']]));b=a+len(r['parts'][r['body_index']]);on=tuple(p[a-1:a+2]);tail=tuple(p[b-2:b]);boundary=tuple(p[b-2:b+1])
 c={arm:dict(onset=on in v[3],tail_bigram=tail in v[2],right_boundary=boundary in v[3],internal_bigrams=sum(tuple(p[i:i+2])in v[2]for i in range(a,b-1)),internal_bigram_n=b-a-1,internal_trigrams=sum(tuple(p[i:i+3])in v[3]for i in range(a,b-2)),internal_trigram_n=b-a-2)for arm,v in sets.items()}
 assert c[r['support']]['onset'] and not c['B'if r['support']=='A'else 'A']['onset']
 if r['family']in (5,6):assert c[r['support']]['tail_bigram'] and c[r['support']]['right_boundary']
 cov.append(dict(family=r['family'],role=r['role'],carrier=r['carrier'],support=r['support'],contexts=c))
(P/'design.json').write_text(json.dumps(dict(families=fam,rows=rows,coverage=cov,scope='Prospective additional 16 originals per arm, equal phone count, nominal tail + right boundary coverage for one held family per arm. Other held family has onset-only support; no held path/voice training.'),indent=2)+'\n')
print('tail-support design',len(rows),len(cov))
