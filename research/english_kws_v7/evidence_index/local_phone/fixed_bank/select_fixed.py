"""Freeze an ordinary two-phrase dedicated bank, synthetic-only, fixed contexts and negative strata."""
import json,cmudict,collections
from pathlib import Path
P=Path(__file__).resolve().parent;D=cmudict.dict()
PHRASES=[('green light',0,'positive'),('blue moon',1,'positive'),('green night',-1,'same_prefix'),('blue noon',-1,'same_prefix'),('green moon',-1,'cross_mix'),('blue light',-1,'cross_mix'),('red chair',-1,'easy'),('black stone',-1,'easy'),('that one',-1,'carrier_only')]
T={'TRAIN':[('', 'comes first'),('say','twice'),('please repeat','')],'CAL':[('', 'sounds clear'),('mention','now'),('please choose','')],'LOCKED':[('', 'works well'),('write','here'),('now pronounce','')]}
VOICES={'piper':{'TRAIN':['673','674'],'CAL':['675'],'LOCKED':['677']},'kitten':{'TRAIN':['edith','frank'],'CAL':['otis'],'LOCKED':['eleanor']},'flite':{'TRAIN':['rms','kal16'],'CAL':['slt'],'LOCKED':['awb']}}
def phones(s):return [D[w][0]for w in s.split()]
def norm(q):return tuple(x.rstrip('012')for a in q for x in a)
def main():
 bank=[norm(phones(x))for x,y,z in PHRASES if y>=0];rows=[]
 for rt,v in VOICES.items():
  for sp,ts in T.items():
   for voice in v[sp]:
    for ctx,(pre,post) in enumerate(ts):
     for body,label,stratum in PHRASES:
      p=phones(pre);b=phones(body);q=phones(post);full=norm(p+b+q)
      for i,target in enumerate(bank):
       hits=[j for j in range(len(full)-len(target)+1)if full[j:j+len(target)]==target]
       assert hits==([len(norm(p))]if i==label else []),(pre,body,post,label,hits)
      rows.append(dict(root=rt,split=sp,voice=voice,ctx=ctx,pre=pre,post=post,body=body,label=label,stratum=stratum,parts=p+b+q,body_start=len(p),body_words=len(b),phrase=' '.join((pre+' '+body+' '+post).split())+'.'))
 assert len(rows)==324
 (P/'selection.json').write_text(json.dumps(dict(scope='ordinary fixed bank, no actual wake-word audio or human training',bank=bank,phrases=PHRASES,templates=T,rows=rows),indent=2)+'\n');print(len(rows),collections.Counter(r['split']for r in rows))
if __name__=='__main__':main()
