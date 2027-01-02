"""Matched repeated/diverse family admission, canonical full path with carrier-only AX rule."""
import sys,json,re,collections,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1373_factorial'))
from train_margin import ids
from train_margin import J,sha
def ref(r):
 pre=ids([x for part in r['pre_phones']for x in part]);q=ids(r['qs'][r['role']]);post=ids([x for part in r['post_phones']for x in part]);return pre,q,post
def full_native(r):
 pre,q,post=ref(r);expected=pre+q+post
 actual=tuple(int(v[2])for v in r['marks'])
 if r['root']=='flite':
  target=r['words'][r['role']]
  try:actual=ids([('AH'if sym.upper()=='AX' and w!=target else sym.upper())for _,_,sym,w in r['segment_receipt']if w is not None])
  except ValueError:return False
 return actual==expected
def main():
 rec=[];stats={};families=collections.defaultdict(set)
 for rt in ('piper','kitten','flite'):
  d=J(P/rt/'check-manifest.json');o=J(P/rt/'observer-receipt.json');obs={r['key']:r for r in o['rows']};assert sha(P/rt/'check-audio.npz')==d['audio_sha']
  by=collections.defaultdict(list)
  for r in d['rows']:
   if r['condition']!='clean':continue
   w=obs[r['pcm_key']];assert r['pcm_sha']==w['pcm_sha'];fulltext=re.findall('[a-z]+',w['decoded'].lower())==re.findall('[a-z]+',r['input_text'].lower())
   native=full_native(r);row=dict(root=rt,split=r['split'],family=r['family'],source=r['source'],panel=r['panel'],role=r['role'],pair=r['pair'],phrase_pos=r['phrase_pos'],body_native=r['qualified'],full_native=native,word_observer=w['expected_only'],full_observer=fulltext,admitted=r['qualified']and native and fulltext)
   rec.append(row);by[r['family']].append(row)
  for fam,rr in by.items():
   assert len(rr)==4
   if rr[0]['split']=='TRAIN' and all(r['admitted']for r in rr):families[rt].add(fam)
  for split in ('TRAIN','CAL','LOCKED'):
   for panel in ('repeat','diverse','familiar','novel'):
    rr=[r for r in rec if (r['root'],r['split'],r['panel'])==(rt,split,panel)]
    if rr:stats['|'.join((rt,split,panel))]=dict(roles=len(rr),**{k:sum(r[k]for r in rr)for k in ('body_native','full_native','word_observer','full_observer','admitted')})
 result=dict(scope='native whole path and independent clean observer full text; all 4 roles/contexts admission; not pronunciation truth',stats=stats,train_matched={k:sorted(v)for k,v in families.items()},matched_counts={k:len(v)for k,v in families.items()})
 (P/'admission-aggregate.json').write_text(json.dumps(result,indent=2)+'\n');(P/'private-admission.json').write_text(json.dumps(rec,separators=(',',':'))+'\n');print(result,flush=True)
if __name__=='__main__':main()
