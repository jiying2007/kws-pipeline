"""Joint ordered-path / foil diagnostics on frozen synthetic TRAIN posteriors.
No model fitting, no thresholds changed. Same query positions, geometry and prior."""
from pathlib import Path
import sys,json,hashlib,collections
import numpy as np
from interval import normalized,feasible
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1342_unknown_alignment';sys.path.insert(0,str(R/'v1277_joint'))
from timit_contract import phones
J=lambda p:json.loads(p.read_text())
# Fixed explicit, acoustically distinct vowel substitution table (native TIMIT token space).
FOIL={'aa':'ae','ae':'eh','ah':'ae','ao':'ow','aw':'ow','ax':'ih','ay':'ey','eh':'ih','er':'ah','ey':'eh','ih':'iy','iy':'ih','ow':'uh','oy':'ow','uh':'uw','uw':'uh'}
def main():
 d=J(B/'manifest.json');rr={r['key']:r for r in d['rows']};t=J(B/'teacher.json');A=B/'teacher-post.npz';V=J(R/'v1277_joint/timit/vocab.json')
 sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
 if sha(A)!=t['posterior_archive_sha']:raise ValueError('archive')
 Z=np.load(A);Q=J(B/'alignment-audit.json');qmap={r['key']:r for r in Q['rows']};out=collections.defaultdict(collections.Counter);diag=[];pairs=collections.defaultdict(dict)
 for tr in t['rows']:
  r=rr[tr['key']];post=Z[r['key']]
  if r['split']!='TRAIN' or r['condition']!='clean' or hashlib.sha256(post.tobytes()).hexdigest()!=tr['post_sha']:raise ValueError('row')
  if qmap[r['key']]['reason']=='unqualified':continue
  s,e=r['body_span'];p=phones(r['parts'][tr['body_index']]);mark=[m for m in r['marks']if m[0]>=s-1e-5 and m[1]<=e+1e-5]
  if len(mark)!=len(p):raise ValueError('mark')
  # A single predeclared first vowel substitution; reverse control requires distinct sequence.
  idx=next((i for i,x in enumerate(p)if x in FOIL),None)
  if idx is None:continue
  f=list(p);f[idx]=FOIL[p[idx]]
  ref=[V[x]for x in p];foil=[V[x]for x in f];rev=ref[::-1]
  clock=200+320*np.arange(len(post));prob=np.exp(post)
  # Compare original <=80ms to wider diagnostic and strict body-only control.
  for name,pad,bodypad in [('80',1280,1280),('160',2560,2560),('240',3840,3840),('160_body_only',2560,0)]:
   keep=(clock>=s-bodypad)&(clock<e+bodypad);center=clock[keep];z=prob[keep];allow=np.stack([(center>=lo-pad)&(center<hi+pad)for lo,hi,_ in mark]);co=out[r['root']+'|'+name];co['rows']+=1
   if not len(center):co['no_path']+=1;continue
   def score(ids):
    pp=z[:,ids].T
    odds=np.log(np.maximum(pp,1e-30))-np.log(np.maximum(1-pp,1e-30))
    ns,norm=normalized(odds,allow)
    return dict(score=ns,log_count=norm if np.isfinite(norm)else None,feasible=feasible(allow&(pp>=.2)))
   a,b,c=score(ref),score(foil),score(rev)
   if a['log_count']!=b['log_count'] or a['log_count']!=c['log_count']:raise ValueError('prior parity')
   co['no_path']+=int(a['score']is None);co['ref_feasible']+=int(a['feasible']);co['foil_feasible']+=int(b['feasible']);co['ref_only_feasible']+=int(a['feasible']and not b['feasible'])
   if a['score']is not None:
    co['ref_wins_foil']+=int(a['score']>b['score']);co['ref_wins_reverse']+=int(a['score']>c['score']and ref!=rev);co['ref_positive']+=int(a['score']>0);co['ref_positive_only']+=int(a['score']>0 and b['score']<=0)
   record=dict(key=r['key'],pair=r['pair'],root=r['root'],band=name,ref=a,foil=b,reverse=c,vowel=p[idx],sub=f[idx]);diag.append(record);pairs[(r['pair'],name)][r['root']]=record
 matched=collections.defaultdict(collections.Counter)
 for (_,name),val in pairs.items():
  if set(val)!= {'piper','kitten'}:continue
  c=matched[name];c['pairs']+=1
  for root,rec in val.items():
   c[root+'_ref_feasible']+=int(rec['ref']['feasible']);c[root+'_foil_feasible']+=int(rec['foil']['feasible'])
  c['both_ref_feasible']+=int(all(v['ref']['feasible']for v in val.values()))
 result=dict(scope='Frozen TRAIN whole monotonic position evidence, same geometry ref/foil/reverse. Log-mean-exp log odds under uniform admissible placement prior; not calibrated acoustic probability, no runtime',groups=out,paired=matched,source_sha=sha(A))
 (P/'sequence-aggregate.json').write_text(json.dumps(result,indent=2)+'\n');(P/'sequence-receipt.json').write_text(json.dumps(diag,separators=(',',':'))+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
