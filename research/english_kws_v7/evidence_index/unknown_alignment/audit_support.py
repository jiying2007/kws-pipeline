"""Decompose teacher support failures without changing frozen admission rules."""
from pathlib import Path
import sys,json,collections,hashlib
import numpy as np
from alignment import align
from local_model import PHONES
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1277_joint'))
from timit_contract import phones
J=lambda x:json.loads(x.read_text())
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
def main():
 d=J(P/'manifest.json');rmap={r['key']:r for r in d['rows']};t=J(P/'teacher.json');a=P/'teacher-post.npz'
 if sha(a)!=t['posterior_archive_sha']:raise ValueError('archive')
 Z=np.load(a);V=J(R/'v1277_joint/timit/vocab.json');nuisance=[V[k]for k in ('[PAD]','bcl','dcl','gcl','kcl','pcl','tcl','h#','pau','epi','|')]
 count=collections.defaultdict(collections.Counter);phones_count=collections.defaultdict(collections.Counter)
 for tr in t['rows']:
  r=rmap[tr['key']];p=Z[r['key']]
  if H(p)!=tr['post_sha']:raise ValueError('post')
  s,e=r['body_span'];ph=r['parts'][tr['body_index']];labels=[PHONES.index(v.rstrip('012'))for v in ph];m=[(a,b,c)for a,b,c in r['marks']if a>=s-1e-5 and b<=e+1e-5];C=count[r['root']];C['all']+=1
  if not r['qualified'][tr['body_index']] or [c for _,_,c in m]!=labels:C['unqualified']+=1;continue
  center=200+320*np.arange(len(p));keep=(center>=s-1280)&(center<e+1280);center=center[keep];p=p[keep];q=[V[v]for v in phones(ph)]
  allow=np.stack([(center>=a-1280)&(center<b+1280)for a,b,c in m],1);lp,g,empty=align(p,q,nuisance,allow);direct=np.exp(p[:,q]);mx=np.max(np.where(allow,direct,0),axis=0)
  C['no_path']+=int(g is None);C['no_ref_vs_nuisance']+=int(lp<=empty);C['any_weak_phone']+=int(np.min(mx)<.2);C['both_fail']+=int(lp<=empty and np.min(mx)<.2)
  C['admitted']+=int(g is not None and lp>empty and np.min(mx)>=.2)
  for ph0,v in zip(ph,mx):
   cc=phones_count[r['root']+'|'+ph0.rstrip('012')];cc['total']+=1;cc['weak']+=int(v<.2)
  if g is not None:
   for i,(a,b,c) in enumerate(m):
    if np.sum(g[:,i])>0:
     peak=center[int(np.argmax(g[:,i]))];C['state_peak_total']+=1;C['outside_nominal']+=int(not a<=peak<b)
 (P/'support-aggregate.json').write_text(json.dumps(dict(groups=count,phone_support=phones_count),indent=2)+'\n');print(dict(count))
if __name__=='__main__':main()
