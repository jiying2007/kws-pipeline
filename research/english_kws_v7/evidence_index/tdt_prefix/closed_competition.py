"""12 named fixed paths; not open-set probability, no calibration or tuning."""
import collections,json,sys,time
from pathlib import Path
import numpy as np
from lattice import exact_mass,logsoftmax,token_path
P=Path(__file__).resolve().parent;V=P.parent/'v1329_native_tdt';sys.path.insert(0,str(V))
from native import NativeTDT,H,sha
J=lambda p:json.load(open(p))
def main():
 D=J(P/'receipt.json');M=J(V/'tdt-feature-receipt.json');assert sha(V/'tdt-features.npz')==M['archive_sha']==D['cache_sha'];z=np.load(V/'tdt-features.npz');meta={r['id']:r for r in M['rows']}
 m=NativeTDT(2);zero=np.zeros((2,1,640),np.float32);d0,s0=m._dec(m.blank,(zero,zero.copy()));PRED={}
 for pre in ('tell me','now say'):
  d,s=d0,s0
  for tok in token_path(pre,m.tokens,m.blank):d,s=m._dec(tok,s)
  PRED[pre]={}
  for w,path in D['word_paths'].items():
   a,b=d,s;ds=[a]
   for tok in path:a,b=m._dec(tok,b);ds.append(a)
   PRED[pre][w]=ds
 calls=0;out=[]
 for r in D['rows']:
  pre=['tell me','now say'][r['carrier']];a,b=r['window']
  for role,i in enumerate(r['ids']):
   h=z[i];assert H(h)==meta[i]['encoded_sha'];cols={};masses={};old=r['masses'][str(role)][pre]
   for w,ds in PRED[pre].items():
    for d in ds:
     k=H(d)
     if k not in cols:
      cols[k]=np.stack([m.j.run(None,dict(encoder_outputs=h[t][None,:,None].copy(),decoder_outputs=d))[0].reshape(-1)for t in range(a,b)]);calls+=b-a
    l=np.stack([cols[H(d)]for d in ds],axis=1);tl=logsoftmax(l[:,:,:1025]);dl=logsoftmax(l[:,:,1025:]);mass=exact_mass(tl,dl,D['word_paths'][w],m.blank,tuple(range(5)));masses[w]=mass
    if w in old:assert mass==old[w]['final_blank']
   own=r['words'][role];foil=r['words'][1-role];empty=old['empty']['final_blank'];assert all(np.isfinite(v)for v in masses.values());rnk=1+sum(v>=masses[own]for w,v in masses.items()if w!=own)
   out.append(dict(id=i,condition=r['condition'],dataset=r['dataset'],pair=r['pair'],role=role,root=r['root'],own=own,foil=foil,rank=rnk,empty=empty,masses=masses,foreign_over_empty=sum(v>empty for w,v in masses.items()if w not in (own,foil)),own_over_empty=masses[own]>empty))
 groups=collections.defaultdict(list)
 for o in out:
  for k in (o['condition'],o['condition']+'|'+o['dataset'],o['condition']+'|'+o['root']):groups[k].append(o)
 res={}
 for k,rr in groups.items():
  pares=collections.defaultdict(list)
  for o in rr:pares[o['dataset'],o['pair']].append(o['rank']==1 and o['own_over_empty'])
  res[k]=dict(n=len(rr),top1=sum(o['rank']==1 for o in rr),top1_and_empty=sum(o['rank']==1 and o['own_over_empty']for o in rr),pair_complete=sum(all(v)for v in pares.values()),any_foreign_over_empty=sum(o['foreign_over_empty']>0 for o in rr),foreign_over_empty=sum(o['foreign_over_empty']for o in rr))
 (P/'competition-receipt.json').write_text(json.dumps(dict(rows=out,joiner_calls=calls),indent=2,allow_nan=False)+'\n');(P/'competition-aggregate.json').write_text(json.dumps(dict(scope='12 fixed named word token paths (10 foreign per row), not open posterior; exact original pair mass parity, matched prefix.',joiner_calls=calls,metrics=res),indent=2)+'\n')
 print(calls,{k:v for k,v in res.items()if '|'not in k},flush=True)
if __name__=='__main__':main()
