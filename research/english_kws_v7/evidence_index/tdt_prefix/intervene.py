"""Paired body removal versus equal-length preceding-carrier sham, true re-encoding."""
import collections,json,sys,time
from pathlib import Path
import numpy as np
from lattice import exact_mass,logsoftmax,token_path
P=Path(__file__).resolve().parent;V=P.parent/'v1329_native_tdt';sys.path.insert(0,str(V))
from native import NativeTDT,H,sha
J=lambda p:json.load(open(p))
def mask(x,a,b):
    if not 0<=a<b<=len(x) or b-a<320:raise ValueError('bounds')
    y=x.copy();g=np.zeros(b-a);g[:160]=.5+.5*np.cos(np.pi*np.arange(160)/159);g[-160:]=g[:160][::-1];y[a:b]=np.rint(x[a:b].astype(np.float64)*g).astype(np.int16);return y
def main():
 m=NativeTDT(3);D=J(V/'manifest.json');M=J(V/'tdt-feature-receipt.json');assert sha(V/'manifest.json')==M['manifest_sha'];assert sha(V/'audio.npz')==J(V/'board.json')['archive_sha']
 z=np.load(V/'audio.npz');g=collections.defaultdict(list);old={(r['dataset'],r['pair']):r for r in J(P/'receipt.json')['rows']if r['condition']=='clean'}
 for r in D['rows']:
  if r['dataset'].startswith('held')and r['condition']=='clean':g[r['dataset'],r['pair']].append(r)
 assert len(g)==len(old)==24
 zero=np.zeros((2,1,640),np.float32);d0,s0=m._dec(m.blank,(zero,zero.copy()))
 outs=[];calls=0;features={};times=time.monotonic()
 for key,rr in sorted(g.items()):
  rr=sorted(rr,key=lambda r:r['role']);p=old[key];a=min(r['body_interval'][0]for r in rr);b=max(r['body_interval'][1]for r in rr);n=b-a;se=a-320;sa=se-n;assert sa>=0
  prefix=['tell me','now say'][rr[0]['carrier']];d,s=d0,s0
  for t in token_path(prefix,m.tokens,m.blank):d,s=m._dec(t,s)
  pred={}
  for w in p['words']:
   aa,bb=d,s;ds=[d];path=token_path(w,m.tokens,m.blank)
   for tok in path:aa,bb=m._dec(tok,bb);ds.append(aa)
   pred[w]=path,ds
  for r in rr:
   x=z[r['key']];assert H(x)==r['pcm_sha'];assert b<=len(x);q=str(r['role'])
   o=dict(id=r['id'],role=r['role'],pair=r['pair'],family=r['family'],root=r['root'],dataset=r['dataset'],body=[a,b],sham=[sa,se],prefix=prefix,words=p['words'],arms={})
   for arm,low,high in [('body',a,b),('sham',sa,se)]:
    y=mask(x,low,high);h,meta=m.encode(y);features[arm+'|'+r['id']]=h
    l,u=p['window'];assert u<=len(h)
    cols={};masses={}
    for w,(path,ds)in pred.items():
     for dd in ds:
      k=H(dd)
      if k not in cols:
       cols[k]=np.stack([m.j.run(None,dict(encoder_outputs=h[t][None,:,None].copy(),decoder_outputs=dd))[0].reshape(-1)for t in range(l,u)]);calls+=u-l
     logits=np.stack([cols[H(dd)]for dd in ds],axis=1);tl=logsoftmax(logits[:,:,:1025]);dl=logsoftmax(logits[:,:,1025:])
     masses[w]=exact_mass(tl,dl,path,m.blank,tuple(range(5)))
     if 'empty'not in masses:masses['empty']=exact_mass(tl[:,:1],dl[:,:1],[],m.blank,tuple(range(5)))
    assert all(np.isfinite(v)for v in masses.values())
    energy=lambda t:float(np.sum(t.astype(np.float64)**2))
    o['arms'][arm]=dict(pcm_sha=H(y),**meta,removed_energy=energy(x[low:high])-energy(y[low:high]),reference_energy=energy(x),masses=masses)
   o['arms']['original']=dict(masses={w:v['final_blank']for w,v in p['masses'][q][prefix].items()})
   outs.append(o)
  if len(outs)%8==0:print('rows',len(outs),'joiner',calls,'seconds',round(time.monotonic()-times,1),flush=True)
 f=P/'intervention-features.npz';np.savez_compressed(f,**features)
 (P/'intervention-receipt.json').write_text(json.dumps(dict(actual_encoders=len(features),feature_sha=sha(f),joiner_calls=calls,scope='End-to-end re-encoding after nominal body vs preceding equal-duration sham, shared pair masks, 10ms edge fades. Full-utterance normalization and bidirectional context mean no local causal isolation.',rows=outs),indent=2,allow_nan=False)+'\n')
 res={};groups=collections.defaultdict(list)
 for o in outs:
  for k in ('all',o['dataset'],o['root']):groups[k].append(o)
 for k,rr in groups.items():
  ms={}
  for arm in ('original','body','sham'):
   values=[];pairs=collections.defaultdict(list)
   for o in rr:
    m=o['arms'][arm]['masses'];own=o['words'][o['role']];foil=o['words'][1-o['role']];v=m[own]-m[foil];q=m[own]-m['empty'];orig=o['arms']['original']['masses'];drop=(orig[own]-orig['empty'])-q;values.append((v,q,drop));pairs[o['dataset'],o['pair']].append(v>0)
   ms[arm]=dict(n=len(values),relative=sum(v>0 for v,q,d in values),ref_vs_empty=sum(q>0 for v,q,d in values),correct_with_empty=sum(v>0 and q>0 for v,q,d in values),complete_pairs=sum(all(v)for v in pairs.values()),median_ref_minus_empty=float(np.median([q for v,q,d in values])),median_margin_drop=float(np.median([d for v,q,d in values])))
  ms['body_more_than_sham']=sum((o['arms']['body']['masses'][o['words'][o['role']]]-o['arms']['body']['masses']['empty'])<(o['arms']['sham']['masses'][o['words'][o['role']]]-o['arms']['sham']['masses']['empty'])for o in rr)
  ms['body_energy_median']=float(np.median([o['arms']['body']['removed_energy']/o['arms']['body']['reference_energy']for o in rr]));ms['sham_energy_median']=float(np.median([o['arms']['sham']['removed_energy']/o['arms']['sham']['reference_energy']for o in rr]));res[k]=ms
 (P/'intervention-aggregate.json').write_text(json.dumps(dict(actual_encoders=len(features),joiner_calls=calls,scope='Same prefix and token paths; masks retain sample count, not energy-matched; exposed diagnosis only.',metrics=res),indent=2)+'\n');print(res['all'])
if __name__=='__main__':main()
