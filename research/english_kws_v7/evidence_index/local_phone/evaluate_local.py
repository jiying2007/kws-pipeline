"""Fresh whole-sentence CHECK local phone evidence and ordered word score.
No head, threshold fitting, target audio, or product acceptance."""
from pathlib import Path
import sys,json,collections
import numpy as np,torch
from torch.nn.functional import log_softmax
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from cache import load_encoder,extract,sha,H
from local_model import Local,PHONES
from labels import targets,interval_mask
J=lambda p:json.loads(p.read_text());ARMS=('frozen','scratch_dense','warm_dense','warm_pair')
def path(lp,q):
 if len(lp)<len(q):return None
 def v(e):
  d=e[:,0].copy()
  for j in range(1,e.shape[1]):
   z=np.r_[-np.inf,np.logaddexp.accumulate(d)[:-1]];d=e[:,j]+z
  return np.logaddexp.reduce(d)
 a=lp[:,q];return float((v(a)-v(np.zeros_like(a)))/len(q))
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d=J(P/'manifest.json');f=P/'check-audio.npz'
 if sha(f)!=d['sources']['check']:raise ValueError('PCM')
 Z=np.load(f);enc,mu,sd,esh=load_encoder('baseline');models={'frozen':enc};out={};receipts=[];fit_sha={}
 for a in ARMS[1:]:
  fit=J(P/(a+'-fit.json'));fp=P/(a+'-model.pt')
  if sha(fp)!=fit['sha']or fit['base_encoder_sha']!=esh or fit['manifest_sha']!=sha(P/'manifest.json'):raise ValueError('fit')
  m=Local(64).eval();m.load_state_dict(torch.load(fp,weights_only=True));models[a]=m;fit_sha[a]=fit['sha']
 rows=[r for r in d['rows']if r['split']=='CHECK'];known=sorted(set(tuple(PHONES.index(v.rstrip('012'))for v in q)for r in rows for q in r['qs']))
 for a,m in models.items():
  agg=collections.defaultdict(collections.Counter);pairs=collections.defaultdict(dict);pvals=collections.defaultdict(list)
  for r in rows:
   y=Z[r['pcm_key']]
   if H(y)!=r['pcm_sha']:raise ValueError('PCM')
   x=(extract(y)-mu)/sd
   with torch.no_grad():lp=log_softmax(m(torch.tensor(x)[None])[0],dim=-1).numpy()
   pr=np.exp(lp);q=[PHONES.index(v.rstrip('012'))for v in r['qs'][r['role']]];foil=[PHONES.index(v.rstrip('012'))for v in r['qs'][1-r['role']]];k=r['root']+'|'+r['condition'];g=agg[k];g['rows']+=1;g['qualified']+=int(r['qualified'])
   Y,V=targets(r,len(x));g['native_frame_total']+=int(V.sum());g['native_frame_correct']+=int(((pr.argmax(1)==Y.argmax(1))&V).sum())
   rec=dict(arm=a,key=r['pcm_key'],pair=r['pair'],role=r['role'],group=k,qualified=r['qualified'],critical=r['critical'],positions={},paths={})
   for pad in (0,1280):
    pos=[];pk=str(pad)
    for j,p in enumerate(q):
     v=interval_mask(r,len(x),j,pad)
     if not v.any():pos.append(None);continue
     prob=pr[v].mean(0);pos.append(dict(expected=float(prob[p]),foil=float(prob[foil[j]]),top=int(prob.argmax()),frames=int(v.sum())))
    critical=pos[r['critical']];g[pk+'_positions']+=len(q);g[pk+'_positions_supported']+=sum(z is not None for z in pos);g[pk+'_positions_correct']+=sum(z is not None and z['top']==p for z,p in zip(pos,q));g[pk+'_words_all_top']+=int(all(z is not None and z['top']==p for z,p in zip(pos,q)));g[pk+'_critical_relative']+=int(critical is not None and critical['expected']>critical['foil']);g[pk+'_critical_absolute']+=int(critical is not None and critical['expected']>=.2 and critical['expected']>critical['foil']);g[pk+'_critical_top']+=int(critical is not None and critical['top']==q[r['critical']]);rec['positions'][pk]=pos
    if critical is not None:pvals[k+'|'+pk].append(critical['expected'])
    # Exact normalized ordered-placement mass in nominal word-body range (not acoustic truth).
    if r['qualified']and r['span'] is not None:
     t=(np.arange(len(x))+1)*160-640;s,e=r['span'];v=(t>=s+r['mark_offset']-pad)&(t<e+r['mark_offset']+pad)
     def contains(s,p):return any(s[i:i+len(p)]==p for i in range(len(s)-len(p)+1))
     oo=next((z for z in known if len(z)==len(q)and list(z)!=q and list(z)!=foil and not contains(tuple(q),z)),None)
     ref=path(lp[v],q);fo=path(lp[v],foil);other=path(lp[v],list(oo))if oo is not None else None
     if ref is not None and fo is not None and other is not None:
      rec['paths'][pk]=(ref,fo,other);g[pk+'_paths_supported']+=1;g[pk+'_path_relative']+=int(ref>fo);g[pk+'_path_open_proxy']+=int(ref>fo and ref>=np.log(.2)and other<np.log(.2))
   pairs[r['pair'],r['condition']][r['role']]=rec;receipts.append(rec)
  pstats=collections.defaultdict(collections.Counter)
  for p,rr in pairs.items():
   if set(rr)!={0,1}:raise ValueError('pair')
   k=rr[0]['group'];g=pstats[k];g['pairs']+=1
   for pk in ('0','1280'):
    c0,c1=[rr[i]['positions'][pk][rr[i]['critical']]for i in (0,1)];g[pk+'_critical_both_relative']+=int(all(c is not None and c['expected']>c['foil']for c in (c0,c1)));g[pk+'_critical_both_absolute']+=int(all(c is not None and c['expected']>=.2 and c['expected']>c['foil']for c in (c0,c1)))
    z0,z1=[rr[i]['paths'].get(pk)for i in (0,1)];g[pk+'_path_both_relative']+=int(all(z is not None and z[0]>z[1]for z in (z0,z1)));g[pk+'_path_both_open_proxy']+=int(all(z is not None and z[0]>z[1]and z[0]>=np.log(.2)and z[2]<np.log(.2)for z in (z0,z1)))
  out[a]=dict(groups=agg,paired=pstats,critical_median_p={k:float(np.median(v))for k,v in pvals.items()});print(a,dict(agg),flush=True)
 (P/'check-aggregate.json').write_text(json.dumps(dict(scope='Fresh CHECK, all rows retained, local/word scores use native timing not human truth; open proxy is not a continuous gate, no query head/no SSC305',actual_forwards=len(receipts),fit_sha=fit_sha,arms=out),indent=2)+'\n');(P/'check-receipt.json').write_text(json.dumps(receipts,separators=(',',':'))+'\n')
if __name__=='__main__':main()
