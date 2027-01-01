"""CAL-only reciprocal physical body/sham intervention on both actual roles."""
from pathlib import Path
import json,collections
import numpy as np,torch
from runtime import load,features,score,J,sha,H
from train import ids
P=Path(__file__).resolve().parent
def remove(x,a,b):
 y=x.astype(float).copy();n=b-a;fade=min(160,n//2);w=np.zeros(n)
 if fade:w[:fade]=np.linspace(1,0,fade,endpoint=False);w[-fade:]=np.linspace(0,1,fade,endpoint=False)
 y[a:b]*=w;return np.rint(y).astype(np.int16)
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d=J(P/'manifest.json');a=P/'audio.npz';Z=np.load(a)
 if sha(a)!=d['audio_sha']:raise ValueError('audio')
 D=collections.defaultdict(dict)
 for r in d['rows']:
  if r['split']=='CAL'and r['condition']=='clean':D[r['pair']][r['role']]=r
 cases=[];excluded=0
 for k,rr in D.items():
  if set(rr)!={0,1}:raise ValueError('pair')
  a=max(0,int(min(rr[i]['span'][0]for i in (0,1)))-320);b=min(rr[0]['samples'],int(np.ceil(max(rr[i]['span'][1]for i in (0,1))))+320);n=b-a;c=3200;dd=c+n
  if dd+320>a:excluded+=1;continue
  cases.append((k,rr,a,b,c,dd))
 out={};rec=[];pref=[]
 for arm in ('baseline_bce','baseline_recip','point_bce','point_recip','geometry_recip'):
  st=load(arm);g=collections.defaultdict(list)
  for k,rr,a,b,c,dd in cases:
   r=rr[0];q=[ids(v)for v in r['qs']];e=r['common_end'];x=[Z[rr[i]['key']]for i in (0,1)]
   if any(H(v)!=rr[i]['pcm_sha']for i,v in enumerate(x)):raise ValueError('PCM')
   arms0={'original':x,'body':[remove(y,a,b)for y in x],'sham':[remove(y,c,dd)for y in x]};values={}
   for typ,pcm in arms0.items():
    v=np.asarray([score(st,features(st,y),[e],q)[0]for y in pcm]);d0=float(v[0,0]-v[0,1]);d1=float(v[1,0]-v[1,1])
    values[typ]=dict(logits=v.tolist(),interaction=d0-d1,both=bool(d0>0>d1),query_bias=(d0+d1)/2,removed_energy=float(sum(np.sum(o.astype(float)**2)-np.sum(y.astype(float)**2)for o,y in zip(x,pcm))))
   g[r['root']].append(values);rec.append(dict(arm=arm,pair=k,root=r['root'],body=[a,b],sham=[c,dd],values=values))
   cut=max(12,int(min(rr[i]['span'][0]for i in (0,1))//160))*160;y=x[0];other=y.copy();other[cut:]=0
   if 0<cut<len(y):
    if not np.array_equal(y[:cut],other[:cut]):raise ValueError('prefix')
    h=[features(st,z)for z in (y,other,y[:cut])];n0=cut//160;z=[score(st,v,[n0],q)[0]for v in h];pref.append(dict(arm=arm,pair=k,hidden_max=float(max(np.max(abs(h[0][:n0]-h[1][:n0])),np.max(abs(h[0][:n0]-h[2])))),logit_max=float(max(np.max(abs(z[0]-z[1])),np.max(abs(z[0]-z[2]))))))
  out[arm]={}
  for root,v in g.items():
   out[arm][root]=dict(pairs=len(v),**{typ:dict(median_interaction=float(np.median([x[typ]['interaction']for x in v])),both_correct=sum(x[typ]['both']for x in v),median_abs_query_bias=float(np.median([abs(x[typ]['query_bias'])for x in v])),median_removed_energy=float(np.median([x[typ]['removed_energy']for x in v])))for typ in ('original','body','sham')},median_body_interaction_drop=float(np.median([x['original']['interaction']-x['body']['interaction']for x in v])),median_sham_interaction_drop=float(np.median([x['original']['interaction']-x['sham']['interaction']for x in v])))
 (P/'control-aggregate.json').write_text(json.dumps(dict(scope='CAL-only feasible shared body union/sham erasure of both paired waveforms, equal length not equal energy; byte-identical prefix fixture',pairs=len(cases),excluded=excluded,arms=out,prefix_count=len(pref),hidden_max=max(r['hidden_max']for r in pref)if pref else None,logit_max=max(r['logit_max']for r in pref)if pref else None),indent=2)+'\n');(P/'control-receipt.json').write_text(json.dumps(dict(rows=rec,prefix=pref),separators=(',',':'))+'\n')
if __name__=='__main__':main()
