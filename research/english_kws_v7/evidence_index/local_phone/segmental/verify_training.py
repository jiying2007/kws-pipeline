"""Check actual schedule/receipt/weights, fresh partition and same-prefix model outputs."""
from pathlib import Path
import sys,json,collections,numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1352_local_phone'
from train import J,sha,H,ids
sys.path.insert(0,str(P))
from evaluate import models
def main():
 d=J(B/'manifest.json');f=J(P/'feature-receipt.json');D=J(P/'check-manifest.json');S=J(P/'schedule.json');sel=J(P/'check-selection.json')
 if f['source_manifest']!=sha(B/'manifest.json')or D['selection_sha']!=sha(P/'check-selection.json'):raise ValueError('manifest')
 tr=[r for r in d['rows']if r['split']=='TRAIN'];train_words={w for r in tr for w in r['words']};train_q={ids(q)for r in tr for q in r['qs']};new_words={w for r in sel['families']for w in r['words']};new_q={ids(q)for r in sel['families']for q in r['phones']}
 if train_words&new_words or train_q&new_q:raise ValueError('split')
 lookup={(r['pair'],r['condition'],r['role']):r for r in tr};F={(r['pair'],r['mode'],r['role']):r for r in f['feature_rows']}
 if len(F)!=4104 or len(F)!=len(f['feature_rows']):raise ValueError('unique')
 for k,r in F.items():
  p,c,i=k;g=r['geometry']
  if c in ('clean','white5')and r['pcm_sha']!=lookup[k]['pcm_sha']:raise ValueError('raw identity')
  if g['q']==g['foil']or g['negative'] in (g['q'],g['foil'])or g['length']<len(g['q']):raise ValueError('geometry')
  if g['background'] is not None:
   a,b=g['background'];s,n=g['start'],g['length']
   if not (a+b<=s-8 or a>=s+n+8):raise ValueError('background overlap')
 if {r['pcm_sha']for r in f['feature_rows']}&{r['pcm_sha']for r in D['rows']}:raise ValueError('PCM collision')
 counts=collections.Counter()
 for batch in S:
  if len(batch)!=8:raise ValueError('batch')
  if sum(F[p,c,0]['root']=='piper'for p,c in batch)!=4:raise ValueError('root balance')
  for p,c in batch:
   for i in (0,1):
    v=F[p,c,i];counts['examples']+=1;counts['valid_frames']+=v['valid_frames'];counts['sequence_terms']+=1;counts['absent_terms']+=1;counts['background_terms']+=int(v['geometry']['background']is not None);counts[c]+=1
 for a in ('dense','segment','open'):
  j=J(P/(a+'-fit.json'))
  if j['counts']!=dict(counts)or j['updates']!=len(S)or j['sha']!=sha(P/(a+'-model.pt')):raise ValueError('training count')
 torch.set_num_threads(1);torch.set_num_interop_threads(1);ms,mu,sd,fit=models();Z=np.load(P/'check-audio.npz');mx=0.;n=0
 from train import extract
 for r in D['rows'][::18]:
  x=Z[r['pcm_key']];cut=len(x)//320*160
  if cut<1600:raise ValueError('short fixture')
  z=x.copy();z[cut:]=0
  a=(extract(x)-mu)/sd;b=(extract(z)-mu)/sd;T=cut//160
  if not np.array_equal(a[:T],b[:T]):raise ValueError('feature prefix')
  for m in ms.values():
   with torch.no_grad():u=m(torch.tensor(a)[None])[:,:T];v=m(torch.tensor(b)[None])[:,:T]
   mm=float((u-v).abs().max());mx=max(mx,mm);n+=1
   if mm>1e-5:raise ValueError('future leak')
 print('schedule',dict(counts),'new_words',len(new_words),'new_queries',len(new_q),'prefix_fixtures',n,'max_delta',mx)
if __name__=='__main__':main()
