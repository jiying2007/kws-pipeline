"""Replay V1340 exposed caches and actual warmed continuous model streams.
No fitting, no new thresholds; no product metric claims."""
import sys,json,collections,hashlib
from pathlib import Path
import numpy as np
import torch
P=Path(__file__).resolve().parent
B=P.parent/'v1340_crossroot_local'
sys.path.insert(0,str(B));sys.path.append(str(P.parent/'v1337_joint_word'))
from eval import strongest
from local_model import PHONES, Local
from stream import match_events
from train import sha,H
from features import extract
from ordered import position_odds
from feasible import batch_gates

def scan(prob,Q):
 lp=np.log(np.maximum(prob,1e-30)); ends=np.arange(8,len(prob)+1,4); results=[]
 for fn in (position_odds,strongest):
  old=[];new=[]
  for q in Q:
   a,b=batch_gates(fn(lp,q),ends)
   old.append(a);new.append(b)
  old=np.asarray(old).T;new=np.asarray(new).T
  def callbacks(z):
   v=z&~np.concatenate([np.zeros_like(z[:1]),z[:-1]],axis=0)
   return [[int(q),int(ends[i])*160]for i,q in zip(*np.where(v))]
  results.append(dict(old=callbacks(old),new=callbacks(new),total=int(old.size),legacy_pass=int(old.sum()),feasible_pass=int(new.sum()),search_loss=int((new&~old).sum())))
 return results

def summarize(dst, results, intents, prior):
 for i,r in enumerate(results):
  if r['old']!=prior[i]:raise ValueError('legacy callbacks differ')
  for k in ('total','legacy_pass','feasible_pass','search_loss'):dst[i][k]+=r[k]
  for name in ('old','new'):
   for k,v in match_events(r[name],intents).items():dst[i][name+'_'+k]+=v
  old=set(map(tuple,r['old']));new=set(map(tuple,r['new']))
  added=sorted(new-old,key=lambda v:(v[1],v[0]))
  removed=sorted(old-new,key=lambda v:(v[1],v[0]))
  for name,arr in (('added',added),('removed',removed)):
   dst[i][name]+=len(arr)
   for k,v in match_events(arr,intents).items():
    if k!='intents':dst[i][name+'_'+k]+=v
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 d=json.loads((B/'manifest.json').read_text());fit=json.loads((B/'fit.json').read_text());receipts=json.loads((B/'receipt.json').read_text());sr=json.loads((B/'stream-receipt.json').read_text());Z=np.load(B/'post.npz')
 Q=[]
 for a,b,p,s,*_ in d['families']:Q.extend([[PHONES.index(v.rstrip('012'))for v in x.split()]for x in(p,p+' '+s)])
 check={r['key']:r for r in d['rows']if r['split']=='CHECK'}
 grouped={};details=[]
 for r in receipts:
  c=check[r['key']];s,e=c['body_span'];q=2*c['family']+c['role']
  res=scan(Z[r['arm']+'|'+r['key']],Q);g=r['arm']+'|'+c['root']+'|'+c['condition'];summarize(grouped.setdefault(g,[collections.Counter(),collections.Counter()]),res,[(q,s,e)],r['events'][1:]);details.append(dict(arm=r['arm'],key=r['key'],results=res))
 print('clip',len(receipts),flush=True)
 warm={};archive=B/'check-audio.npz'
 if sha(archive)!=d['check_audio_sha']:raise ValueError('audio SHA')
 A=np.load(archive)
 for r in sr:
  t=fit['arms'][r['arm']];m=Local().eval();fp=B/(r['arm']+'-model.pt')
  if sha(fp)!=t['sha']:raise ValueError('model SHA')
  m.load_state_dict(torch.load(fp,weights_only=True));parts=[]
  for key in r['rows']:
   a=A[key]
   if H(a)!=check[key]['pcm_sha']:raise ValueError('PCM SHA')
   parts.extend([a,np.zeros(1600,np.int16)])
  pcm=np.concatenate(parts)
  if H(pcm)!=r['pcm_sha']:raise ValueError('stream SHA')
  x=extract(pcm);mu=np.array(t['mean'],np.float32);sd=np.array(t['std'],np.float32)
  with torch.no_grad():prob=m(torch.tensor((x-mu)/sd)[None])[0].softmax(-1).numpy()
  res=scan(prob,Q);g=r['arm']+'|'+r['group'];summarize(warm.setdefault(g,[collections.Counter(),collections.Counter()]),res,r['intents'],r['events']);details.append(dict(arm=r['arm'],group=r['group'],results=res,seconds=len(pcm)/16000));print('stream',g,warm[g],flush=True)
 out=dict(scope='exposed development, same models/floors/window/callback rules; no training or threshold sweep; not FAR qualification',input_sha={name:sha(B/name)for name in ('post.npz','manifest.json','fit.json','receipt.json','stream-receipt.json','check-audio.npz')},modes=['weak_abs','weak_relative'],clip_groups=grouped,warm_groups=warm,clip_rows=len(receipts),warm_streams=len(sr))
 (P/'aggregate.json').write_text(json.dumps(out,indent=2)+'\n');(P/'receipt.json').write_text(json.dumps(details,separators=(',',':'))+'\n')
if __name__=='__main__':main()
