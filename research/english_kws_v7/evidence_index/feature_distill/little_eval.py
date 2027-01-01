"""Third-generator held-from-current-training diagnostic; old exposed V1308
Little confirm renders, not a new independent blind board."""
import sys,json,collections
from pathlib import Path
import numpy as np,torch
from local_model import Local,PHONES
from eval_stage import scan,match
from train import sha,H
P=Path(__file__).resolve().parent;R=P.parent;sys.path.append(str(R/'v1337_joint_word'));from features import extract
J=lambda p:json.loads(p.read_text())
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 B=R/'v1308_pairs';d=J(B/'renders.json');design=J(B/'design.json');a=B/'renders.npz'
 if sha(a)!=d['archive_sha']:raise ValueError('archive')
 Z=np.load(a);rows=[r for r in d['rows']if r['source']=='little-92'and r['part']=='confirm'];assert len(rows)==16
 Q=[]
 for f in design['families'][4:]:Q.extend([[PHONES.index(p.rstrip('012'))for p in seq]for seq in f['body']])
 pcm={};intents={};receipt=[]
 for r in rows:
  x=Z[r['origin']]
  if H(x)!=r['sha']:raise ValueError('origin')
  lo=len(r['parts'][0]);hi=lo+len(r['parts'][1]);s=r['spans'][lo][0]+3200;e=r['spans'][hi-1][1]+3200
  for cond in ('clean','white5'):
   y=np.pad(x.astype(float),(3200,3200))
   if cond!='clean':
    w=np.random.default_rng(134500+int(r['i'])).normal(size=len(y));w*=np.sqrt(np.mean(y[3200:-3200]**2)*10**(-.5)/np.mean(w[3200:-3200]**2));y+=w
   y=np.rint(y*min(1.,32100/max(1.,np.max(abs(y))))).astype(np.int16);k=r['origin']+'|'+cond;pcm[k]=y;intents[k]=(2*(r['family']-4)+r['role'],s,e)
 out={}
 for arm in ('baseline','point','relation'):
  t=J(P/(arm+'-fit.json'));m=Local(64).eval();fp=P/(arm+'-model.pt')
  if sha(fp)!=t['sha']:raise ValueError('model')
  m.load_state_dict(torch.load(fp,weights_only=True));mu=np.array(t['mean'],np.float32);sd=np.array(t['std'],np.float32);g={}
  with torch.no_grad():
   for cond in ('clean','white5'):
    c=[collections.Counter()for _ in range(3)]
    for k,y in pcm.items():
     if not k.endswith('|'+cond):continue
     p=m(torch.tensor((extract(y)-mu)/sd)[None])[0].softmax(-1).numpy();ev=scan(p,Q)
     for i,v in enumerate(ev):c[i].update(match(v,[intents[k]]))
     receipt.append(dict(arm=arm,key=k,pcm_sha=H(y),events=ev))
    g[cond]=dict(zip(('absolute','relative','pool'),c))
  out[arm]=g
 (P/'little-aggregate.json').write_text(json.dumps(dict(scope='Historical exposed third-generator, absent from current training, 16 originals/32 conditions; 8 queries; no independent blind claim',arms=out),indent=2)+'\n');(P/'little-receipt.json').write_text(json.dumps(receipt,separators=(',',':'))+'\n')
 print(out)
if __name__=='__main__':main()
