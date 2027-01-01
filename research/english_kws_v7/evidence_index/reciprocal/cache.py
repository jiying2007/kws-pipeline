"""Frozen native student states on exact shared-geometry TRAIN PCM only."""
from pathlib import Path
import json,hashlib,sys
import numpy as np,torch
from local_model import Local
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1345_feature_distill';sys.path.append(str(R/'v1337_joint_word'))
from features import extract
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
def load_encoder(arm):
 t=J(B/(arm+'-fit.json'));m=Local(64).eval();fp=B/(arm+'-model.pt')
 if sha(fp)!=t['sha']:raise ValueError('encoder')
 m.load_state_dict(torch.load(fp,weights_only=True));m.requires_grad_(False)
 return m,np.array(t['mean'],np.float32),np.array(t['std'],np.float32),t['sha']
def encode(m,mu,sd,x):
 with torch.no_grad():return m(torch.tensor((x-mu)/sd)[None],True)[1][0].numpy().copy()
def geometry(x):return np.repeat(x.mean(1,keepdims=True),64,axis=1).astype(np.float32)
def main():
 torch.set_num_threads(3);torch.set_num_interop_threads(1);d=J(P/'manifest.json');a=P/'audio.npz'
 if sha(a)!=d['audio_sha']:raise ValueError('audio archive')
 A=np.load(a);rows=[r for r in d['rows']if r['split']=='TRAIN'];F={}
 for r in rows:
  x=A[r['key']]
  if H(x)!=r['pcm_sha']:raise ValueError('PCM')
  F[r['key']]=extract(x)
 out={}
 for arm in ('baseline','point','geometry'):
  z={};meta=[];m,mu,sd,source=load_encoder(arm)if arm!='geometry'else(None,None,None,'geometry')
  for i,r in enumerate(rows):
   x=F[r['key']];h=geometry(x)if m is None else encode(m,mu,sd,x);z[r['key']]=h;meta.append(dict(key=r['key'],pcm_sha=r['pcm_sha'],hidden_sha=H(h)))
   if (i+1)%256==0:print(arm,i+1,flush=True)
  a=np.concatenate(list(z.values()));mu=a.mean(0);sd=np.maximum(a.std(0),1e-4);fp=P/(arm+'-train-hidden.npz');np.savez_compressed(fp,**z);out[arm]=dict(source_sha=source,archive_sha=sha(fp),mean=mu.tolist(),std=sd.tolist(),rows=meta)
  (P/'hidden-receipt.json').write_text(json.dumps(out,separators=(',',':'))+'\n');print(arm,'done',flush=True)
if __name__=='__main__':main()
