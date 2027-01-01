"""Exposed TRAIN-only score separation audit, never a held acceptance result."""
import json,sys,collections
from pathlib import Path
import numpy as np,torch
from local_model import Local
from train import ids,FOIL,H,sha
from pool import score
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1342_unknown_alignment';J=lambda p:json.loads(p.read_text())
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 d=J(P/'manifest.json');t=J(B/'teacher.json');f=J(P/'fit.json');a=P/'features.npz';X=np.load(a)
 if sha(a)!=d['feature_sha']:raise ValueError('features')
 lookup={r['key']:r for r in t['rows']};rows=[r for r in d['rows']if r['split']=='TRAIN'and r['pair']in t['selected_pairs']]
 old=J(B/'fit.json');f['arms']['V1342_gap_mask']=dict(old['arms']['gap_mask'],path=str(B/'gap_mask-model.pt'));out={}
 for arm,rec in f['arms'].items():
  m=Local().eval();fp=Path(rec['path'])if 'path'in rec else P/(arm+'-model.pt')
  if sha(fp)!=rec['sha']:raise ValueError('model')
  m.load_state_dict(torch.load(fp,weights_only=True));mu=np.array(rec['mean'],np.float32);sd=np.array(rec['std'],np.float32);ct=collections.defaultdict(collections.Counter)
  with torch.no_grad():
   for r in rows:
    k=r['key'];x=X[k]
    if H(x)!=r['feature_sha']:raise ValueError('row')
    z=m(torch.tensor((x-mu)/sd)[None])[0];s,e=r['body_span'];end=min(len(x),int(np.ceil((e+2560)/160)));start=max(0,end-48);ph=r['parts'][lookup[k.rsplit('|',1)[0]+'|clean']['body_index']];q=ids(ph);foil=list(q);i=next((i for i,p in enumerate(ph)if p.rstrip('012')in FOIL),None)
    if i is not None:foil[i]=ids([FOIL[ph[i].rstrip('012')]])[0]
    else:foil[0]=(foil[0]+1)%39
    def val(zz,q):
     return float(score(zz[None],torch.tensor([q]),torch.ones(1,len(q),len(zz),dtype=torch.bool),torch.tensor([len(q)]))[0])
    p=val(z[start:end],q);n=val(z[start:end],foil);c=ct[r['root']+'|'+r['condition']];c['rows']+=1;c['ref_positive']+=int(p>0);c['foil_positive']+=int(n>0);c['ref_wins']+=int(p>n);c['only_ref_positive']+=int(p>0>=n)
    ee=max(0,min(len(x),int((s-2560)//160)));bb=max(0,ee-48)
    if ee-bb>=max(12,len(q)):c['early_rows']+=1;c['early_positive']+=int(val(z[bb:ee],q)>0)
  out[arm]=ct;print(arm,dict(ct),flush=True)
 (P/'train-aggregate.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
