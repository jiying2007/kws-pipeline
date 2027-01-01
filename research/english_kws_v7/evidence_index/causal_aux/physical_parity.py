"""Real held PCM prefix frontend and model output parity; no future waveform."""
import json,hashlib
from pathlib import Path
import numpy as np,torch
from features import extract
from model import CausalAux
P=Path(__file__).resolve().parent;J=lambda p:json.load(open(p));H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 D=J(P/'manifest.json');Z=np.load(P/'features.npz');A=np.load(P/'audio.npz');rows=[r for r in D['rows']if r['split']=='CHECK'and r['condition']=='clean'];selected=sorted(rows,key=lambda r:r['key'])[::12];assert len(selected)==8;F=J(P/'combined-fit-receipt.json');mu=np.array(D['train_mean'],np.float32);sd=np.array(D['train_scale'],np.float32);torch.set_num_threads(2);out={}
 for arm in F['arms']:
  c=torch.load(P/(arm+'-model.pt'),weights_only=False);m=CausalAux();m.load_state_dict(c['state']);m.eval();mx=0.;n=0
  with torch.inference_mode():
   for r in selected:
    pcm=A[r['key'].split('|')[1]+':clean'];assert H(pcm)==r['pcm_sha'];x=Z[r['key']];cut=min(6400,len(pcm)//160*160);p=extract(pcm[:cut]);assert np.array_equal(p,x[:len(p)]);q=torch.tensor([r['query']],dtype=torch.float32)
    def feat(z):
     return np.repeat(((z.mean(1)-c['energy_mu'])/c['energy_sd'])[:,None],40,axis=1).astype(np.float32)if arm=='energy_only'else(z-mu)/sd
    a=m(torch.from_numpy(feat(x)[None]),q)[0,:len(p)].numpy();b=m(torch.from_numpy(feat(p)[None]),q)[0].numpy();err=float(np.max(abs(a-b)));mx=max(mx,err);assert err<1e-4;n+=1
  out[arm]=dict(actual_prefix_pcm=n,feature_bitwise=n,max_model_logit_diff=mx)
 (P/'physical-parity-aggregate.json').write_text(json.dumps(dict(scope='Actual held PCM prefix vs full causal 40ms+ frames; no future input or EOS, score parity only.',arms=out),indent=2)+'\n');print(out)
if __name__=='__main__':main()
