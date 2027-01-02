"""Prospective TRAIN admission repair: lexical absence-only carrier end window when native span unavailable.
No positive waveform relabeling, and no false body-span claims."""
import sys,json,numpy as np,torch
from pathlib import Path
P=Path(__file__).resolve().parent
from fixed_features import Encoders,crop,WINDOW
from fixed_prepare import J,H,sha
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);d=J(P/'manifest.json');obs={r['key']:r for r in J(P/'observer-receipt.json')['rows']};z=np.load(P/'audio.npz');assert sha(P/'audio.npz')==d['audio_sha'];E=Encoders();rr=[];C={};T={}
 for r in d['rows']:
  if r['span']is not None or r['label']>=0 or r['stratum']!='carrier_only':continue
  o=obs[r['key']]
  if not o['body_exact']or o['observed_targets']!=[0,0]:continue
  y=z[r['pcm_key']];assert H(y)==r['pcm_sha'];end=min(len(y),r['raw_samples']+r['mark_offset']+1280);x=crop(y,end);a=E.compact_batch(x[None])[0];b=E.tdt_batch(x[None])[0];k='negative_end|'+r['pcm_key'];C[k]=a;T[k]=b
  rr.append(dict(key=k,mode='negative_end',origin=r['key'],split=r['split'],root=r['root'],condition=r['condition'],label=-1,stratum=r['stratum'],source=r['source'],ctx=r['ctx'],native=False,end=end,whole_support=True,crop_sha=H(x),compact_sha=H(a),tdt_sha=H(b)))
 a=P/'compact-fallback.npz';b=P/'tdt-fallback.npz';np.savez_compressed(a,**C);np.savez_compressed(b,**T);(P/'fallback-receipt.json').write_text(json.dumps(dict(rows=rr,compact_sha=sha(a),tdt_sha=sha(b)),separators=(',',':'))+'\n');print(len(rr),flush=True)
if __name__=='__main__':main()
