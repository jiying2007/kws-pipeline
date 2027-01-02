"""Hash-checked merge of separate singleton encoder shards."""
import json,hashlib,time,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent
from fixed_prepare import J,sha,H
def main():
 parts=[J(P/f'feature-part-{i}.json')for i in range(3)];rows=[];C={};T={}
 for i,meta in enumerate(parts):
  chunks=sorted(P.glob(f'chunk-{i}-*.json'),key=lambda x:int(x.stem.rsplit('-',1)[1]));rr=[]
  for f in chunks:
   d=J(f);suffix=f.stem.removeprefix('chunk-');a=P/f'compact-{suffix}.npz';b=P/f'tdt-{suffix}.npz';assert sha(a)==d['compact_archive_sha']and sha(b)==d['tdt_archive_sha'];x=np.load(a);y=np.load(b)
   for r in d['rows']:
    k=r['key'];assert H(x[k])==r['compact_sha'] and H(y[k])==r['tdt_sha'] and k not in C;C[k]=x[k];T[k]=y[k];rr.append(r)
  assert len(rr)==meta['n'];rows.append(rr)
 z=[r for at in range(max(map(len,rows)))for i in range(3)if at<len(rows[i])for r in [rows[i][at]]];assert len(z)==len(C)==len(T)
 while not (P/'fallback-receipt.json').exists():time.sleep(1)
 fb=J(P/'fallback-receipt.json');xf=P/'compact-fallback.npz';yf=P/'tdt-fallback.npz';assert sha(xf)==fb['compact_sha']and sha(yf)==fb['tdt_sha'];x=np.load(xf);y=np.load(yf)
 for r in fb['rows']:
  k=r['key'];assert H(x[k])==r['compact_sha']and H(y[k])==r['tdt_sha']and k not in C;C[k]=x[k];T[k]=y[k];z.append(r)
 a=P/'compact.npz';b=P/'tdt.npz';np.savez_compressed(a,**C);np.savez_compressed(b,**T)
 meta=parts[0];assert all(p['compact_model_sha']==meta['compact_model_sha']and p['teacher_assets']==meta['teacher_assets']and p['streams']==meta['streams']for p in parts)
 out=dict(rows=z,streams=meta['streams'],compact_archive_sha=sha(a),tdt_archive_sha=sha(b),compact_model_sha=meta['compact_model_sha'],teacher_assets=meta['teacher_assets'],batch=1,batch_single_diff=[p['batch_single_diff']for p in parts],prefix_replay_diff=[p['prefix_replay_diff']for p in parts],window_samples=meta['window_samples'],cadence_samples=meta['cadence_samples'],shard_seconds=[p['seconds']for p in parts])
 (P/'feature-receipt.json').write_text(json.dumps(out,separators=(',',':'))+'\n');print(len(z),out['shard_seconds'])
if __name__=='__main__':main()
