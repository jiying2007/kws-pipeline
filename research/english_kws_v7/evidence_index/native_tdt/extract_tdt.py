"""Sharded, restart-verified native TDT cache, no audio/label leakage."""
import json,hashlib,time
from pathlib import Path
import numpy as np
from native import NativeTDT,H,sha
P=Path(__file__).resolve().parent;R=P.parent;J=lambda p:json.load(open(p))
def main():
 D=J(P/'manifest.json');mh=sha(P/'manifest.json');rows=D['rows'];assert len(rows)==680
 model=NativeTDT(3);S=P/'tdt-shards';S.mkdir(exist_ok=True);audio={};receipts=[];cache={};t0=time.monotonic()
 for folder in sorted({r['folder']for r in rows}):
  A=R/folder;b=J(A/'board.json');assert sha(A/'audio.npz')==b['archive_sha'];audio[folder]=np.load(A/'audio.npz')
 for i in range(0,len(rows),32):
  part=rows[i:i+32];n=i//32;f=S/f'{n:03}.npz';q=S/f'{n:03}.json';rs=[];z={}
  if q.exists() and f.exists():
   d=J(q);assert d['manifest_sha']==mh and d['archive_sha']==sha(f) and [r['id']for r in d['rows']]==[r['id']for r in part]
   a=np.load(f);assert all(H(a[r['id']])==r['encoded_sha']for r in d['rows']);rs=d['rows'];z={r['id']:a[r['id']]for r in rs}
  else:
   for r in part:
    x=audio[r['folder']][r['key']];assert H(x)==r['pcm_sha'];h,meta=model.encode(x);path_min=len(r['y'])+sum(a==b for a,b in zip(r['y'],r['y'][1:]));out=model.decode(h)if r['dataset'].startswith('held')else None
    rs.append(dict(id=r['id'],dataset=r['dataset'],key=r['key'],pcm_sha=r['pcm_sha'],train=r['train'],min_ctc_frames=path_min,**meta,decoded=out))
    z[r['id']]=h
   np.savez(f,**z);q.write_text(json.dumps(dict(manifest_sha=mh,archive_sha=sha(f),rows=rs),indent=2)+'\n')
  receipts.extend(rs);cache.update(z);print('TDT',len(receipts),round(time.monotonic()-t0,1),'native impossible',sum(r['encoded_frames']<r['min_ctc_frames']for r in receipts),flush=True)
 np.savez(P/'tdt-features.npz',**cache);(P/'tdt-feature-receipt.json').write_text(json.dumps(dict(rows=receipts,manifest_sha=mh,archive_sha=sha(P/'tdt-features.npz'),actual=len(receipts),scope='Native TDT 128 mel, 8x subsampling, valid encoded_lengths; whole utterance offline, not causal. Shards independently bound to manifest and hashes.'),indent=2)+'\n')
if __name__=='__main__':main()
