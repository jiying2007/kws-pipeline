"""Analyze outer quiet support; no samples removed and no phoneme boundary claim."""
from pathlib import Path
import collections,json,hashlib
import numpy as np
P=Path(__file__).resolve().parent
J=lambda p:json.loads(p.read_text());H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
def active(y,rel_db):
    # ceil frames, pad only analysis; 10 ms RMS relative to maximum frame RMS.
    z=np.pad(y.astype(float),(0,(-len(y))%160)).reshape(-1,160);p=np.mean(z*z,1)
    if p.max()<=0:raise ValueError('silent body')
    ix=np.flatnonzero(p>=p.max()*10**(rel_db/10))
    return int(ix[0]*160),min(len(y),int((ix[-1]+1)*160))
def main():
 d=J(P/'manifest.json');Z=np.load(P/'audio.npz');rows=[];g=collections.defaultdict(list)
 for r in d['rows']:
    if r['mode']!='splice' or r['split']=='LOCKED':continue
    z=Z[r['key']]
    if H(z)!=r['pcm_sha']:raise ValueError('PCM')
    s,e=r['span'];y=z[s:e];spans={str(db):list(active(y,db))for db in (-30,-40,-50)}
    rows.append(dict(key=r['key'],samples=len(y),ranges=spans))
    for db,(a,b) in spans.items():g[r['root']+'|'+db].append([a/16,(len(y)-b)/16,(b-a)/16])
 out={}
 for k,v in g.items():
    a=np.array(v);out[k]=dict(rows=len(a),median_ms=np.median(a,0).tolist(),max_ms=a.max(0).tolist(),active_over_640=int(sum(a[:,2]>640)))
 (P/'extent-aggregate.json').write_text(json.dumps(dict(scope='TRAIN+CAL only. 10ms frame energy relative to max, no phoneme truth, no trimming; LOCKED kept unscored',groups=out),indent=2)+'\n')
 (P/'extent-receipt.json').write_text(json.dumps(rows,separators=(',',':'))+'\n');print(out,flush=True)
if __name__=='__main__':main()
