"""Common per-context noise across nine classes, fixed padding; original waveforms bound to marks."""
import json,hashlib,collections,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def main():
 rows=[];audio={};stats=collections.defaultdict(collections.Counter);assets={}
 for rt in ('piper','kitten','flite'):
  d=J(P/(rt+'-align.json'));f=P/(rt+'-raw.npz');assert sha(f)==d['raw_sha'];z=np.load(f);g=collections.defaultdict(list);assets[rt]=d['assets']
  for r in d['rows']:g[r['split'],r['source'],r['ctx']].append(r)
  for gi,(k,a)in enumerate(sorted(g.items())):
   assert len(a)==9
   raw=[z[r['key']]for r in a];assert all(H(y)==r['raw_sha']for y,r in zip(raw,a));L=max(map(len,raw))+9600;x=[np.pad(y.astype(float),(3200,L-3200-len(y)))for y in raw]
   noise=np.random.default_rng(np.random.SeedSequence([1377,('piper','kitten','flite').index(rt),gi])).normal(size=L);noise*=np.sqrt(np.mean(np.stack(x)**2)/10**.5/np.mean(noise**2));gain=min(1.,32100/max(np.max(abs(y+v))for y in x for v in (0,noise)))
   for i,r in enumerate(a):
    for co,v in [('clean',0),('white5',noise)]:
     y=np.rint((x[i]+v)*gain).astype(np.int16);key=r['key']+'|'+co;audio[key]=y;rr=dict(r,condition=co,pcm_key=key,pcm_sha=H(y),samples=len(y),gain=gain,noise_sha=H(noise)if co!='clean'else None,mark_offset=3200);rows.append(rr);s=stats['|'.join((rt,r['split'],r['stratum'],co))];s['rows']+=1;s['native_qualified']+=bool(r['qualified']);s['rail']+=bool(np.any(np.abs(y.astype(int))>=32767))
 f=P/'audio.npz';np.savez_compressed(f,**audio);assert len({r['pcm_sha']for r in rows})==len(rows)
 (P/'manifest.json').write_text(json.dumps(dict(audio_sha=sha(f),selection_sha=sha(P/'selection.json'),assets=assets,rows=rows,stats=stats),separators=(',',':'))+'\n')
 print(len(rows),sum(s['native_qualified']for s in stats.values()),sum(s['rail']for s in stats.values()))
if __name__=='__main__':main()
