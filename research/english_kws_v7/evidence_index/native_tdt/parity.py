"""Cross-check direct native encoder/greedy decoder against prior Sherpa receipt."""
import json,time
from pathlib import Path
import numpy as np
from native import NativeTDT,H,sha
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1328_band_snr';J=lambda p:json.load(open(p))
def main():
 d=J(B/'board.json');z=np.load(B/'audio.npz');assert sha(B/'audio.npz')==d['archive_sha'];old={r['key']:r for r in J(B/'tdt-receipt.json')['rows']}
 g={}
 for r in d['rows']:
  if r['split'].startswith('held'):g.setdefault((r['split'],r['condition']),[]).append(r)
 rs=[v[0]for _,v in sorted(g.items())]+[v[-1]for k,v in sorted(g.items())if k[1]=='clean'];m=NativeTDT(3);out=[]
 for r in rs:
  pcm=z[r['key']];assert H(pcm)==r['pcm_sha'];t=time.monotonic();h,meta=m.encode(pcm);q=m.decode(h);o=old[r['key']]
  match=[x.replace('▁',' ')for x in q['tokens']]==o['tokens'];tm=np.allclose(np.array(q['frame_indices'])*.08,o['timestamps'],atol=1e-5)if len(q['frame_indices'])==len(o['timestamps'])else False
  dur=np.allclose(np.array(q['durations'])*.08,o['durations'],atol=1e-5)if len(q['durations'])==len(o['durations'])else False
  out.append(dict(key=r['key'],condition=r['condition'],match=match,text_match=q['decoded']==o['decoded'],timestamps_match=bool(tm),duration_seconds_match=bool(dur),direct=q,prior=dict(tokens=o['tokens'],timestamps=o['timestamps'],durations=o['durations'],decoded=o['decoded']),**meta,secs=time.monotonic()-t));print(r['condition'],r['split'],meta['encoded_frames'],match,tm,dur,q['decoded'],o['decoded'],flush=True)
 (P/'parity-receipt.json').write_text(json.dumps(dict(rows=out,token_match=sum(r['match']for r in out),text_match=sum(r['text_match']for r in out),timestamp_match=sum(r['timestamps_match']for r in out),duration_match=sum(r['duration_seconds_match']for r in out),n=len(out)),indent=2)+'\n')
if __name__=='__main__':main()
