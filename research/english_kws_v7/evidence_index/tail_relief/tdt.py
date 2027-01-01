"""Second independent model family free decoding, no target spelling prompt."""
import collections,json,sys,time
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1333_boundary_guard';sys.path.insert(0,str(R/'v1329_native_tdt'));from native import NativeTDT,H,sha
sys.path.insert(0,str(R/'v1332_all_segmentations'));from segmentation import whole_spans
J=lambda p:json.load(open(p))
def main():
 D=J(P/'board.json');p=P/'audio.npz';assert sha(p)==D['archive_sha'];A=np.load(p);ext={q:w for f in J(V/'design.json')['families']for q,w in f['extensions'].items()};cache={s:{r['key']:r for r in J(V/(s+'-receipt.json'))['rows']}for s in ('CAL','CHECK')}
 m=NativeTDT(2);out=[];count=0;calls=0;t=time.monotonic()
 for r in D['rows']:
  pcm=A[r['key']];assert H(pcm)==r['pcm_sha'];q=r['query'];w=ext[q]
  if r['arm']=='white5':
   old=cache[r['split']][r['oldkey']];assert old['pcm_sha']==r['pcm_sha'];d=old['free']
  else:
   h,_=m.encode(pcm);d=m.decode(h);count+=1;calls+=d['joiner_calls']
  sp=whole_spans(d['token_ids'],d['frame_indices'],d['durations'],m.tokens);a,b=r['physical_window']
  candidates=[s['surface']for s in sp if s['left']and s['right']and min(b,s['end']*1280)>max(a,s['start']*1280)]
  own=q if r['role']=='pos'else w;foil=w if r['role']=='pos'else q;correct=candidates.count(own)==1 and foil not in candidates
  out.append(dict(r,correct=correct,base_in_window=q in candidates,suffix_in_window=w in candidates,decoded=d['decoded'],tokens=d['token_ids']))
  if count and count%16==0:print('tdt',count,'seconds',round(time.monotonic()-t,1),flush=True)
 (P/'tdt-receipt.json').write_text(json.dumps(dict(actual_encoders=count,joiner_calls=calls,rows=out),indent=2)+'\n');print(count,calls,flush=True)
if __name__=='__main__':main()
