"""Build frozen TRAIN from exposed ordinary PCM and independent CHECK from new renders."""
import collections,json,hashlib
from pathlib import Path
import numpy as np
from features import extract,query
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1335_juncture';J=lambda p:json.load(open(p));H=lambda v:hashlib.sha256(v.tobytes()).hexdigest();sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
 feat={};rows=[];Q={}
 # Clean paired full-path observer qualification; no CHECK labels used.
 t=J(V/'tdt-receipt.json');m=J(V/'timit-receipt.json');tt={r['key']:r for r in t['rows']};mm={r['key']:r for r in m['rows']};g=collections.defaultdict(list)
 for r in t['rows']:
  if r['kind']=='extension'and r['condition']=='clean':g[r['group'],r['onset']].append(r)
 Q={k:all((a['scores']['full']['margin']>0 if a['role']==0 else a['scores']['full']['margin']<0) and (mm[a['key']]['scores']['full']['margin']>0 if a['role']==0 else mm[a['key']]['scores']['full']['margin']<0)for a in v)for k,v in g.items()}
 assert len(Q)==48 and sum(Q.values())==29
 for split,folder in [('TRAIN',V),('CHECK',P)]:
  D=J(folder/'board.json');f=folder/'audio.npz';assert sha(f)==D['archive_sha'];A=np.load(f);fam={r['family']:r for r in J(folder/'design.json')['families']};gg=collections.defaultdict(list)
  for r in D['rows']:
   if r['kind']=='extension':gg[r['group'],r['condition']].append(r)
  for (group,cond),rr in sorted(gg.items()):
   assert len(rr)==4 and {(r['onset'],r['role'])for r in rr}=={(0,0),(0,1),(1,0),(1,1)}
   N=min(r['physical_release']for r in rr);be=max(r['body_interval'][1]for r in rr);early=(be+1280+159)//160;late=(be+2880+159)//160;bg=max(1,(min(r['body_interval'][0]for r in rr)-1280)//160);assert early<=late<=N//160
   for r in rr:
    x=A[r['key']];assert H(x)==r['pcm_sha'];f0=fam[r['family']];base=f0['phones'][0];ext=f0['phones'][1][len(base):];qq=query(base,ext);qualified=Q[r['group'],r['onset']] if split=='TRAIN'else None
    views=[(cond,x)]
    if split=='TRAIN'and cond=='white5':
     c=A[str(r['i'])+':clean'];v=np.rint(c.astype(float)+(x.astype(float)-c.astype(float))*10**(-.25)).astype(np.int16);assert np.max(np.abs(v.astype(int)))<32767;views.append(('white10',v))
    for condition,y in views:
     key=split+'|'+str(r['i'])+'|'+condition;z=extract(y);feat[key]=z
     rows.append(dict(key=key,split=split,group=group,family=r['family'],root=r['root'],source=r['source'],carrier=r['carrier'],onset=r['onset'],role=r['role'],condition=condition,ownership=r['role'],presence=int(r['role']==1 or r['onset']==1),qualified=qualified,release=[early,late],background=bg,query=qq.tolist(),body_interval=r['body_interval'],physical_release=N,pcm_sha=H(y),feature_sha=H(z),frames=len(z)))
 assert len([r for r in rows if r['split']=='TRAIN'])==288 and len([r for r in rows if r['split']=='CHECK'])==192
 alltrain=np.concatenate([feat[r['key']]for r in rows if r['split']=='TRAIN']);mu=alltrain.mean(0);sd=np.maximum(alltrain.std(0),1e-4)
 f=P/'features.npz';np.savez_compressed(f,**feat);(P/'manifest.json').write_text(json.dumps(dict(rows=rows,archive_sha=sha(f),train_mean=mu.tolist(),train_scale=sd.tolist(),qualified_pair_count=sum(Q.values()),total_pair_count=len(Q)),indent=2)+'\n');print('features',len(rows),'train',len(alltrain),'qualified',sum(Q.values()))
if __name__=='__main__':main()
