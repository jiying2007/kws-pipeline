"""Exact V1333 original PCM replay then tail-only relief and energy-matched sham."""
import json,sys,hashlib,collections
from pathlib import Path
import numpy as np
from mask import common_relief
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1333_boundary_guard';J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
sys.path.insert(0,str(R/'v1310_kitten'));from native import encode
sys.path.insert(0,str(R/'v1328_band_snr'));from band_control import high_power
def mark(neg,base,inv,kv):
 count=len(neg['parts'][neg['body_index']])-len(base['parts'][base['body_index']]);assert count>0
 if neg['root']=='piper':
  body=neg['symbols'].split(' ')[neg['body_index']];tail=body[-count:];end=neg['body_token_span'][1];start=end-sum(len(inv[x])+1 for x in tail)
 else:
  ids,groups,s=encode(neg['parts'],kv);assert ids[0].tolist()==neg['ids'];endp=sum(len(v)for v in neg['parts'][:neg['body_index']+1]);start=groups[endp-count][0];end=groups[endp-1][1];tail=' '.join(neg['parts'][neg['body_index']][-count:])
 assert neg['body_token_span'][0]<=start<end<=neg['body_token_span'][1]
 scale=neg['hop']*neg['ratio'];a=3200+round(sum(neg['duration'][:start])*scale);b=3200+round(sum(neg['duration'][:end])*scale)
 assert a<b;return [a,b],tail
def snr(x,y,span):
 a,b=span;v=x[a:b].astype(float);d=y[a:b].astype(float)-v
 ratio=lambda a,b:float(10*np.log10(max(a,1e-12)/max(b,1e-12)))
 return dict(broad=ratio(np.mean(v*v),np.mean(d*d)),high=ratio(high_power(v),high_power(d)))
def main():
 inv=J(R/'v1317_new_roots/assets/piper/piper.json')['phoneme_id_map'];kv=J(R/'v1310_kitten/assets/vocab.json');raw={}
 for root in ('piper','kitten'):
  d=J(V/(root+'-renders.json'));f=V/(root+'-renders.npz');assert sha(f)==d['archive_sha'];z=np.load(f)
  for r in d['rows']:
   a=z[r['key']];assert H(a)==r['sha'];raw[r['i']]=a
 out={};pairs=[];rows=[];replay=0
 for split,qs in [('CAL',{'pack','pike','cane','bus'}),('CHECK',{'dime','town','face','phase'})]:
  B=J(V/(split+'-board.json'));f=V/(split+'-audio.npz');assert sha(f)==B['archive_sha'];A=np.load(f);g=collections.defaultdict(list)
  for r in B['rows']:
   if r['condition']=='white5' and r['kind']in('pos','suffix')and r['query']in qs:g[r['group']].append(r)
  assert len(g)==8
  for n,rr in sorted(g.items()):
   rr=sorted(rr,key=lambda r:r['kind']);base,neg=rr;assert base['kind']=='pos'and neg['kind']=='suffix'and base['query']==neg['query'];N=base['physical_release'];assert N==neg['physical_release'];sl=slice(3200,N-3200)
   x=[np.pad(raw[r['i']].astype(float),(3200,N-3200-r['samples']))for r in rr];rng=np.random.default_rng(np.random.SeedSequence([1333001,n]));w=rng.normal(size=N);power=float(np.mean(np.stack(x)[:,sl]**2));u=w*np.sqrt(power*10**(-.5)/np.mean(w[sl]**2));gain=min(1.,.98*32767/max(np.max(abs(v+b))for v in x for b in (0,u)));assert all(r['gain']==gain and r['noise_sha']==H(u)for r in rr)
   clean=[np.rint(v*gain).astype(np.int16)for v in x];white=[np.rint((v+u)*gain).astype(np.int16)for v in x]
   for r,c,y in zip(rr,clean,white):assert np.array_equal(c,A[str(r['i'])+':clean'])and np.array_equal(y,A[r['key']]);replay+=2
   sp,actual=mark(neg,base,inv,kv);a=max(0,sp[0]-320);b=min(N,sp[1]+320);d=max(1280,b-a);mid=(a+b)//2;a=max(0,mid-d//2);b=min(N,a+d);d=b-a
   end=min(r['body_interval'][0]for r in rr)-320;start=end-d;assert 0<=start<end<=a
   ta,sh,info=common_relief(u,(a,b),(start,end))
   pair=dict(split=split,group=n,root=base['root'],family=base['family'],query=base['query'],suffix=neg['body'],actual_tail_nominal=actual,mark=sp,tail=[a,b],sham=[start,end],base_end=base['body_interval'][1],gain=gain,**info,row_ids=[])
   for i,(r,c,y)in enumerate(zip(rr,clean,white)):
    maps={'white5':y,'tail':np.rint((x[i]+ta)*gain).astype(np.int16),'sham':np.rint((x[i]+sh)*gain).astype(np.int16)}
    sw=(y.astype(float)-c.astype(float));e=float(np.sum(sw*sw));rm={k:e-float(np.sum((v.astype(float)-c.astype(float))**2))for k,v in maps.items() if k!='white5'}
    assert all(np.max(abs(v.astype(int)))<32767 for v in maps.values());pair['row_ids'].append(r['key'])
    m={k:snr(c,v,(a,b))for k,v in maps.items()};interval=[max(0,min(z['body_interval'][0]for z in rr)-1280),min(N,max(z['body_interval'][1]for z in rr)+1280)]
    for k,v in maps.items():
     key=split+'|'+r['key']+'|'+k;out[key]=v;rows.append(dict(key=key,oldkey=r['key'],split=split,group=n,role=r['kind'],query=r['query'],body=r['body'],root=r['root'],family=r['family'],arm=k,pcm_sha=H(v),physical_window=interval,tail=[a,b],sham=[start,end]))
    pair.setdefault('snr',{})[r['kind']]=m;pair.setdefault('quantized_removed',{})[r['kind']]=rm
   pairs.append(pair)
 assert len(rows)==96 and len(pairs)==16 and replay==64
 f=P/'audio.npz';np.savez_compressed(f,**out);(P/'board.json').write_text(json.dumps(dict(rows=rows,pairs=pairs,archive_sha=sha(f),replay_checks=replay),indent=2,allow_nan=False)+'\n');print('pairs',len(pairs),'rowconditions',len(rows),'baseline exact',replay)
if __name__=='__main__':main()
