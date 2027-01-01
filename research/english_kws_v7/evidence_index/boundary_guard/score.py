"""Actual native TDT unconditioned compact scanner with equal-interval suffix competitor."""
import json,sys,time,collections,subprocess
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1329_native_tdt'));from native import NativeTDT,H,sha
sys.path.insert(0,str(R/'v1330_tdt_prefix'));from lattice import logsoftmax
sys.path.insert(0,str(R/'v1332_all_segmentations'));from segmentation import enumerate_paths,whole_spans,complete_in_window;from fast import mass
J=lambda p:json.load(open(p));ARMS=('compact','boundary','suffix','all_suffix')
def tied(word,tokens,blank):
 pp=enumerate_paths(word,tokens,blank);return [p for p in pp if len(p)==len(pp[0])]
def windows(n):
 return [(a,a+k)for k in (4,6,8)if n>=k for a in sorted(set(range(0,n-k+1,2))|{n-k})]
def main(split,part,parts):
 proto=sha(P/'protocol.json')
 if split=='CHECK':
  f=J(P/'frozen-cal.json');assert f['protocol_sha']==proto and f['cal_receipt_sha']==sha(P/'CAL-receipt.json')
 D=J(P/'design.json');B=J(P/(split+'-board.json'));f=P/(split+'-audio.npz');assert sha(f)==B['archive_sha'];z=np.load(f);ext={q:w for f in D['families']if f['split']==split for q,w in f['extensions'].items()};assert len(ext)==8
 m=NativeTDT(2);qs=sorted(ext);paths={w:tied(w,m.tokens,m.blank)for w in sorted(set(qs+list(ext.values())))};zero=np.zeros((2,1,640),np.float32);rows=[];cache={};counts=collections.Counter();st=time.monotonic();suffix=split+'-part'+str(part)
 for r in B['rows'][part::parts]:
  pcm=z[r['key']];assert H(pcm)==r['pcm_sha'];h,meta=m.encode(pcm);cache[r['key']]=h;free=m.decode(h);counts['joiner']+=free['joiner_calls'];ids=tuple(free['token_ids']);frames=free['frame_indices'];sp=whole_spans(ids,frames,free['durations'],m.tokens);d,s=m._dec(m.blank,(zero,zero.copy()));pred={(): (d,s)};jc={};mc={};tops={a:{}for a in ARMS};grid=[]
  def state(hist):
   if hist not in pred:
    d,s=state(hist[:-1]);pred[hist]=m._dec(hist[-1],s)
   return pred[hist]
  def path_mass(a,b,pre,path):
   key=(a,b,pre,path)
   if key in mc:return mc[key]
   U=len(path)+1;T=b-a;bl=np.empty((T,U));la=np.zeros((T,U));du=np.empty((T,U,5))
   for u in range(U):
    hist=pre+path[:u];d,s=state(hist)
    for j,t in enumerate(range(a,b)):
     k=(hist,t)
     if k not in jc:
      x=m.j.run(None,dict(encoder_outputs=h[t][None,:,None].copy(),decoder_outputs=d))[0].reshape(-1);jc[k]=(logsoftmax(x[:1025]),logsoftmax(x[1025:]));counts['joiner']+=1
     l,dl=jc[k];bl[j,u]=l[m.blank];du[j,u]=dl
     if u<U-1:la[j,u]=l[path[u]]
   v=mass(bl,la,du);assert np.isfinite(v);mc[key]=v;counts['dp']+=1;return v
  def word_mass(a,b,pre,q):return max(path_mass(a,b,pre,p)for p in paths[q])
  for a,b in windows(len(h)):
   counts['windows']+=1;pre=ids[:sum(t<a for t in frames)];g=tuple(tok for tok,t in zip(ids,frames)if a<=t<b);ft=''.join(m.tokens[i]for i in g).replace('▁',' ').strip();empty=path_mass(a,b,pre,());free_mass=path_mass(a,b,pre,g)if g else empty
   base={q:word_mass(a,b,pre,q)for q in qs};whole=ft in ext and complete_in_window(sp,frames,a,b,ft);veto=ft in ext and not whole;e=None
   if b+2<=len(h):
    full={q:word_mass(a,b+2,pre,q)for q in qs};other={q:word_mass(a,b+2,pre,ext[q])for q in qs};e=dict(base=full,extension=other)
   for q,v in base.items():
    den=max([empty]+[z for w,z in base.items()if w!=q]+([free_mass]if g and ft!=q else []));c=v-den;scores={'compact':c}
    if not(veto and ft==q):
     scores['boundary']=c
     if e is not None:
      scores['suffix']=min(c,e['base'][q]-e['extension'][q]);scores['all_suffix']=min(c,e['base'][q]-max(e['extension'].values()))
    for arm,score in scores.items():
     old=tops[arm].get(q)
     if old is None or score>old['score']:tops[arm][q]=dict(score=score,window=[a,b])
   grid.append(dict(window=[a,b],prefix_count=len(pre),free_ids=list(g),free_text=ft,free_mass=free_mass,empty=empty,base=base,fragment=veto,expanded=e))
  # Whole free word exact, literal lowercase contract.
  greedy=[dict(q=x['surface'],window=[x['start'],x['end']])for x in sp if x['surface'] in ext and x['left']and x['right']]
  rows.append(dict(key=r['key'],kind=r['kind'],body=r['body'],query=r['query'],root=r['root'],source=r['source'],family=r['family'],role=r['role'],condition=r['condition'],carrier=r['carrier'],body_interval=r['body_interval'],pcm_sha=r['pcm_sha'],**meta,free=free,greedy=greedy,top=tops,grid=grid))
  if len(rows)%8==0:print(suffix,len(rows),dict(counts),round(time.monotonic()-st,1),flush=True)
 f=P/(suffix+'-encoded.npz');np.savez_compressed(f,**cache);(P/(suffix+'-receipt.json')).write_text(json.dumps(dict(split=split,board_sha=sha(P/(split+'-board.json')),protocol_sha=proto,encoded_sha=sha(f),counts=dict(counts),paths={w:[list(x)for x in p]for w,p in paths.items()},rows=rows),indent=2,allow_nan=False)+'\n');print(suffix,'complete',len(rows),dict(counts),flush=True)
def run(split,parts=2):
 procs=[]
 for i in range(parts):
  p=P/(split+'-part'+str(i)+'.log');f=p.open('w');procs.append((subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),split,str(i),str(parts)],stdout=f,stderr=subprocess.STDOUT),f))
 for p,f in procs:
  rc=p.wait();f.close()
  if rc:raise RuntimeError('shard failure '+str(rc))
 B=J(P/(split+'-board.json'));rows={};cache={};C=collections.Counter();ds=[]
 for i in range(parts):
  suffix=split+'-part'+str(i);d=J(P/(suffix+'-receipt.json'));p=P/(suffix+'-encoded.npz');assert d['board_sha']==sha(P/(split+'-board.json'))and d['protocol_sha']==sha(P/'protocol.json')and d['encoded_sha']==sha(p)
  assert [r['key']for r in d['rows']]==[r['key']for r in B['rows'][i::parts]]
  with np.load(p)as z:
   for r in d['rows']:
    k=r['key'];h=z[k];assert k not in rows and H(h)==r['encoded_sha'];rows[k]=r;cache[k]=h
  C.update(d['counts']);ds.append(d)
 keys=[r['key']for r in B['rows']];assert len(keys)==len(rows)==80 and all(d['paths']==ds[0]['paths']for d in ds)
 f=P/(split+'-encoded.npz');np.savez_compressed(f,**{k:cache[k]for k in keys});(P/(split+'-receipt.json')).write_text(json.dumps(dict(split=split,board_sha=ds[0]['board_sha'],protocol_sha=ds[0]['protocol_sha'],encoded_sha=sha(f),counts=dict(C),paths=ds[0]['paths'],rows=[rows[k]for k in keys]),indent=2,allow_nan=False)+'\n');print(split,'complete',len(rows),dict(C))
if __name__=='__main__':
 if len(sys.argv)==4:main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
 else:run(sys.argv[1])
