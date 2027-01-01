"""Actual inflected waveforms: audit truncated greedy substring and same-path rescue on its windows."""
import json,sys,collections,time
from pathlib import Path
import numpy as np
from segmentation import whole_spans,complete_in_window
from fast import mass
P=Path(__file__).resolve().parent;R=P.parent;B=P/'boundary';sys.path.insert(0,str(R/'v1329_native_tdt'))
from native import NativeTDT,H,sha
sys.path.insert(0,str(R/'v1330_tdt_prefix'));from lattice import token_path,logsoftmax
J=lambda p:json.load(open(p))
def main():
 m=NativeTDT(2);qs=sorted(J(R/'v1331_open_guard/CHECK-receipt.json')['paths']);paths={q:token_path(q,m.tokens,m.blank)for q in qs};zero=np.zeros((2,1,640),np.float32);rows=[];calls=0;dp=0;features={}
 for root in ('piper','kitten'):
  d=J(B/(root+'-renders.json'));f=B/(root+'-renders.npz');assert sha(f)==d['archive_sha'];z=np.load(f)
  for r in d['rows']:
   x=z[r['key']];assert H(x)==r['sha'];x=np.pad(x,(3200,3200));h,meta=m.encode(x);features[str(r['i'])]=h;free=m.decode(h);calls+=free['joiner_calls'];ids=tuple(free['token_ids']);frames=free['frame_indices'];sp=whole_spans(ids,frames,free['durations'],m.tokens)
   d,s=m._dec(m.blank,(zero,zero.copy()));states={(): (d,s)};jc={}
   def state(hist):
    if hist not in states:
     a,b=state(hist[:-1]);states[hist]=m._dec(hist[-1],b)
    return states[hist]
   def score(a,b,pre,path):
    nonlocal calls,dp
    T=b-a;U=len(path)+1;bl=np.empty((T,U));la=np.zeros((T,U));du=np.empty((T,U,5))
    for u in range(U):
     hist=pre+path[:u];d,s=state(hist)
     for j,t in enumerate(range(a,b)):
      key=hist,t
      if key not in jc:
       logits=m.j.run(None,dict(encoder_outputs=h[t][None,:,None].copy(),decoder_outputs=d))[0].reshape(-1);jc[key]=(logsoftmax(logits[:1025]),logsoftmax(logits[1025:]));calls+=1
      l,dl=jc[key];bl[j,u]=l[m.blank];du[j,u]=dl
      if u<U-1:la[j,u]=l[path[u]]
    dp+=1;return mass(bl,la,du)
   w=[]
   for n in (4,6,8):
    if len(h)<n:continue
    for a in sorted(set(range(0,len(h)-n+1,2))|{len(h)-n}):
     b=a+n;g=tuple(t for t,j in zip(ids,frames)if a<=j<b);ft=''.join(m.tokens[i]for i in g).replace('▁',' ').strip()
     if ft!=r['query']:continue
     full=complete_in_window(sp,frames,a,b,ft);pre=ids[:sum(j<a for j in frames)];masses={q:score(a,b,pre,p)for q,p in paths.items()};empty=score(a,b,pre,());fr=score(a,b,pre,g)
     denom=max([empty]+[v for q,v in masses.items()if q!=ft]);fixed=masses[ft]-denom;alt=max(masses[ft],fr)-denom;safe=max(masses[ft],fr if full else -np.inf)-denom
     w.append(dict(window=[a,b],free_ids=list(g),whole=full,fixed=fixed,old_rescue=alt,whole_only_rescue=safe,free_mass=fr,empty_mass=empty))
   rows.append(dict(i=r['i'],role=r['role'],root=root,family=r['family'],source=r['source'],query=r['query'],body=r['body'],pcm_sha=H(x),**meta,decoded=free['decoded'],full_words=sp,matches=w))
   if len(rows)%8==0:print('boundary',len(rows),calls,dp,flush=True)
 f=B/'encoded.npz';np.savez_compressed(f,**features)
 (B/'receipt.json').write_text(json.dumps(dict(rows=rows,actual_encoders=len(rows),joiner_calls=calls,exact_paths=dp,encoded_sha=sha(f)),indent=2,allow_nan=False)+'\n')
 groups=collections.defaultdict(list)
 for r in rows:
  for k in (str(r['role']),str(r['role'])+'|'+r['root']):groups[k].append(r)
 def calc(rr):
  return dict(n=len(rr),full_query=sum(any(s['surface']==r['query']and s['left']and s['right']for s in r['full_words'])for r in rr),full_expected=sum(any(s['surface']==r['body']and s['left']and s['right']for s in r['full_words'])for r in rr),has_partial=sum(any(not w['whole']for w in r['matches'])for r in rr),partial_windows=sum(sum(not w['whole']for w in r['matches'])for r in rr),partial_fixed_threshold=sum(any(not w['whole']and w['fixed']>=0 for w in r['matches'])for r in rr),partial_old_rescue_threshold=sum(any(not w['whole']and w['old_rescue']>=0 for w in r['matches'])for r in rr),partial_extra_rescue=sum(any(not w['whole']and w['old_rescue']>=0 and w['whole_only_rescue']<0 for w in r['matches'])for r in rr))
 out=dict(scope='Real clean synthetic base vs -ed inflection audio; actual greedy fragments and exact path scores only on same-query windows; not full clip arbitration or calibrated continuous FAR.',actual_encoders=len(rows),joiner_calls=calls,exact_paths=dp,metrics={k:calc(v)for k,v in groups.items()})
 (P/'boundary-aggregate.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
