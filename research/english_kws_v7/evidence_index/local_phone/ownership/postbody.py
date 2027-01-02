"""Same candidate replay solely for actual winning-window ownership of callbacks.
Not another fitted score; reconstruct exact stream and verify released score."""
from evaluate import *
from ownership import stream_grid,diagnostics
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);ms,mu,sd,fit=models();m=ms['hard_compete'];d=J(P/'check-manifest.json');z=np.load(P/'check-audio.npz');T=J(P/'stream-aggregate.json');Z=np.load(P/'stream-trace.npz');qs={r['family']:[ids(q)for q in r['qs']]for r in d['rows']};keys=sorted(set(i[0]for st in T['streams'].values()for i in st['intents']));Q={k:list(qs[k//2][k%2])for k in keys};g=collections.Counter();rec=[];mx=0.
 for group,s in T['streams'].items():
  root,c=group.split('|');rs=[r for r in d['rows']if r['root']==root and r['condition']==c];rng=np.random.default_rng(135601);rs=[rs[i]for i in rng.permutation(len(rs))];parts=[];sp=[];off=0
  for r in rs:
   y=z[r['pcm_key']];parts.extend([y,np.zeros(3200,np.int16)]);a,b=r['span'];sp.append((off,off+len(y),off+len(y)+3200,off+r['mark_offset']+a,off+r['mark_offset']+b,r));off+=len(y)+3200
  pcm=np.concatenate(parts)
  if H(pcm)!=s['pcm_sha']:raise ValueError('stream')
  with torch.no_grad():lp=log_softmax(m(torch.tensor((extract(pcm)-mu)/sd)[None])[0],dim=-1).numpy()
  ends=Z['hard_compete|'+group+'|ends'];vals=Z['hard_compete|'+group+'|compete'];events=callbacks(vals,ends,keys,np.log(.2));seen=set()
  for q,t in events:
   ix=np.flatnonzero(ends*160==t)
   if len(ix)!=1:raise ValueError('endpoint')
   e=int(ends[ix[0]]);rr=stream_grid(lp,Q[q],np.array([e]))[0];j=int(rr.argmax());n=(4,6,8,10)[j]*len(Q[q]);diag=diagnostics(lp[e-n:e],Q[q]);score=diag['score']+min(0.,diag['deletion_margin'])if len(Q[q])==3 else diag['score'];diff=abs(score-float(vals[ix[0],keys.index(q)]));mx=max(mx,diff)
   if diff>2e-5:raise ValueError('score replay')
   hit=[i for i,(u,a,b)in enumerate(s['intents'])if u==q and b<=t<=b+8000];correct=bool(hit and hit[0]not in seen)
   if correct:seen.add(hit[0])
   clip=next((r for r in sp if r[0]<=t<r[2]),None)
   if clip is None:kind='stream_end';own=False;overlap=0.
   else:
    st,en,gap,a,b,r=clip;own=q==2*r['family']+r['role'];kind='gap'if t>=en else 'pre_body'if t<a else'body'if t<b else'post_body'
    overlap=max(0.,min(t,b)-max((e-n)*160,a))
   g['correct'if correct else 'false']+=1
   if not correct:
    g[kind]+=1
    if kind=='post_body':
     g['post_overlap_body' if overlap>0 else 'post_no_body_overlap']+=1
     g['post_same_word'if own else'post_different_word']+=1
     if own and hit:g['post_same_word_duplicate']+=1
     elif own:g['post_same_word_outside_500ms']+=1
   rec.append(dict(group=group,q=q,query_length=len(Q[q]),time=t,frame_length=n,start=(e-n)*160,correct=correct,kind=kind,own_nominal_word=own,overlap_samples=overlap,score=score,**{k:diag[k]for k in ('expected_frames','deletion_margin','max_fraction')}))
 (P/'postbody-receipt.json').write_text(json.dumps(rec,separators=(',',':'))+'\n');(P/'postbody-aggregate.json').write_text(json.dumps(dict(scope='callback actual raw winner span vs nominal body, release time not acoustic truth; not fitted',actual_stream_forwards=4,callbacks=len(rec),max_score_parity=mx,counts=g),indent=2)+'\n');print(g,mx)
if __name__=='__main__':main()
