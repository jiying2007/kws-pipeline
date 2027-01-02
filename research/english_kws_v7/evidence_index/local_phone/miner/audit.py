"""Join actual frozen TRAIN stream callbacks to V1358 per-row mining eligibility.
Same physical-stream/phase replay is separate from isolated utterance replay.
Never treat early, duplicate, or cross-boundary events as verified negative labels.
"""
from pathlib import Path
import sys,json,collections,math,numpy as np,torch
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1357_rerank';W=R/'v1358_partition';B=R/'v1352_local_phone'
sys.path.insert(0,str(W))
from mine_all import base_model,sha,H,ids,contains
from train_data import open_audio,extract
sys.path[:0]=[str(V),str(R/'v1347_reciprocal')]
from runtime import callbacks,match
from ownership import stream_grid
from background import score_bank
from torch.nn.functional import log_softmax
J=lambda p:json.loads(p.read_text())
def slope(s):return float(np.exp(-np.logaddexp(0.,-6*(s-math.log(.12)))))
def eligibility(q,l,own,expected,start,end,off,clip_end):
    """Return exact lexical+nominal geometry mining eligibility for this winner."""
    if start<off or end>clip_end:return 'cross_or_gap'
    if tuple(q)!=tuple(own):
        if contains(expected,tuple(q)):return 'label_uncertain'
        return next((tag for tag,w in l['bank']if tuple(w)==tuple(q)),'query_missing')
    a=l['begin']+off;b=l['end']+off
    if l['pre_clear'] and end<=a-1280:return 'pre'
    if l['post_clear'] and start>=b+1280:return 'post'
    return 'own_timing_uncertain'
def pick_global(ends,raw,bins,score,q,tag,l,off,finish):
    n=np.take([4,6,8,10],bins)*len(q)
    starts=(ends-n)*160;ee=ends*160
    valid=(starts>=off)&(ee<=finish)&(raw>-1e5)
    if tag=='pre':valid&=ee<=off+l['begin']-1280
    if tag=='post':valid&=starts>=off+l['end']+1280
    if not valid.any():return None
    i=int(np.argmax(np.where(valid,score,-1e6)));return i,int(bins[i])
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 d=J(B/'manifest.json');A=open_audio(d);sel=J(V/'selection.json');prior=J(V/'panel-receipt.json');back=J(V/'background-receipt.json');Z=np.load(V/'trace.npz');F=np.load(V/'background-trace.npz')
 if sha(V/'selection.json')!=prior['selection_sha'] or sha(V/'trace.npz')!=prior['trace_sha'] or sha(V/'background-trace.npz')!=back['trace_sha'] or sel['source_manifest']!=sha(B/'manifest.json'):raise ValueError('frozen panel identity')
 L=J(W/'lexical-receipt.json');fit=J(W/'partition_hard-fit.json')
 if sha(W/'lexical-receipt.json')!=fit['lexical_sha'] or sha(W/'schedule.json')!=fit['schedule_sha']:raise ValueError('miner identity')
 schedule=collections.Counter((p,c)for batch in J(W/'schedule.json')for p,c in batch)
 G={(r['pair'],r['condition'],r['role']):r for r in d['rows']if r['split']=='TRAIN'}
 m,mu,sd,base=base_model();m.eval();allr=[];forwards=0;local_forwards=0;maxdiff=0;localcache={};stream_stats={}
 for k,s in prior['groups'].items():
    panel,root,co=k.split('|');ps=sel['panels'][panel];rr=[(p,G[p['pairs'][root],co,i])for p in ps for i in (0,1)];rng=np.random.default_rng(135701);rr=[rr[i]for i in rng.permutation(len(rr))]
    parts=[];clips=[];off=0
    for p,r in rr:
      y=A[r['pcm_source']][r['pcm_key']]
      if H(y)!=r['pcm_sha']:raise ValueError('row hash')
      expect=next(x for x in p['rows']if x['root']==root and x['role']==r['role'])
      clips.append(dict(row=r,p=p,begin=off,end=off+len(y),expected=expect['expected'],pcm=y))
      parts.extend([y,np.zeros(3200,np.int16)]);off+=len(y)+3200
    pcm=np.concatenate(parts)
    if H(pcm)!=s['pcm_sha']:raise ValueError('stream hash')
    with torch.no_grad():lp=log_softmax(m(torch.tensor((extract(pcm)-mu)/sd)[None])[0],-1).numpy()
    forwards+=1;ends=Z[k+'|ends'];raw=Z[k+'|raw'];bins=Z[k+'|raw_bin'];free=F[k+'|free'];score=F[k+'|bg_phone'];Q=s['queries'];keys=s['keys']
    # Verify frozen actual stream's raw grid against cached trace, recompute free for real callbacks.
    for j,q in enumerate(Q):
      grid=stream_grid(lp.astype(np.float64),q,ends);r=grid.max(1)
      dif=float(np.max(np.abs(r-raw[:,j])));maxdiff=max(maxdiff,dif)
      if dif>1e-8 or not np.array_equal(grid.argmax(1),bins[:,j]):raise ValueError('raw parity')
    f,_,ss,n=score_bank(lp,ends,Q,raw,bins);dif=float(np.max(np.abs(ss-score)));maxdiff=max(maxdiff,dif)
    if dif>1e-8:raise ValueError('score parity')
    for th in (.1,.15,.2):
      events=callbacks(score,ends,keys,np.log(th));res=match(events,s['intents']);seen=set()
      stream_stats[k+'|'+str(th)]=dict(res)
      for qid,t in events:
        j=keys.index(qid);ii=int(np.searchsorted(ends,t//160));q=Q[j];b=int(bins[ii,j]);n=(4,6,8,10)[b]*len(q);start=t-n*160
        true=[i for i,(v,a,z)in enumerate(s['intents'])if v==qid and z<=t<=z+8000]
        if true and true[0] not in seen:seen.add(true[0]);continue
        label='duplicate'if true else 'early'if any(v==qid and a<=t<z for v,a,z in s['intents'])else 'sibling'if any(v^1==qid and a<=t<=z+8000 for v,a,z in s['intents'])else 'other_false'
        # Ending exactly at clip_end belongs to clip; no forced assignment across silence.
        c=next((x for x in clips if x['begin']<t<=x['end']),None)
        rec=dict(group=k,cut=th,query=qid,end=t,start=start,duration=n,raw=float(raw[ii,j]),free=float(free[ii,j]),score=float(score[ii,j]),slope=slope(score[ii,j]),event_type=label)
        if c is None:rec.update(category='gap',sampled=False);allr.append(rec);continue
        r=c['row'];p=r['pair'];role=r['role'];l=L[str((p,role))];own=ids(r['qs'][role]);offset=c['begin'];finish=c['end'];sampled=schedule[p,co]>0
        tag=eligibility(q,l,own,c['expected'],start,t,offset,finish)
        rec.update(pair=p,role=role,sampled=sampled,train_occurrences=schedule[p,co],category=tag,phase_samples=offset%640)
        if tag in ('foil','same','short','medium','long','pre','post','query_missing'):
          g=pick_global(ends,raw[:,j],bins[:,j],score[:,j],q,tag,l,offset,finish)
          if g is None:raise ValueError('eligible no aligned candidate')
          g_i,g_b=g;rec.update(augmented_bank=tag=='query_missing',global_pick_end=int(ends[g_i])*160,global_pick_duration=(4,6,8,10)[g_b]*len(q),global_pick_score=float(score[g_i,j]),global_exact=bool(g_i==ii and g_b==b),global_delay_frames=int(ends[g_i]-ends[ii]),global_pick_slope=slope(score[g_i,j]))
          key=(k,p,role)
          if key not in localcache:
            with torch.no_grad():z=log_softmax(m(torch.tensor((extract(c['pcm'])-mu)/sd)[None])[0],-1).numpy()
            localcache[key]=z;local_forwards+=1
          z=localcache[key];le=np.arange(8,len(z)+1,4);grid=stream_grid(z.astype(np.float64),q,le);rb=grid.argmax(1);rv=grid.max(1)
          _,_,sv,_=score_bank(z,le,[q],rv[:,None],rb[:,None]);v=sv[:,0]
          g0=pick_global(le,rv,rb,v,q,tag,l,0,len(c['pcm']))
          if g0 is not None:
            h,hb=g0;local_t=int(le[h])*160+offset;rec.update(local_pick_end=local_t,local_pick_duration=(4,6,8,10)[hb]*len(q),local_pick_score=float(v[h]),local_pick_slope=slope(v[h]),local_exact=bool(local_t==t and (4,6,8,10)[hb]*len(q)==n),local_near_40ms=bool(abs(local_t-t)<=640 and (4,6,8,10)[hb]*len(q)==n))
          else:rec['local_unsupported']=True
        allr.append(rec)
    print(k,'callbacks',sum(x['group']==k for x in allr),flush=True)
 out=dict(scope='frozen TRAIN-only exposed replay, actual baseline miner eligibility not historical updated selection, nominal expected labels proxy',model_sha=base,stream_forwards=forwards,isolated_forwards=local_forwards,max_replay_delta=maxdiff,groups=stream_stats,rows=allr)
 (P/'audit-receipt.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
if __name__=='__main__':main()
