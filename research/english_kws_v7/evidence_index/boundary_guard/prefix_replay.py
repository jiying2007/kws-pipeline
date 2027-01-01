"""Actual received PCM prefix replay; not full-utterance feature slicing or realtime deployment.
Explicit EOS known only at recorded full physical end. Two consecutive evidence observations.
"""
import collections,json,sys,time
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1329_native_tdt'));from native import NativeTDT,H,sha
sys.path.insert(0,str(R/'v1332_all_segmentations'));from segmentation import whole_spans
J=lambda p:json.load(open(p))
def observations(free,tokens,eos,q):
    s=whole_spans(free['token_ids'],free['frame_indices'],free['durations'],tokens,final_closed=eos)
    return any(x['surface']==q and x['left']and x['right']for x in s)
def callback(seq,stability):
    n=0
    for t,yes in seq:
        n=n+1 if yes else 0
        if n>=stability:return t
    return None
def main():
    m=NativeTDT(2);out=[];calls=0;enc=0;st=time.monotonic()
    # Fixed diagnostic selection: first role of three families, both roots, clean base and suffix.
    for split,fs in [('CAL',{0,3}),('CHECK',{7})]:
        B=J(P/(split+'-board.json'));f=P/(split+'-audio.npz');assert sha(f)==B['archive_sha'];A=np.load(f)
        rr=[r for r in B['rows']if r['family']in fs and r['condition']=='clean'and r['role']==0 and r['kind'] in ('pos','suffix')]
        for r in rr:
            pcm=A[r['key']];assert H(pcm)==r['pcm_sha'];n=len(pcm);cuts=sorted(set(range(6400,n+1,2560))|{n});seq=[];naive=[];detail=[]
            for t in cuts:
                x=pcm[:t];h,meta=m.encode(x);enc+=1;free=m.decode(h);calls+=free['joiner_calls'];eos=(t==n)
                good=observations(free,m.tokens,eos,r['query']);bad=observations(free,m.tokens,True,r['query'])
                seq.append((t,good));naive.append((t,bad));detail.append(dict(release=t,eos=eos,pcm_sha=H(x),encoded_sha=meta['encoded_sha'],decoded=free['decoded'],closed=good,naive_closed=bad))
            out.append(dict(key=r['key'],split=split,root=r['root'],kind=r['kind'],query=r['query'],body=r['body'],family=r['family'],body_interval=r['body_interval'],physical_release=n,first_naive=callback(naive,1),first_closed=callback(seq,1),first_stable=callback(seq,2),rows=detail))
            print('prefix',len(out),enc,calls,round(time.monotonic()-st,1),flush=True)
    assert len(out)==12
    # Surgical shared-prefix protocol: branch identical bytes before first differing sample.
    # Uses actual base/suffix render tails from one pair. Not natural production evidence.
    split='CAL';B=J(P/(split+'-board.json'));A=np.load(P/(split+'-audio.npz'));base=next(r for r in B['rows']if r['family']==0 and r['role']==0 and r['root']=='piper'and r['condition']=='clean'and r['kind']=='pos');foil=next(r for r in B['rows']if r['family']==0 and r['role']==0 and r['root']=='piper'and r['condition']=='clean'and r['kind']=='suffix');x=A[base['key']];y=A[foil['key']];cut=min(base['body_interval'][1],foil['body_interval'][1]);assert cut>6400 and cut<len(x)and cut<len(y)
    # Same total length and metadata, common stem PCM from base, branch with suffix render tail.
    T=min(len(x),len(y));a=x[:T].copy();b=np.r_[a[:cut],y[cut:T]].astype(np.int16);assert len(a)==len(b)==T
    diff=np.where(a!=b)[0];assert len(diff)>0 and diff[0]>=cut;first=int(diff[0]);q=base['query'];common_cuts=sorted(set(range(6400,first+1,2560))|{first})
    record=[]
    for t in common_cuts:
        h1,_=m.encode(a[:t]);h2,_=m.encode(b[:t]);enc+=2;f1=m.decode(h1);f2=m.decode(h2);calls+=f1['joiner_calls']+f2['joiner_calls'];assert H(a[:t])==H(b[:t])and H(h1)==H(h2)and f1==f2
        v=observations(f1,m.tokens,False,q);w=observations(f2,m.tokens,False,q);assert v==w;record.append(dict(release=t,pcm_sha=H(a[:t]),encoded_sha=H(h1),closed=v))
    np.savez_compressed(P/'surgery.npz',base=a,suffix_branch=b)
    (P/'prefix-receipt.json').write_text(json.dumps(dict(rows=out,actual_encoders=enc,joiner_calls=calls,surgical=dict(first_different_sample=first,common_pcm_sha=H(a[:first]),common_prefix_tests=record,archive_sha=sha(P/'surgery.npz'))),indent=2)+'\n')
    agg={}
    for kind in ('pos','suffix'):
        r=[x for x in out if x['kind']==kind];agg[kind]=dict(n=len(r),naive=sum(x['first_naive']is not None for x in r),closed=sum(x['first_closed']is not None for x in r),stable=sum(x['first_stable']is not None for x in r),stable_before_nominal_body_end=sum(x['first_stable'] is not None and x['first_stable']<x['body_interval'][1]for x in r),stable_delay_ms=[(x['first_stable']-x['body_interval'][1])/16 for x in r if x['first_stable']is not None])
    (P/'prefix-aggregate.json').write_text(json.dumps(dict(scope='Exposed post-freeze small physical prefix replay; whole-prefix recomputed offline, 160ms grid, explicit EOS only at actual end, callback irreversible; surgical shared prefix protocol only.',actual_encoders=enc,joiner_calls=calls,metrics=agg,surgical=dict(first_different_sample=first,identical_prefix_tests=len(record),identical_decisions=len(record),naive_or_closed_before_difference=sum(x['closed']for x in record))),indent=2)+'\n');print(agg,first,len(record),enc,calls,flush=True)
if __name__=='__main__':main()
