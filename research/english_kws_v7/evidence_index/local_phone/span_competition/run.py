from pathlib import Path
import ast,json,collections,time,numpy as np,torch
from torch.nn.functional import log_softmax
from train_margin import prepare,load_init,J,sha,H,extract
from outer import scan
from reduction import reduce,win
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1367_segment_moment';OLD=R/'v1368_geometry'
def aggregate(rr):
    a=collections.Counter();m=collections.defaultdict(list)
    for r in rr:
        z=r['red'];t=z['near_target'];a['n']+=1
        if t is None:continue
        a['near_available']+=1
        loc=r['chosen_near'];rank=win(z['target'],z['global_comp']);a['both' if loc and rank else 'location_only' if loc else 'rank_only' if rank else 'neither']+=1
        for k,b in z.items():
            if k in ('target','near_target'):continue
            if b is not None:
                a[k+'_available']+=1;a[k+'_fail']+=not win(t,b);m[k].append(t[0]-b[0])
                if loc and not rank:a['loc_rankfail_'+k+'_fail']+=not win(t,b)
        # exclusive cause assigned against near true peak, no precedence ambiguity
        same=not win(t,z['all_same']);near=not win(t,z['all_near']);off=not win(t,z['all_off']);selfoff=not win(t,z['off_target'])
        a[f'flags_same{int(same)}_near{int(near)}_off{int(off)}_self{int(selfoff)}']+=1
        if loc and not rank:a[f'loc_rankfail_same{int(same)}_near{int(near)}_off{int(off)}']+=1
        if r['neg'] is not None:a['matched_neg_n']+=1;a['matched_neg_fail']+=t[0]<=r['neg'];m['matched_neg'].append(t[0]-r['neg'])
    return dict(counts=dict(a),median_margins={k:float(np.median(v)) for k,v in m.items()})
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    D=J(B/'segment-receipt.json');C=D['clips'];rows=D['rows'];old=J(OLD/'private-outer.json');oldmap={(r['i'],r['mode']):r for r in old};eligible=sorted({r['i']for r in old});m,mu,sd,_=load_init();m.eval();F0,*_=prepare()
    Q=R/'v1366_normalized/check';M=J(Q/'check-manifest.json');assert sha(Q/'check-audio.npz')==M['audio_sha'];A=np.load(Q/'check-audio.npz');lp={};t=time.monotonic()
    with torch.no_grad():
        for i in eligible:
            c=C[i]
            if c['split']=='exposed_check':
                y=A[c['key']];assert H(y)==c['pcm_sha'];x=(extract(y)-mu)/sd
            else:x=F0[ast.literal_eval(c['key'])]
            z=m.trunk(torch.tensor(x)[None],return_hidden=True)[0][0];lp[i]=log_softmax(z,-1).numpy()
    g=collections.defaultdict(list);out=[];cells=0;parity=0
    for i in eligible:
        c=C[i];q=c['q'];k=len(q);qs=[q,c['foil']]+c['absent'];ix=c['jitter']['0'];lo=rows[ix[0]]['start'];hi=rows[ix[-1]]['end'];L=hi-lo;j=c['unrelated']
        for mode,lengths in [('oracle_length',[L]),('shared_length_bank',[k*d for d in (4,6,8,10)])]:
            v,s,d=scan(lp[i],qs,lengths);end=s+d;cells+=v.size
            ov=np.maximum(0,np.minimum(end,hi)-np.maximum(s,lo));iou=ov/(d+L-ov);near=(iou>=.5)&(np.abs(end-hi)<=8)
            z=reduce(v,near);r=oldmap[i,mode];assert r['chosen_near']==bool(near[z['target'][1]])
            neg=None
            if j is not None and min(lengths)<=len(lp[j]):
                w,_,_=scan(lp[j],[q],lengths);cells+=w.size;neg=float(w.max())
            for key,val in [('best',z['target'][0]),('other',z['global_comp'][0]),('nearbest',z['near_target'][0] if z['near_target'] else None),('wrongtime',z['off_target'][0] if z['off_target'] else None),('neg',neg)]:
                if val is None:assert r[key] is None
                else:parity=max(parity,abs(val-r[key]))
            rec=dict(i=i,mode=mode,red=z,chosen_near=r['chosen_near'],neg=neg)
            out.append(rec);g[c['split'],c['source'],c['condition'],mode].append(rec)
    assert parity<1e-7
    agg={'|'.join(k):aggregate(v)for k,v in g.items()}
    (P/'private-competition.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    (P/'public-aggregate.json').write_text(json.dumps(dict(scope='exposed max scores, same frozen score cube and nominal geometry, diagnostic not FAR',base=D['base'],parent_receipt_sha=sha(OLD/'private-outer.json'),forwards=len(lp),cells=int(cells),parity=parity,seconds=time.monotonic()-t,groups=agg),indent=2)+'\n')
    for k,a in agg.items():
        if 'exposed_check' in k and 'white5' in k:print(k,json.dumps(a),flush=True)
    print('forwards',len(lp),'cells',cells,'parity',parity,'seconds',time.monotonic()-t,flush=True)
if __name__=='__main__':main()
