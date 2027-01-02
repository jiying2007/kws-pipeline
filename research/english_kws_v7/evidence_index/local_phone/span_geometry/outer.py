"""Unknown outer boundary search, equal-bin score with fixed or shared duration bank.
Not event FAR: complete utterance maxima, oracle duration arm is privileged.
"""
from pathlib import Path
import ast,collections,json,time,numpy as np,torch
from torch.nn.functional import log_softmax
from train_margin import prepare,load_init,J,sha,H,extract
from geometry import midpoint
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1367_segment_moment'
def scan(lp,qs,lengths):
    q=np.asarray(qs,int);k=q.shape[1];n=len(lp);p=np.r_[np.zeros((1,lp.shape[1])),np.cumsum(lp,axis=0,dtype=np.float64)]
    vals=[];starts=[];lens=[]
    for L in sorted(set(lengths)):
        if not k<=L<=n:continue
        ix=np.arange(n-L+1);b=np.arange(k+1)*L//k
        t=(p[ix[:,None]+b[1:]]-p[ix[:,None]+b[:-1]])/np.diff(b)[None,:,None]
        a=t[:,np.arange(k)[None,:],q].mean(-1)
        vals.append(a);starts.extend(ix.tolist());lens.extend([L]*len(ix))
    return np.concatenate(vals,axis=0),np.array(starts),np.array(lens)
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    D=J(B/'segment-receipt.json');C=D['clips'];rows=D['rows'];old=J(P/'private-geometry.json');eligible={r['i']for r in old};m,mu,sd,_=load_init();m.eval();F0,*_=prepare()
    Q=R/'v1366_normalized/check';M=J(Q/'check-manifest.json');assert sha(Q/'check-audio.npz')==M['audio_sha'];A=np.load(Q/'check-audio.npz');lp={};t=time.monotonic()
    with torch.no_grad():
        for i in sorted(eligible):
            c=C[i]
            if c['split']=='exposed_check':
                y=A[c['key']];assert H(y)==c['pcm_sha'];x=(extract(y)-mu)/sd
            else:x=F0[ast.literal_eval(c['key'])]
            z=m.trunk(torch.tensor(x)[None],return_hidden=True)[0][0];lp[i]=log_softmax(z,-1).numpy()
    g=collections.defaultdict(list);out=[];cells=0;parity=0
    for i in sorted(eligible):
        c=C[i];q=c['q'];k=len(q);qs=[q,c['foil']]+c['absent'];ix=c['jitter']['0'];lo=rows[ix[0]]['start'];hi=rows[ix[-1]]['end'];L=hi-lo;j=c['unrelated'];original=next(r for r in old if r['i']==i)
        for mode,lengths in [('oracle_length',[L]),('shared_length_bank',[k*d for d in (4,6,8,10)])]:
            v,s,d=scan(lp[i],qs,lengths);end=s+d;cells+=v.size
            # Accept >=50% IoU and ending within ±80ms of nominal support end.
            ov=np.maximum(0,np.minimum(end,hi)-np.maximum(s,lo));iou=ov/(d+L-ov);near=(iou>=.5)&(np.abs(end-hi)<=8)
            if mode=='oracle_length':parity=max(parity,float(np.max(np.abs(v[s==lo][0]-original['scores']['equal']))))
            chosen=int(np.argmax(v[:,0]));best=float(v[chosen,0]);other=float(np.max(v[:,1:]));wrongtime=float(np.max(v[~near,0]))if (~near).any()else None;nearbest=float(np.max(v[near,0]))if near.any()else None
            neg=None
            if j is not None:
                # shared lengths for both clips; same privileged target length in oracle arm.
                if min(lengths)<=len(lp[j]):
                    vv,_,_=scan(lp[j],[q],lengths);cells+=vv.size;neg=float(vv.max())
            z=dict(i=i,mode=mode,best=best,other=other,neg=neg,nearbest=nearbest,wrongtime=wrongtime,chosen_near=bool(near[chosen]),end_error=int(end[chosen]-hi),iou=float(iou[chosen]),n_windows=len(s),n_near=int(near.sum()))
            out.append(z);g[c['split'],c['source'],c['condition'],mode].append(z)
    assert parity<1e-7
    def auc(a,b):
        d=np.array(a)[:,None]-np.array(b)[None,:];return float(np.mean((d>0)+.5*(d==0)))
    agg={}
    for key,rr in g.items():
        u=[(r['best'],r['neg'])for r in rr if r['neg'] is not None]
        a=[r for r in rr if r['nearbest'] is not None and r['wrongtime'] is not None]
        agg['|'.join(key)]=dict(n=len(rr),near_available=sum(r['n_near']>0 for r in rr),best_near=sum(r['chosen_near']for r in rr),best_near_and_all_query_win=sum(r['chosen_near']and r['best']>r['other']for r in rr),all_query_win=sum(r['best']>r['other']for r in rr),near_vs_wrong_n=len(a),near_vs_wrong_win=sum(r['nearbest']>r['wrongtime']for r in a),unrelated_n=len(u),unrelated_win=sum(x>y for x,y in u),unrelated_auc=auc(*zip(*u))if u else None,median_abs_end_error_frames=float(np.median([abs(r['end_error'])for r in rr])),median_iou=float(np.median([r['iou']for r in rr])))
    (P/'private-outer.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    (P/'outer-aggregate.json').write_text(json.dumps(dict(scope='exposed utterance max, nominal support end +/- 8 frames and IoU >= .5; no event FAR or calibration; oracle and fixed shared length bank',base=D['base'],forwards=len(lp),cells=int(cells),parity=parity,seconds=time.monotonic()-t,groups=agg),indent=2)+'\n')
    for k,v in agg.items():print(k,v,flush=True)
    print('cells',cells,'parity',parity,'seconds',time.monotonic()-t,flush=True)
if __name__=='__main__':main()
