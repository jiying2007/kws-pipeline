"""Fresh no-fit board, complete contiguous path, competing equal-length and streaming.
Both roles and all unsupported rows retained. No held audio used for fitting."""
from pathlib import Path
import sys,json,collections,time,numpy as np,torch
from torch.nn.functional import log_softmax
P=Path(__file__).resolve().parent;R=P.parent
sys.path[:0]=[str(P),str(R/'v1353_alignment'),str(R/'v1347_reciprocal')]
from mine import prior_model,sha,H,Local,ARMS,J,ids
from train_data import extract
from ownership import raw_competing,fixed_competing
from evidence import ordered
from runtime import callbacks,match
from segment import numpy_score,stream_scores
def models():
    base,mu,sd,b=prior_model();out={'prior_open':base.eval()};fit={'prior_open':b}
    for a in ARMS:
        f=P/(a+'-model.pt');j=J(P/(a+'-fit.json'))
        if sha(f)!=j['sha']or j['base']!=b or j['schedule_sha']!=sha(P/'schedule.json')or j['feature_sha']!=sha(P/'feature-receipt.json')or j['lexical_sha']!=sha(P/'lexical-receipt.json'):raise ValueError('fit identity')
        m=Local(64);m.load_state_dict(torch.load(f,weights_only=True));out[a]=m.eval();fit[a]=j['sha']
    return out,mu,sd,fit
def body(lp,r,qs):
    q=qs[r['family']][r['role']];fo=qs[r['family']][1-r['role']];n=len(lp);t=(np.arange(n)+1)*160-640
    if r['span'] is None:return None,None,None
    a,b=[v+r['mark_offset']for v in r['span']];v=(t>=a)&(t<b)
    if int(v.sum())<len(q):return None,None,None
    other=[z for i,zs in qs.items()for z in zs if i!=r['family']and len(z)==len(q)]
    z=lp[v];c=[]
    for fn in (numpy_score,fixed_competing):
        p=fn(z,list(q));f=fn(z,list(fo));o=max([fn(z,list(w))for w in other],default=-1e6);c.append([p,f,o])
    crit=None
    if r['qualified']and len(r['body_marks'])==len(q):
        a,b,_=r['body_marks'][r['critical']];v=(t>=a+r['mark_offset'])&(t<b+r['mark_offset'])
        if v.any():
            s=np.exp(lp[v]).mean(0);i=q[r['critical']];j=fo[r['critical']];crit=[float(s[i]),float(s[j]),int(s.argmax())==i]
    return c,crit,int(len(z))
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);ms,mu,sd,fit=models();d=J(P/'check-manifest.json');f=P/'check-audio.npz';Z=np.load(f)
    if sha(f)!=d['audio_sha']:raise ValueError('PCM archive')
    D=d['rows'];qs={r['family']:[ids(q)for q in r['qs']]for r in D};keys=[2*i+j for i in sorted(qs)for j in (0,1)if any(r['family']==i and r['intent']for r in D)];Q=[list(qs[k//2][k%2])for k in keys];rows=[];streams={};trace={};stats={};calls=0;scores=0
    for r in D:
        y=Z[r['pcm_key']]
        if H(y)!=r['pcm_sha']:raise ValueError('PCM')
    for a,m in ms.items():
        for r in D:
            y=Z[r['pcm_key']];x=(extract(y)-mu)/sd
            with torch.no_grad():lp=log_softmax(m(torch.tensor(x)[None])[0],dim=-1).numpy()
            z,crit,n=body(lp,r,qs);rows.append(dict(key=r['pcm_key'],arm=a,pair=r['pair'],role=r['role'],root=r['root'],condition=r['condition'],family=r['family'],qualified=r['qualified'],intent=r['intent'],pcm_sha=r['pcm_sha'],scores=z,critical=crit,body_frames=n))
        print(a,'body',len(D),flush=True)
        stats[a]={}
        for root in ('piper','kitten'):
            for cond in ('clean','white5'):
                group=root+'|'+cond;rs=[r for r in D if r['root']==root and r['condition']==cond];rng=np.random.default_rng(135601);rs=[rs[i]for i in rng.permutation(len(rs))];parts=[];ints=[];offset=0;unknown=0
                for r in rs:
                    y=Z[r['pcm_key']]
                    if r['intent']:
                        if r['span']is None:unknown+=1
                        else:
                            s,e=r['span'];ints.append((2*r['family']+r['role'],int(round(s+r['mark_offset']+offset)),int(round(e+r['mark_offset']+offset))))
                    parts.extend([y,np.zeros(3200,np.int16)]);offset+=len(y)+3200
                pcm=np.concatenate(parts);j=dict(pcm_sha=H(pcm),intents=ints,unknown=unknown,seconds=len(pcm)/16000)
                if group in streams and streams[group]!=j:raise ValueError('stream identity')
                streams[group]=j
                x=(extract(pcm)-mu)/sd
                with torch.no_grad():lp=log_softmax(m(torch.tensor(x)[None])[0],dim=-1).numpy()
                calls+=1;ends=np.arange(8,len(lp)+1,4);out={}
                both=np.asarray([raw_competing(lp,q,ends)for q in Q]);
                for mi,mode in enumerate(('raw','compete')):
                    z=both[:,mi,:].T
                    scores+=z.size;trace[a+'|'+group+'|'+mode]=z
                    out[mode]={'fixed':{str(th):dict(match(callbacks(z,ends,keys,np.log(th)),ints))for th in (.025,.05,.1,.2)},'windows':len(ends),'queries':len(Q)}
                    peaks=[];bg=np.ones(len(ends),bool)
                    for q,s,e in ints:
                        v=(ends*160>=e)&(ends*160<=e+8000);bg&=~((ends*160>=s)&(ends*160<=e+8000))
                        if v.any():peaks.append(float(z[v,keys.index(q)].max()))
                    b=z[bg].max(1);out[mode]['correct_peak_median']=float(np.median(peaks));out[mode]['background_p95']=float(np.percentile(b,95));out[mode]['peak_exceeds_bg_p95']=int(sum(x>np.percentile(b,95)for x in peaks))
                trace[a+'|'+group+'|ends']=ends;stats[a][group]=out
                print(a,group,'stream',len(ends),flush=True)
    np.savez_compressed(P/'stream-trace.npz',**trace);(P/'stream-aggregate.json').write_text(json.dumps(dict(scope='fresh board frozen before training, fixed cuts not calibrated or product gate; all observed frame release grid, no future',fits=fit,model_forwards=calls,query_mode_scores=scores,streams=streams,arms=stats,trace_sha=sha(P/'stream-trace.npz')),indent=2)+'\n')
    (P/'body-receipt.json').write_text(json.dumps(dict(fits=fit,actual=len(rows),rows=rows),separators=(',',':'))+'\n');print('done',len(rows),calls,scores,flush=True)
if __name__=='__main__':main()
