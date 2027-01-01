"""Direct frozen phone posteriors on the reconstructed exposed V1350 CAL.
No trained query head; compare ordered recent-end and unrestricted terms."""
from pathlib import Path
import sys,json,collections,numpy as np,torch
from torch.nn.functional import log_softmax
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1352_local_phone'
sys.path.insert(0,str(R/'v1351_completion'))
from cal_trace import read_streams
from evidence import ARMS,load_encoder,Local,extract,sha,J
from runtime import callbacks,match
def slot_scores(lp,q,ends,window=64):
    # Each row contains contiguous observed frames; left padding is impossible.
    idx=ends[:,None]-window+np.arange(window)[None,:];valid=idx>=0
    a=lp[np.maximum(idx,0)][:,:,q];a=np.where(valid[:,:,None],a,-np.inf)
    d=a[:,:,0];u=np.where(valid,0.,-np.inf)
    for j in range(1,len(q)):
        d=a[:,:,j]+np.c_[np.full(len(a),-np.inf),np.logaddexp.accumulate(d,axis=1)[:,:-1]]
        u=np.where(valid,np.c_[np.full(len(a),-np.inf),np.logaddexp.accumulate(u,axis=1)[:,:-1]],-np.inf)
    res=[]
    for n in (64,4):
        x=np.logaddexp.reduce(d[:,-n:],axis=1);y=np.logaddexp.reduce(u[:,-n:],axis=1)
        z=np.full(len(x),-1e6);ok=np.isfinite(y);z[ok]=(x[ok]-y[ok])/len(q);res.append(z)
    return res
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    keys,Q,streams=read_streams();m,mu,sd,base=load_encoder('baseline');ms={'frozen':m};fitsha={'frozen':base}
    for a in ARMS[1:]:
        f=B/(a+'-model.pt');fit=J(B/(a+'-fit.json'))
        if sha(f)!=fit['sha']or fit['base_encoder_sha']!=base or fit['manifest_sha']!=sha(B/'manifest.json'):raise ValueError('fit')
        m=Local(64).eval();m.load_state_dict(torch.load(f,weights_only=True));ms[a]=m;fitsha[a]=fit['sha']
    ag={};trace={};calls=0;scored=0
    for a,m in ms.items():
        ag[a]={}
        for k,s in streams.items():
            x=(extract(s['pcm'])-mu)/sd
            with torch.no_grad():lp=log_softmax(m(torch.tensor(x)[None])[0],dim=-1).numpy()
            calls+=1;ends=np.arange(8,len(lp)+1,4)
            vals=np.asarray([slot_scores(lp,q,ends)for q in Q]).transpose(1,2,0);scored+=vals.size
            ints=[(i['query'],i['start'],i['end'])for i in s['intents']]
            row=dict(seconds=len(s['pcm'])/16000,pcm_sha=s['pcm_sha'],unknown=s['unknown'],windows=len(ends),intents=len(ints),modes={});ag[a][k]=row
            for i,mode in enumerate(('all64','recent4')):
                z=vals[i];trace[a+'|'+k+'|'+mode]=z;trace[a+'|'+k+'|ends']=ends
                # Fixed score cuts, not fitted. Ratios are diagnostic probabilities of one slot per phone, not calibrated keyword posterior.
                rr={str(t):dict(match(callbacks(z,ends,keys,np.log(t)),ints))for t in (.025,.05,.1,.2)}
                # Pool same-stream endpoint contrast; never call this a held-out ROC.
                peaks=[];background=np.ones(len(ends),bool)
                for q,st,en in ints:
                    v=(ends*160>=en)&(ends*160<=en+8000);background&=~((ends*160>=st)&(ends*160<=en+8000))
                    if v.any():peaks.append(float(z[v,keys.index(q)].max()))
                bg=z[background].max(1)
                row['modes'][mode]=dict(fixed=rr,correct_peak_median=float(np.median(peaks)),background_p95=float(np.percentile(bg,95)),peak_exceeds_background_p95=int(sum(v>np.percentile(bg,95)for v in peaks)))
            print(a,k,len(ends),flush=True)
    np.savez_compressed(P/'stream-trace.npz',**trace);(P/'stream-aggregate.json').write_text(json.dumps(dict(scope='V1350 exposed CAL; fixed score cuts, not locked evaluation; normalized ordered posterior evidence, no query head, no KWS acceptance',forwards=calls,query_mode_scores=scored,fitsha=fitsha,arms=ag,trace_sha=sha(P/'stream-trace.npz')),indent=2)+'\n')
if __name__=='__main__':main()
