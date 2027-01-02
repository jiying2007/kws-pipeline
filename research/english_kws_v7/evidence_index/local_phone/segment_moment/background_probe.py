"""Same query and segment support geometry on explicit generated silence/noise.
No VAD or continuous FAR claim; RMS is fixed, not speech-relative SNR."""
from pathlib import Path
import json,collections,hashlib,numpy as np,torch
from torch.nn import functional as F
from segment_features import prefix,feature,Head,MODES
from train_margin import load_init,extract
P=Path(__file__).resolve().parent
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    D=json.loads((P/'segment-receipt.json').read_text());rows=D['rows'];C=D['clips'];m,mu,sd,_=load_init();m.eval();pred={'trunk':np.load(P/'segment-cache.npz')['trunk']};heads={}
    for mode in MODES:
        pred[mode]=np.load(P/(mode+'-pred.npy'));z=torch.load(P/(mode+'-head.pt'),weights_only=True);h=Head();h.load_state_dict(z['model']);h.eval();heads[mode]=(h,z['mean'].numpy(),z['std'].numpy())
    A=collections.defaultdict(list);receipts=[]
    with torch.no_grad():
        for mode0,rms in [('silence',0),('white_rms_003',.03),('white_rms_010',.1)]:
            pcm=np.clip(np.rint(np.random.default_rng(136701).normal(size=16000*12)*rms*32768),-32768,32767).astype(np.int16)
            z,h=m.trunk(torch.tensor((extract(pcm)-mu)/sd)[None],return_hidden=True);hh=h[0].numpy();lp=F.log_softmax(z[0],-1).numpy();p=prefix(hh);X={mode:[]for mode in MODES};Q=[];B=[];I=[]
            for i,c in enumerate(C):
                if c['split']=='head_fit':continue
                ix=c['jitter']['0'];q=c['q']
                if len(ix)!=len(q)or min(ix)<0:continue
                lo=min(rows[t]['start']for t in ix);hi=max(rows[t]['end']for t in ix)
                start=32+int(hashlib.sha256(c['key'].encode()).hexdigest()[:8],16)%(len(hh)-hi+lo-64)
                kk=[]
                for t,l in zip(ix,q):
                    a=start+rows[t]['start']-lo;b=start+rows[t]['end']-lo
                    kk.append(len(Q));Q.append(l);B.append(float(lp[a:b,l].mean()))
                    for mode in MODES:X[mode].append(feature(hh,p,a,b,mode))
                I.append((i,ix,kk))
            Q=np.array(Q);B={'trunk':np.array(B)}
            for mode,(head,mu0,sd0)in heads.items():
                xx=(np.array(X[mode])-mu0)/sd0;z=F.log_softmax(head(torch.tensor(xx)),-1).numpy();B[mode]=z[np.arange(len(Q)),Q]
            for i,ix,kk in I:
                c=C[i];g=(c['split'],c['source'],c['condition'],mode0)
                for mode in pred:
                    pos=float(pred[mode][ix,c['q']].mean());neg=float(B[mode][kk].mean());A[(mode,)+g].append([pos,neg])
            receipts.append(dict(background=mode0,rms=rms,pcm_sha=hashlib.sha256(pcm.tobytes()).hexdigest(),query_intervals=len(I),segments=len(Q)))
    result={}
    for g,v in A.items():
        a=np.array(v);d=a[:,0]-a[:,1];result['|'.join(g)]=dict(rows=len(a),positive_higher=int((d>0).sum()),median_positive=float(np.median(a[:,0])),median_background=float(np.median(a[:,1])),median_margin=float(np.median(d)))
    (P/'background-aggregate.json').write_text(json.dumps(dict(scope='actual deterministic digital silence/white noise, same query/physical slot geometry; no event FAR',background=receipts,groups=result),indent=2)+'\n');print(receipts,flush=True)
if __name__=='__main__':main()
