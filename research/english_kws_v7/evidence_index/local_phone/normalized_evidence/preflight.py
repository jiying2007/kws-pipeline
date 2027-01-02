"""Frozen TRAIN only shadow intervention. No fit, no threshold selection.
All cases use same 8 lexically absent queries (native transcript paths) per clip.
Blank-labelled frames are native-mark proxies, not verified silence.
"""
import sys,json,time,collections,hashlib
from pathlib import Path
import numpy as np,torch
from train_margin import prepare,load_init,sha
if "--v1" in sys.argv:
    from normalized_v1 import shadows,MODES
else:
    from normalized import shadows,MODES
from hard_bank import scores
from bottleneck import numpy_path
from train_margin import extract
P=Path(__file__).resolve().parent;R=P.parent
WEIGHTS={'dense':'0953976d1282f256f8776358595b3cd0f6b19cc063a5f31ac0bae45d8efb78b8','margin_event':'5d151c7f4175bf7cf9e62e24308963f6bd5b20ee226b6f964b29462e9525dd4f'}
def summarize(xs):
    x=np.array(xs,float)
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),p90=float(np.quantile(x,.9)))
def score_summary(rows):
    a=np.asarray(rows,float);return dict(rows=len(a),positive=summarize(a[:,0]),foil=summarize(a[:,1]),absent_max=summarize(a[:,2]),relative_correct=int((a[:,0]>np.maximum(a[:,1],a[:,2])).sum()),fixed_gate={str(t):dict(positive=int((a[:,0]>=t).sum()),foil=int((a[:,1]>=t).sum()),absent=int((a[:,2]>=t).sum()),joint_correct=int(((a[:,0]>=t)&(a[:,1]<t)&(a[:,2]<t)).sum()))for t in (-1,0,.5,1)})
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);start=time.monotonic()
    F0,T,G,M,w,S=prepare()
    rng=np.random.default_rng(1366)
    # All 2292 conditions; sample fixed absent words per role independent of scores.
    banks={}
    for k,g in sorted(G.items()):
        b=sorted(g['absent']);idx=rng.choice(len(b),size=min(8,len(b)),replace=False);banks[k]=[b[i]for i in idx]
    bank_sha=hashlib.sha256(repr(banks).encode()).hexdigest()
    output={};n_cells=0
    for arm,hsh in WEIGHTS.items():
        m,mu,sd,_=load_init();f=R/'v1365_margin'/(arm+'-model.pt');assert sha(f)==hsh;m.load_state_dict(torch.load(f,weights_only=True));m.eval()
        d=collections.defaultdict(lambda:collections.defaultdict(list));cells=0;zero=0.;fact=0.;mass=0.;shared=0.;actual_blank=collections.defaultdict(list)
        with torch.no_grad():
            for j,k in enumerate(sorted(F0)):
                p,c,i=k;g=G[p,i];x=torch.tensor(F0[k])[None];z,h=m.trunk(x,return_hidden=True);delta=2*torch.tanh(m.residual(h));a=shadows(z,delta);az=shadows(z,torch.zeros_like(delta));ash=shadows(z,delta+1)
                zero=max(zero,max(float((az[q][1]-az['trunk'][1]).abs().max())for q in MODES[1:]))
                shared=max(shared,float((ash['factor'][1]-a['factor'][1]).abs().max()))
                fact=max(fact,float((a['factor'][0][...,39]-a['trunk'][0][...,39]).abs().max()))
                mass=max(mass,max(float((a[q][0].exp().sum(-1)-1).abs().max())for q in ('joint','factor')))
                Y,W=T[k];blank=W&(Y[:,39]>=.9);speech=W&(Y[:,:39].max(1)>=.9);ends=(np.arange(len(F0[k]))+1)*160;pos=(ends>=g['end'])&(ends<=g['end']+2560)
                if not pos.any():continue
                words=[g['q'],g['foil']]+banks[p,i];assert g['foil_clear']
                for mode,(lp,e) in a.items():
                    v=e[0].numpy();s=scores(v,words);cells+=s.size
                    best=np.array([s[0,pos].max(),s[1].max(),s[2:].max()])
                    d[mode,c]['scores'].append(best)
                    for name,mask in [('blank_proxy',blank),('phone_proxy',speech)]:
                        if mask.any():
                            d[mode,c][name+'_max_e'].extend(v[mask].max(-1).tolist())
                            if lp is not None:d[mode,c][name+'_blank_probability'].extend(lp[0,:,39].exp().numpy()[mask].tolist())
                if (j+1)%500==0:print(arm,j+1,round(time.monotonic()-start,1),flush=True)
            # Digital silence and white noise at diverse RMS; independent generated fixture, no intent.
            for rms in (0,.001,.01,.05):
                y=np.random.default_rng(1366).normal(size=16000)*rms;pcm=np.clip(np.round(y*32768),-32768,32767).astype(np.int16)
                # extract uses signed int16 PCM exactly as train
                x=torch.tensor((extract(pcm)-mu)/sd)[None]
                z,h=m.trunk(x,return_hidden=True)
                for mode,(lp,e)in shadows(z,2*torch.tanh(m.residual(h))).items():
                    actual_blank[mode].append(dict(rms=rms,frames=e.shape[1],max_e=float(e.max()),median_max_e=float(e.amax(-1).median()),blank_mean=None if lp is None else float(lp[...,39].exp().mean())))
        result={mode+'|'+c:{name:(score_summary(xs)if name=='scores'else summarize(xs))for name,xs in items.items()}for (mode,c),items in d.items()}
        output[arm]=dict(sha=hsh,score_cells=cells,zero_residual_max_abs=zero,factor_blank_max_abs=fact,factor_shared_shift_max_abs=shared,probability_mass_max_abs=mass,groups=result,digital_background=actual_blank)
        n_cells+=cells
    result=dict(scope='exposed TRAIN frozen weights and same PCM; native label proxies; screening is clip-level not continuous FAR',views=len(F0),bank_sha=bank_sha,score_cells=n_cells,models=output,seconds=time.monotonic()-start)
    (P/('preflight-v1-aggregate.json' if '--v1' in sys.argv else 'preflight-aggregate.json')).write_text(json.dumps(result,indent=2)+'\n');print('DONE',len(F0),n_cells,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
