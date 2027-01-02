from pathlib import Path
import copy,json,time,collections,numpy as np,torch
from torch.nn import functional as F
from train_margin import prepare,load_init,sha,H,extract
from conditioning import features,widen,augment
P=Path(__file__).resolve().parent
ARMS=('control','conditioned','consistency')
def main():
    torch.set_num_threads(3);torch.set_num_interop_threads(1)
    template,mu,sd,_=load_init();X,T,G,M,w,S,PCM=prepare();template=template.trunk
    clean={k:x for k,x in PCM.items()if k[1]=='clean'}
    F0={};R=[];mass=np.zeros(40);roots=collections.defaultdict(list)
    for k,pcm in clean.items():
        pair,_,role=k;g=G[pair,role]
        for j,kind in enumerate(('local','context')):
            v=augment(pcm,[1372,*map(ord,str(pair)),j],(g['start'],g['end']),kind);kk=(pair,kind,role);PCM[kk]=v;T[kk]=T[k]
    for k,pcm in PCM.items():
        a=extract(pcm);assert len(a)==len(T[k][0]);F0[k]=features(a,mu,sd,True)
        R.append(dict(key=str(k),pcm_sha=H(pcm),feature_sha=H(F0[k]),target_sha=H(T[k][0]),valid_frames=int(T[k][1].sum())))
        if k[1]=='clean':mass+=T[k][0].sum(0)
    (P/'floor-feature-receipt.json').write_text(json.dumps(R,separators=(',',':'))+'\n')
    # identical 192 steps, each contains both clean and varied noisy versions for 3 pairs, both roles.
    # all weights from same exact warm checkpoint; only new input channels added.
    rng=np.random.default_rng(1372);schedule=[]
    for step,batch in enumerate(S):
        choices=[(p,str(rng.choice(['white5','local','context'])))for p,c in batch[:3]]
        schedule.append(choices)
    # 192 steps original schedule, repeat 2 epochs with independently selected augment mode.
    schedule+= [[(p,str(rng.choice(['white5','local','context'])))for p,c in batch[:3]]for batch in S]
    (P/'floor-schedule.json').write_text(json.dumps(schedule,separators=(',',':'))+'\n')
    for arm in ARMS:
        torch.manual_seed(1372);m=widen(copy.deepcopy(template));opt=torch.optim.AdamW(m.parameters(),lr=.0007);stats=collections.Counter();losses=[];start=time.monotonic()
        for step,batch in enumerate(schedule):
            pairs=[(p,c,i)for p,c in batch for i in (0,1)];keys=[(p,'clean',i)for p,c,i in pairs]+pairs;N=max(len(F0[k])for k in keys);n=len(pairs);x=np.zeros((2*n,N,80),np.float32);y=np.zeros((2*n,N,40),np.float32);v=np.zeros((2*n,N),bool)
            for j,k in enumerate(keys):
                t=len(F0[k]);x[j,:t]=F0[k];y[j,:t],v[j,:t]=T[k]
            if arm=='control':x[:,:,40:]=0
            z=m(torch.tensor(x));lp=F.log_softmax(z,-1);Y=torch.tensor(y);V=torch.tensor(v);weighted=Y*w;ce=-(lp*weighted).sum(-1)[V].sum()/weighted.sum(-1)[V].sum()
            # Stop-gradient clean side, only actual labelled same-waveform clean/noisy coordinates.
            good=V[:n]&V[n:]&(Y[:n,:,:39].max(-1).values>=.65)&(Y[n:,:,:39].max(-1).values>=.65)
            teacher=F.softmax(z[:n].detach()/2,-1);kl=F.kl_div(F.log_softmax(z[n:]/2,-1),teacher,reduction='none').sum(-1)
            consistency=4*kl[good].mean() if good.any() else ce*0
            loss=ce+(.5*consistency if arm=='consistency' else 0);assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
            stats['presentations']+=len(keys);stats['paired_frames']+=int(good.sum());stats['valid_frames']+=int(V.sum());stats.update(c for _,c,_ in pairs);losses.append([float(ce.detach()),float(consistency.detach())])
            if (step+1)%96==0:print(arm,step+1,np.mean(losses[-32:],0).tolist(),round(time.monotonic()-start,1),flush=True)
        f=P/(arm+'-model.pt');torch.save(m.state_dict(),f)
        (P/(arm+'-fit.json')).write_text(json.dumps(dict(sha=sha(f),params=sum(p.numel()for p in m.parameters()),base='8ba359260ee3ff391018fe2e57bd3552eb4b6024443c183d0e95252427a74d7b',updates=len(schedule),counts=stats,last32=np.mean(losses[-32:],0).tolist(),schedule_sha=sha(P/'floor-schedule.json'),features_sha=sha(P/'floor-feature-receipt.json'),seconds=time.monotonic()-start),indent=2)+'\n')
if __name__=='__main__':main()
