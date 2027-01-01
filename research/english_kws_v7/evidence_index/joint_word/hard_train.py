"""Post-exposure repair: explicit same-time sibling/unrelated negatives.
TRAIN only, exactly the original schedule/budget; CHECK exposed, no promotion.
"""
import json,time
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from joint import Joint
from train import load,J,sha,batch
P=Path(__file__).resolve().parent
def main():
    torch.set_num_threads(3);torch.set_num_interop_threads(1);D,X=load();S=J(P/'schedule.json');F0=J(P/'fit.json')
    assert len(S)==384 and sha(P/'schedule.json')==F0['schedule_sha'];torch.manual_seed(1337);m=Joint();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);losses=[];cnt=np.zeros(2,dtype=np.int64);t0=time.monotonic()
    for step,sel in enumerate(S):
        x,q,pos,neg,aux=batch(D,X,sel);z=m(x,q);p=z[:,:,:,0];b=torch.arange(len(sel))
        # Matched-time adversary: explicit sibling and unrelated negative term,
        # not averaged down by long background. No true-repeat ownership labels.
        mask=pos[:,0,:];sib=p[:,1,:][mask];wrong=p[:,2,:][mask];target=p[:,0,:][mask]
        bg=neg.clone();bg[:,1,:]&=~mask;bg[:,2,:]&=~mask
        own=.4*F.softplus(-target).mean()+.2*F.softplus(sib).mean()+.2*F.softplus(wrong).mean()+.2*F.softplus(p[bg]).mean()
        boundary=.5*(F.cross_entropy(z[b,0,aux[:,0],1:],aux[:,1])+F.cross_entropy(z[b,1,aux[:,0],1:],aux[:,1]));loss=own+.5*boundary
        if not torch.isfinite(loss):raise ValueError('loss')
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step()
        cnt+=np.array([mask.sum().item(),2*mask.sum().item()]);losses.append([float(own.detach()),float(boundary.detach())])
        if (step+1)%96==0:print(step+1,np.mean(losses[-32:],0),round(time.monotonic()-t0,1),flush=True)
    f=P/'hard_window-model.pt';torch.save(dict(state=m.state_dict(),arm='hard_window'),f)
    (P/'hard-fit.json').write_text(json.dumps(dict(arm='hard_window',params=sum(p.numel()for p in m.parameters()),updates=len(S),examples=len(S)*12,matched_time_positive_negative_frames=cnt.tolist(),last32=np.mean(losses[-32:],0).tolist(),model_sha=sha(f),fit_seconds=time.monotonic()-t0,baseline_fit_sha=sha(P/'fit.json'),schedule_sha=sha(P/'schedule.json'),scope='Post-exposure diagnosis, same train inputs, no CHECK fitting; no independent promotion.'),indent=2)+'\n')
if __name__=='__main__':main()
