import json,time,hashlib
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from joint import Joint,state
P=Path(__file__).resolve().parent
def J(p):return json.loads(p.read_text())
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def load():
    D=J(P/'manifest.json');z=P/'features.npz'
    if sha(z)!=D['archive_sha']:raise ValueError('feature archive')
    f=np.load(z);mu=np.array(D['train_mean'],np.float32);sd=np.array(D['train_scale'],np.float32)
    X={}
    for r in D['rows']:
        a=f[r['key']]
        if hashlib.sha256(a.tobytes()).hexdigest()!=r['feature_sha']:raise ValueError('feature identity')
        X[r['key']]=(a-mu)/sd
    return D,X
def batch(D,X,sel,energy=False):
    rows=[D['rows'][i] for i,_,_ in sel];n=max(r['frames']for r in rows);B=len(rows);x=np.zeros((B,n,40),np.float32);qs=[];pos=np.zeros((B,3,n),bool);neg=np.zeros_like(pos);aux=[]
    for j,(r,(_,wrong,wr)) in enumerate(zip(rows,sel)):
        a=X[r['key']];t=len(a);x[j,:t]=np.repeat(a.mean(1,keepdims=True),40,axis=1)if energy else a
        v=D['families'][r['family']];qs.append([v['queries'][r['role']],v['queries'][1-r['role']],D['families'][wrong]['queries'][wr]])
        clock=(np.arange(t)+1)*160;s,e=r['span'];bg=(clock<s-640)|(clock>e+8000)
        neg[j,0,:t]=bg;neg[j,2,:t]=True
        if r['ambiguous']:neg[j,1,:t]=bg
        else:
            pos[j,0,:t]=(clock>=e+1280)&(clock<=e+5120)
            neg[j,1,:t]=True
        release=min(t-1,(e+2880+159)//160-1);aux.append((release,state(r['role'],r['onset'],r['ambiguous'])))
    if (pos&neg).any() or not(pos.any() and neg.any()):raise ValueError('mask')
    return torch.from_numpy(x),torch.tensor(qs,dtype=torch.float32),torch.from_numpy(pos),torch.from_numpy(neg),torch.tensor(aux)
def main():
    torch.set_num_threads(3);torch.set_num_interop_threads(1);D,X=load();P0=J(P/'protocol.json')
    ix=[i for i,r in enumerate(D['rows'])if r['split']=='TRAIN'];families=sorted(k for k,v in D['families'].items()if v['split']=='TRAIN');rng=np.random.default_rng(1337)
    resolved=[i for i in ix if not D['rows'][i]['ambiguous']];amb=[i for i in ix if D['rows'][i]['ambiguous']]
    S=[]
    for step in range(P0['updates_per_arm']):
        sel=[]
        for i in list(rng.choice(resolved,8))+list(rng.choice(amb,4)):
            pool=[k for k in families if k!=D['rows'][int(i)]['family']];sel.append((int(i),pool[int(rng.integers(len(pool)))],int(rng.integers(2))))
        S.append(sel)
    (P/'schedule.json').write_text(json.dumps(S,separators=(',',':'))+'\n')
    out={}
    for arm in P0['arms']:
        torch.manual_seed(1337);m=Joint();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);losses=[];counts=np.zeros(2,dtype=np.int64);t0=time.monotonic()
        for step,sel in enumerate(S):
            x,q,pos,neg,aux=batch(D,X,sel,arm=='energy_boundary');z=m(x,q);p=z[:,:,:,0];own=.5*F.softplus(-p[pos]).mean()+.5*F.softplus(p[neg]).mean();b=torch.arange(len(sel));boundary=.5*(F.cross_entropy(z[b,0,aux[:,0],1:],aux[:,1])+F.cross_entropy(z[b,1,aux[:,0],1:],aux[:,1]));loss=own+(.5*boundary if arm!='whole_only'else 0)
            if not torch.isfinite(loss):raise ValueError('loss')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step()
            counts+=np.array([pos.sum().item(),neg.sum().item()]);losses.append([float(own.detach()),float(boundary.detach())])
            if (step+1)%96==0:print(arm,step+1,np.mean(losses[-32:],0),round(time.monotonic()-t0,1),flush=True)
        f=P/(arm+'-model.pt');torch.save(dict(state=m.state_dict(),arm=arm),f)
        out[arm]=dict(params=sum(p.numel()for p in m.parameters()),updates=len(S),examples=len(S)*12,supervised_frames=counts.tolist(),last32=np.mean(losses[-32:],0).tolist(),model_sha=sha(f),fit_seconds=time.monotonic()-t0)
        (P/'fit.json').write_text(json.dumps(dict(arms=out,manifest_sha=sha(P/'manifest.json'),protocol_sha=sha(P/'protocol.json'),schedule_sha=sha(P/'schedule.json')),indent=2)+'\n')
if __name__=='__main__':main()
