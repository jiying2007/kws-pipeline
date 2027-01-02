"""Actual streaming-window hard-negative mining. Raw and short-query deletion
competition arms have matched data/steps; selection is stop-gradient."""
from pathlib import Path
import sys,json,collections,time,math,numpy as np,torch
from torch.nn.functional import log_softmax,softplus
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1352_local_phone';V=R/'v1355_segmental'
from train_data import prepare,load_warm,ids,contains,C,sha,H,Local,J
from ownership import stream_grid
from segment import torch_score
ARMS=('hard','hard_compete')
def prior_model():
    _,mu,sd,b=load_warm();f=V/'open-model.pt';a=J(V/'open-fit.json')
    if sha(f)!=a['sha']or a['base']!=b:raise ValueError('base')
    m=Local(64);m.load_state_dict(torch.load(f,weights_only=True));return m,mu,sd,a['sha']
def lexical(G):
    d=J(B/'manifest.json');old=J(R/'v1350_query_coverage/manifest.json');ca={(r['pair'],r['role']):r['carrier']for r in old['rows']if r['split']=='TRAIN'and r['condition']=='clean'}
    S=sorted({ids(q)for r in d['rows']if r['split']=='TRAIN'for q in r['qs']if len(q)==3});out={}
    for r in d['rows']:
        if r['split']!='TRAIN'or r['condition']!='clean':continue
        p,i=r['pair'],r['role'];g=G[p,i];_,pp,_,po=C['TRAIN'][ca[r['original_pair'],i]];pre=ids(pp.replace('|',' ').split());post=ids(po.split());q=tuple(g['q']);fo=tuple(g['foil']);ng=tuple(g['negative']);expected=pre+q+post
        pool=[q0 for q0 in S if q0 not in (q,fo,ng)and not contains(expected,q0)]
        rr=np.random.default_rng(np.random.SeedSequence([1356,p,i]));s=pool[int(rr.integers(len(pool)))]
        out[p,i]=dict(queries=[('absent',ng),('short',s)]+([('foil',fo)]if not contains(expected,fo)else[]),pre_clear=not contains(pre,q),post_clear=not contains(post,q),native_begin=r['span'][0]+r['mark_offset'],native_end=r['span'][1]+r['mark_offset'])
    return out
def choose(lp,keys,G,L,features):
    # Records (batch index, start, length, query, positive flag, tag)
    detached=lp.detach().numpy();records=[];counts=collections.Counter()
    for j,(p,c,i)in enumerate(keys):
        z=detached[j,:len(features[p,c,i])].astype(np.float64);ends=np.arange(8,len(z)+1,4);g=G[p,i];l=L[p,i];q=tuple(g['q']);a=l['native_begin'];b=l['native_end']
        def pick(w,kind,valid):
            grid=stream_grid(z,list(w),ends);counts['grid_cells']+=grid.size
            grid[~valid]=-1e6
            k,v=np.unravel_index(grid.argmax(),grid.shape)
            if grid[k,v]<=-1e5:counts['omitted_'+kind]+=1;return
            end=int(ends[k]);n=(4,6,8,10)[v]*len(w);records.append((j,end-n,n,w,kind=='positive',kind));counts[kind]+=1;counts['winning_duration_'+str((4,6,8,10)[v])]+=1
        # Use nominal completion through +160ms, not any playback future.
        valid=(ends*160>=b)&(ends*160<=b+2560)
        pick(q,'positive',np.repeat(valid[:,None],4,axis=1))
        for kind,w in l['queries']:pick(w,kind,np.ones((len(ends),4),bool))
        if l['pre_clear']:
            v=ends*160<=a-1280;pick(q,'pre',np.repeat(v[:,None],4,axis=1))
        if l['post_clear']:
            durations=np.array([4,6,8,10])*len(q);v=(ends[:,None]-durations[None,:])*160>=b+1280;pick(q,'post',v)
    return records,counts
def score_records(lp,records):
    # score chosen raw winner, and all single-phone deletions for 3-phone queries.
    allr=[];owners=[]
    for r in records:
        j,s,n,q,pos,tag=r;owners.append((len(allr),len(q)==3));allr.append((j,s,n,q))
        if len(q)==3:
            allr.extend((j,s,n,q[:i]+q[i+1:])for i in range(3))
    N=max(r[2]for r in allr);K=max(len(r[3])for r in allr)
    idx=np.zeros((len(allr),N),np.int64);query=np.zeros((len(allr),K),np.int64);nn=[];uu=[];bb=[]
    for i,(j,s,n,q)in enumerate(allr):
        idx[i,:n]=np.arange(s,s+n);query[i,:len(q)]=q;nn.append(n);uu.append(len(q));bb.append(j)
    zz=lp[torch.tensor(bb)[:,None],torch.tensor(idx)];v=torch_score(zz,torch.tensor(query),torch.tensor(nn),torch.tensor(uu))
    raw=[];comp=[];margin=[];short=[]
    for i,(j,is_short)in enumerate(owners):
        x=v[j];d=x-v[j+1:j+4].max()if is_short else x*0
        raw.append(x);comp.append(x+torch.minimum(d,d*0));margin.append(d);short.append(is_short)
    return torch.stack(raw),torch.stack(comp),torch.stack(margin),torch.tensor(short,dtype=torch.bool)
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);F,T,G,w,S,_=prepare();w=torch.tensor(w);L=lexical(G);(P/'lexical-receipt.json').write_text(json.dumps({str(k):v for k,v in L.items()},separators=(',',':'))+'\n')
    for arm in ARMS:
        torch.manual_seed(1356);m,mu,sd,base=prior_model();opt=torch.optim.AdamW(m.parameters(),lr=.0005);start=time.monotonic();stats=collections.Counter();losses=[]
        for step,batch in enumerate(S):
            keys=[(p,c,i)for p,c in batch for i in (0,1)];N=max(len(F[k])for k in keys);x=np.zeros((len(keys),N,40),np.float32);y=np.zeros_like(x);valid=np.zeros((len(keys),N),bool)
            for j,k in enumerate(keys):
                n=len(F[k]);x[j,:n]=F[k];y[j,:n],valid[j,:n]=T[k]
            lp=log_softmax(m(torch.tensor(x)),dim=-1);V0=torch.tensor(valid);Y=torch.tensor(y)*w;ce=-(lp*Y).sum(-1)[V0].sum()/Y.sum(-1)[V0].sum()
            records,c=choose(lp,keys,G,L,F);stats.update(c);raw,comp,margin,short=score_records(lp,records);pos=torch.tensor([r[4]for r in records],dtype=torch.bool);neg=~pos
            if not pos.any()or not neg.any():raise ValueError('mining')
            posloss=-raw[pos].mean();negloss=(softplus(6*(raw[neg]-math.log(.12)))/6).mean()
            # Every positive wants full query to beat its own strongest deletion without a hard duration floor.
            mg=(softplus(8*(.05-margin[pos&short]))/8).mean()if (pos&short).any()else raw.sum()*0
            cp=(softplus(6*(comp[neg&short]-math.log(.12)))/6).mean()if (neg&short).any()else raw.sum()*0
            loss=ce+.25*posloss+.75*negloss+(.5*mg+.5*cp if arm=='hard_compete'else 0)
            if not torch.isfinite(loss):raise ValueError('loss')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();stats['examples']+=len(keys);stats['positive_short']+=int((pos&short).sum());stats['negative_short']+=int((neg&short).sum());stats['valid_frames']+=int(valid.sum());losses.append([float(v.detach())for v in (ce,posloss,negloss,mg,cp,raw[pos].mean(),raw[neg].mean(),comp[neg].mean())])
            if (step+1)%48==0:print(arm,step+1,np.mean(losses[-24:],0).tolist(),round(time.monotonic()-start,1),flush=True)
        fp=P/(arm+'-model.pt');torch.save(m.state_dict(),fp);(P/(arm+'-fit.json')).write_text(json.dumps(dict(sha=sha(fp),base=base,params=sum(x.numel()for x in m.parameters()),updates=len(S),counts=stats,last24=np.mean(losses[-24:],0).tolist(),feature_sha=sha(P/'feature-receipt.json'),schedule_sha=sha(P/'schedule.json'),lexical_sha=sha(P/'lexical-receipt.json'),seconds=time.monotonic()-start),indent=2)+'\n')
if __name__=='__main__':main()
