"""Matched-budget raw-versus-conditional actual endpoint hard-window training."""
from pathlib import Path
import sys,collections,json,time,math,numpy as np,torch
from torch.nn.functional import log_softmax,softplus
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1356_ownership';B=R/'v1352_local_phone'
from train_data import prepare,load_warm,ids,contains,C,sha,H,Local,J
sys.path[:0]=[str(P),str(V),str(R/'v1357_rerank')]
from ownership import stream_grid
from segment import torch_score
from partition import torch_free,adjusted,hard_window
from background import free_windows
from adaptive import mine
ARMS=('static','adaptive')
def base_model():
    _,mu,sd,b=load_warm();fp=V/'hard_compete-model.pt';f=J(V/'hard_compete-fit.json')
    if sha(fp)!=f['sha'] or f['sha']!='1c448c96708575e7deb2e5c28194f3264ec72ae266f9928c731cd6d22086eb73':raise ValueError('fit')
    m=Local(64);m.load_state_dict(torch.load(fp,weights_only=True));return m,mu,sd,f['sha']
def lexical(G):
    d=J(B/'manifest.json');old=J(R/'v1350_query_coverage/manifest.json');ca={(r['pair'],r['role']):r['carrier']for r in old['rows']if r['split']=='TRAIN'and r['condition']=='clean'}
    S=sorted({ids(q)for r in d['rows']if r['split']=='TRAIN'for q in r['qs']});out={}
    for r in d['rows']:
        if r['split']!='TRAIN'or r['condition']!='clean':continue
        p,i=r['pair'],r['role'];g=G[p,i];_,pp,_,po=C['TRAIN'][ca[r['original_pair'],i]];pre=ids(pp.replace('|',' ').split());post=ids(po.split());q=tuple(g['q']);fo=tuple(g['foil']);expected=pre+q+post
        rr=np.random.default_rng(np.random.SeedSequence([1360,p,i]));bank=[]
        if not contains(expected,fo):bank.append(('foil',fo))
        for tag,f in [('same',lambda w:len(w)==len(q)),('short',lambda w:len(w)==3),('medium',lambda w:4<=len(w)<=5),('long',lambda w:len(w)>=6)]:
            pool=[w for w in S if f(w)and not contains(expected,w) and w not in [x[1]for x in bank]]
            if pool:bank.append((tag,pool[int(rr.integers(len(pool)))]))
        out[p,i]=dict(bank=bank,all_absent=[w for w in S if not contains(expected,w)],pre_clear=not contains(pre,q),post_clear=not contains(post,q),begin=r['span'][0]+r['mark_offset'],end=r['span'][1]+r['mark_offset'])
    return out
def choose(lp,keys,G,L,F,conditional,adaptive=False):
    records=[];counts=collections.Counter()
    for j,(p,c,i) in enumerate(keys):
        z=lp[j,:len(F[p,c,i])].detach().numpy().astype(np.float64);ends=np.arange(8,len(z)+1,4);g=G[p,i];l=L[p,i];q=tuple(g['q']);cache={}
        # Choose true raw winner per endpoint regardless of geometry, then mask endpoints.
        def pick(w,tag,valid):
            grid=stream_grid(z,list(w),ends);counts['grid_cells']+=grid.size
            winner=grid.argmax(1);ok=np.take_along_axis(valid,winner[:,None],1)
            v,n=hard_window(z,ends,grid,np.broadcast_to(ok,grid.shape),len(w),free_windows,conditional,cache)
            counts['free_partitions']+=n
            if v is None:counts['omitted_'+tag]+=1;return
            records.append((j,*v,w,tag=='positive',tag));counts[tag]+=1
        valid=(ends*160>=l['end'])&(ends*160<=l['end']+2560)
        pick(q,'positive',np.repeat(valid[:,None],4,1))
        bank=l['bank']
        if adaptive:
            hits,c=mine(z,ends,l['all_absent'],len(bank),cache);counts.update(c)
            seen=set()
            for w,(sc,e,n) in hits:
                records.append((j,e-n,n,w,False,'adaptive'));seen.add(w);counts['adaptive']+=1
            # Equal number of lexical terms; deterministic fallback, no repeated query.
            bank=[(tag,w)for tag,w in bank if w not in seen][:len(bank)-len(hits)]
        for tag,w in bank:pick(w,tag,np.ones((len(ends),4),bool))
        if l['pre_clear']:pick(q,'pre',np.repeat((ends*160<=l['begin']-1280)[:,None],4,1))
        if l['post_clear']:pick(q,'post',(ends[:,None]-np.array([4,6,8,10])*len(q))*160>=l['end']+1280)
    return records,counts
def scores(lp,recs,conditional):
    N=max(r[2]for r in recs);K=max(len(r[3])for r in recs);idx=np.zeros((len(recs),N),np.int64);q=np.zeros((len(recs),K),np.int64)
    nn=[];uu=[];bb=[]
    for i,(j,s,n,w,*_)in enumerate(recs):
        idx[i,:n]=np.arange(s,s+n);q[i,:len(w)]=w;nn.append(n);uu.append(len(w));bb.append(j)
    z=lp[torch.tensor(bb)[:,None],torch.tensor(idx)];n=torch.tensor(nn);u=torch.tensor(uu)
    raw=torch_score(z,torch.tensor(q),n,u)
    return raw,adjusted(raw,torch_free(z,n,u),n,u)if conditional else raw
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1);F,T,G,w,S,_=prepare();w=torch.tensor(w);L=lexical(G)
    (P/'lexical-receipt.json').write_text(json.dumps({str(k):dict(v,all_absent=len(v['all_absent'])) for k,v in L.items()},separators=(',',':'))+'\n')
    for arm in (tuple(sys.argv[1:]) or ARMS):
        torch.manual_seed(1360);m,mu,sd,base=base_model();opt=torch.optim.AdamW(m.parameters(),lr=.0005);start=time.monotonic();stats=collections.Counter();losses=[];conditional=True
        for step,batch in enumerate(S):
            keys=[(p,c,i)for p,c in batch for i in (0,1)];N=max(len(F[k])for k in keys);x=np.zeros((len(keys),N,40),np.float32);y=np.zeros_like(x);valid=np.zeros((len(keys),N),bool)
            for j,k in enumerate(keys):
                n=len(F[k]);x[j,:n]=F[k];y[j,:n],valid[j,:n]=T[k]
            lp=log_softmax(m(torch.tensor(x)),dim=-1);V0=torch.tensor(valid);Y=torch.tensor(y)*w;ce=-(lp*Y).sum(-1)[V0].sum()/Y.sum(-1)[V0].sum()
            rec,c=choose(lp,keys,G,L,F,conditional,arm=='adaptive');stats.update(c);raw,score=scores(lp,rec,conditional);pos=torch.tensor([r[4]for r in rec]);neg=~pos
            if not pos.any()or not neg.any():raise ValueError('mining')
            # Preserve dense CE + absolute raw positive anchor; only competition objective changes.
            a=-raw[pos].mean();b=-score[pos].mean();d=(softplus(6*(score[neg]-math.log(.12)))/6).mean()
            loss=ce+.25*a+.25*b+.75*d
            if not torch.isfinite(loss):raise ValueError('loss')
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
            stats['examples']+=len(keys);stats['valid_frames']+=int(valid.sum());losses.append([float(v.detach())for v in (ce,a,b,d,score[pos].mean(),score[neg].mean())])
            if (step+1)%4==0:print(arm,step+1,np.mean(losses[-16:],0).tolist(),round(time.monotonic()-start,1),flush=True)
        fp=P/(arm+'-model.pt');torch.save(m.state_dict(),fp);(P/(arm+'-fit.json')).write_text(json.dumps(dict(sha=sha(fp),base=base,params=sum(x.numel()for x in m.parameters()),updates=len(S),counts=stats,last16=np.mean(losses[-16:],0).tolist(),feature_sha=sha(P/'feature-receipt.json'),schedule_sha=sha(P/'schedule.json'),lexical_sha=sha(P/'lexical-receipt.json'),seconds=time.monotonic()-start),indent=2)+'\n')
if __name__=='__main__':main()
