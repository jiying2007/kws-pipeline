"""Matched frozen-head TRAIN, no CAL/LOCKED fitting. Same queries, schedule,
release windows and objective for baseline/point/energy geometry control."""
import sys,json,time,hashlib,collections
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from local_model import PHONES
from head import Head,windows,MAXQ,PAD,WINDOW
P=Path(__file__).resolve().parent;R=P.parent
J=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
def ids(v):return tuple(PHONES.index(p.rstrip('012'))for p in v)
CONTRAST={'AA':'AE','AE':'EH','AH':'AE','AO':'OW','AW':'OW','AY':'EY','EH':'IH','ER':'AH','EY':'EH','IH':'IY','IY':'IH','OW':'UH','OY':'OW','UH':'UW','UW':'UH','V':'B','B':'V','R':'M','M':'R','S':'Z','Z':'S','P':'B','T':'D','D':'T','K':'G','G':'K','F':'V','SH':'CH','CH':'SH','N':'M','NG':'N','L':'R','W':'V','Y':'IY','HH':'F','TH':'DH','DH':'TH','JH':'CH','ZH':'SH'}
def foil(seq,forbid):
    # Deterministic one phone change, keep all other positions and length identical.
    for i,p in enumerate(seq):
        tok=PHONES[p];v=CONTRAST.get(tok);alts=[PHONES.index(v)]if v in PHONES else []
        alts+=list(range(39))
        for c in alts:
            q=seq[:i]+(c,)+seq[i+1:]
            if q!=seq and q not in forbid:return q
    raise ValueError('foil')
def padq(q):
    if not 1<=len(q)<=MAXQ:raise ValueError('query length')
    return list(q)+[PAD]*(MAXQ-len(q))
def build_schedule(rows):
    T={(r['pair'],r['root'],r['condition']):r for r in rows};by=collections.defaultdict(list)
    for r in rows:
        if r['condition']=='clean'and r['qualified'][r['body_index']]:by[r['root']].append(r['pair'])
    known=sorted(set(ids(r['parts'][r['body_index']])for r in rows if r['condition']=='clean'))
    rng=np.random.default_rng(1346);out=[]
    for step in range(512):
        batch=[]
        for i in range(12):
            root=('piper','kitten')[(i+step)%2];pair=int(rng.choice(by[root]));condition=('clean','white5','white10')[int(rng.integers(3))];r=T[pair,root,condition]
            body=ids(r['parts'][r['body_index']]);forbid={ids(v)for v in r['parts']};f=foil(body,forbid);valid=[q for q in known if q not in forbid and q!=f and not(q[:len(body)]==body or body[:len(q)]==q)]
            other=min(valid,key=lambda q:(abs(len(q)-len(body)),q)) # choose using seeded same-length pool below
            pool=[q for q in valid if len(q)==len(other)];other=pool[int(rng.integers(len(pool)))]
            # Match actual near nested body lengths only when foil not a complete carrier word.
            # Ambiguous adjacent same-phone onset is not a hard negative.
            near=[]
            nextq=ids(r['parts'][r['body_index']+1])if r['body_index']+1<len(r['parts'])else ()
            for q in known:
                if q in forbid or q==body:continue
                if len(q)>len(body)and q[:len(body)]==body and nextq[:len(q)-len(body)]!=q[len(body):] and len(q)-len(body)<=2:near.append(q)
                if len(q)<len(body)and body[:len(q)]==q and len(body)-len(q)<=2:near.append(q)
            n=near[int(rng.integers(len(near)))]if near else None
            s,e=r['body_span'];end=min(r['frames'],int(np.ceil((e+int(rng.integers(1280,3201)))/160)));early=max(0,int((s-2560)//160));early=min(early,r['frames'])
            batch.append(dict(key=r['key'],q=body,foil=f,other=other,nested=n,end=end,early=early if early>=max(len(body),12)else None))
        out.append(batch)
    return out
def main():
    arm=sys.argv[1]
    if arm not in ('baseline','point','geometry'):raise ValueError('arm')
    torch.set_num_threads(3);torch.set_num_interop_threads(1);d=J(P/'manifest.json');rows=[r for r in d['rows']if r['split']=='TRAIN'];hidden=J(P/'hidden-receipt.json')[arm];a=P/(arm+'-train-hidden.npz')
    if sha(a)!=hidden['archive_sha']:raise ValueError('hidden archive')
    Z=np.load(a);meta={r['key']:r for r in hidden['rows']};X={};mu=np.array(hidden['mean'],np.float32);sd=np.array(hidden['std'],np.float32)
    for r in rows:
        k=r['key'];h=Z[k]
        if H(h)!=meta[k]['hidden_sha']or r['feature_sha']!=meta[k]['feature_sha']:raise ValueError('hidden receipt')
        X[k]=((h-mu)/sd).astype(np.float32)
    sp=P/'schedule.json';S=build_schedule(rows) if not sp.exists()else J(sp)
    if not sp.exists():sp.write_text(json.dumps(S,separators=(',',':'))+'\n')
    if any(z['key']not in X for batch in S for z in batch):raise ValueError('TRAIN schedule')
    torch.manual_seed(1346);m=Head();opt=torch.optim.AdamW(m.parameters(),lr=.001);ls=[];counts=collections.Counter();st=time.monotonic()
    for step,batch in enumerate(S):
        x=[];v=[];q=[];l=[];lab=[];pair=[]
        def add(h,end,query,label):
            if min(end,WINDOW)<len(query):return
            a,b=windows(h,[end]);x.append(a[0]);v.append(b[0]);q.append(padq(query));l.append(len(query));lab.append(label)
        for r in batch:
            h=X[r['key']];end=r['end'];pos=len(lab);add(h,end,r['q'],1);counts['positive']+=1
            for n in ('foil','other','nested'):
                if r[n]is None:continue
                k=len(lab);add(h,end,r[n],0)
                if len(lab)>k:pair.append((pos,k));counts[n]+=1
            if r['early']is not None:add(h,r['early'],r['q'],0);counts['early']+=1
        z=m(torch.tensor(np.asarray(x)),torch.tensor(np.asarray(v)),torch.tensor(q),torch.tensor(l));y=torch.tensor(lab,dtype=torch.bool)
        if not y.any()or y.all():raise ValueError('batch labels')
        bce=.5*F.softplus(-z[y]).mean()+.5*F.softplus(z[~y]).mean();pairs=torch.tensor(pair);rank=F.softplus(z[pairs[:,1]]-z[pairs[:,0]]).mean();loss=bce+.5*rank
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();ls.append([float(bce.detach()),float(rank.detach())])
        if (step+1)%128==0:print(arm,step+1,np.mean(ls[-32:],0),time.monotonic()-st,flush=True)
    f=P/(arm+'-head.pt');torch.save(m.state_dict(),f)
    (P/(arm+'-fit.json')).write_text(json.dumps(dict(head_sha=sha(f),params=sum(p.numel()for p in m.parameters()),source_sha=hidden['source_sha'],updates=len(S),counts=counts,manifest_sha=sha(P/'manifest.json'),schedule_sha=sha(sp),hidden_sha=sha(a),last32=np.mean(ls[-32:],0).tolist(),seconds=time.monotonic()-st),indent=2)+'\n')
if __name__=='__main__':main()
