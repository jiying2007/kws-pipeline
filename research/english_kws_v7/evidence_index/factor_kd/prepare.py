"""Train white noise from exact archived clean PCM; fresh held white and AM highpass."""
import collections,hashlib,json
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
P=Path(__file__).resolve().parent;R=P.parent;J=lambda p:json.load(open(p));sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
def noise(n,sl,x,seed,kind):
    rng=np.random.default_rng(np.random.SeedSequence(seed));u=rng.normal(size=n)
    if kind=='am_high':
        u=lfilter([1,-.85],[1],u)*(.55+.45*np.sin(2*np.pi*3.7*np.arange(n)/16000+rng.uniform(0,2*np.pi)))
    rms=np.sqrt(np.mean(np.stack(x)[:,sl]**2))
    return u/np.sqrt(np.mean(u[sl]**2))*rms*10**(-.25)
def main():
    out={};rows=[];pairs=[]
    for folder,splits in [(R/'v1320_grounded',('base',)),(R/'v1324_context',('onset','full'))]:
        d=J(folder/'board.json');a=np.load(folder/'audio.npz');assert sha(folder/'audio.npz')==d['archive_sha'];g=collections.defaultdict(dict)
        for r in d['rows']:
            s='base' if folder.name=='v1320_grounded'else r['split']
            if s in splits and r['arm']=='original' and r['condition']=='clean':g[s,r['pair']][r['role']]=r
        for j,((s,pair),rs)in enumerate(sorted(g.items())):
            assert set(rs)=={0,1};x=[a[rs[i]['key']].astype(float)for i in (0,1)];assert all(H(x[i].astype(np.int16))==rs[i]['pcm_sha']for i in (0,1));N=len(x[0]);assert len(x[1])==N
            sl=slice(3200,N-3200);u=noise(N,sl,x,[1325001,0 if s=='base'else 1,pair],'white')
            # If exact clean headroom is insufficient, do not silently clip or alter teacher PCM.
            if max(np.max(abs(v+u))for v in x)>=32767:raise ValueError(f'train white rail {s}/{pair}')
            for role,v in enumerate(x):
                r=rs[role];y=np.rint(v+u).astype(np.int16);key='train:'+s+':'+r['key'];out[key]=y
                rows.append(dict(r,key=key,split=s,condition='white',original_clean=r['key'],pcm_sha=H(y),noise_sha=H(u)))
            pairs.append(dict(split=s,pair=pair,kind='white',joint_snr=float(20*np.log10(np.sqrt(np.mean(np.stack(x)[:,sl]**2))/np.sqrt(np.mean(u[sl]**2)))),noise_sha=H(u)))
    raw={};g=collections.defaultdict(dict)
    for root in ('piper','kitten'):
        d=J(P/(root+'-renders.json'));a=np.load(P/(root+'-renders.npz'));assert sha(P/(root+'-renders.npz'))==d['archive_sha']
        for r in d['rows']:
            x=a[r['key']];assert H(x)==r['sha'];raw[r['key']]=x;g[r['family'],r['source'],r['carrier']][r['role']]=r
    for pair,(k,rs)in enumerate(sorted(g.items())):
        assert set(rs)=={0,1};n=max(r['samples']for r in rs.values());N=n+6400;sl=slice(3200,N-3200)
        x=[np.pad(raw[rs[i]['key']].astype(float),(3200,N-3200-rs[i]['samples']))for i in (0,1)]
        noises={c:noise(N,sl,x,[1325002,pair,j],c)for j,c in enumerate(('white','am_high'))}
        gain=min(1.,.98*32767/max(np.max(abs(v+u))for v in x for u in [0,*noises.values()]))
        for role,v in enumerate(x):
            r=rs[role];span=[3200+a for a in r['body_span']]
            for cond,u in [('clean',0),*noises.items()]:
                y=np.rint((v+u)*gain).astype(np.int16);key='held:'+r['key']+':'+cond;out[key]=y
                rows.append(dict(r,key=key,split='held',condition=cond,arm='original',pair=pair,body_interval=span,physical_release=N,gain=gain,pcm_sha=H(y),noise_sha=None if cond=='clean'else H(u)))
        for c,u in noises.items():pairs.append(dict(split='held',pair=pair,kind=c,joint_snr=float(20*np.log10(np.sqrt(np.mean(np.stack(x)[:,sl]**2))/np.sqrt(np.mean(u[sl]**2)))),noise_sha=H(u)))
    assert len(rows)==256 and all(np.max(np.abs(v.astype(int)))<32767 for v in out.values())
    np.savez_compressed(P/'audio.npz',**out);(P/'board.json').write_text(json.dumps(dict(rows=rows,pairs=pairs,archive_sha=sha(P/'audio.npz'),scope='Train white exact historical clean PCM, shared noise and no gain/clipping change. Held independent seed, white or AM highpass, joint5dB, common gain. No held fit.'),indent=2)+'\n')
    print('rows',len(rows),'seconds',sum(len(x)for x in out.values())/16000,'pair noise',len(pairs))
if __name__=='__main__':main()
