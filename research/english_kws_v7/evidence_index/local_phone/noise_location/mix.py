"""Same-waveform complementary perturbations. No resynthesis, renormalization,
label changes, or threshold fitting. V1352 exposed CHECK only."""
from pathlib import Path
import json,hashlib,collections
import numpy as np
P=Path(__file__).resolve().parent;B=P.parent/'v1352_local_phone';J=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest();H=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
def mask(n,a,b,guard,taper=160):
    a=int(np.floor(a))-guard;b=int(np.ceil(b))+guard
    if not (0<=a-taper<a<b<b+taper<=n):return None
    m=np.zeros(n);m[a:b]=1.;t=(np.arange(taper)+1)/(taper+1)
    v=.5-.5*np.cos(np.pi*t);m[a-taper:a]=v;m[b:b+taper]=v[::-1]
    return m
def shifted(m):
    v=np.flatnonzero(m);a,b=int(v[0]),int(v[-1])+1;n=b-a
    # Choose earlier nearest nonoverlapping region, else later.
    if a>=n+160:s=a-n-160
    elif b+160+n<=len(m):s=b+160
    else:return None
    z=np.zeros_like(m);z[s:s+n]=m[a:b]
    if (z*m).any()or np.count_nonzero(z)!=np.count_nonzero(m):raise ValueError('shift')
    return z
def split(x,y,m):
    x=x.astype(np.int32);y=y.astype(np.int32);r=y-x
    a=np.rint(m*r).astype(np.int32);b=r-a
    u=x+a;v=x+b
    if np.any(np.abs(u)>=32767)or np.any(np.abs(v)>=32767):raise ValueError('rail')
    if not np.array_equal(u+v,x+y):raise ValueError('complement')
    if not np.array_equal(u[m==0],x[m==0])or not np.array_equal(v[m==1],x[m==1]):raise ValueError('ownership')
    if not np.array_equal(u[m==1],y[m==1])or not np.array_equal(v[m==0],y[m==0]):raise ValueError('ownership')
    return u.astype(np.int16),v.astype(np.int16),float(np.sum(a.astype(float)**2)/max(1,np.sum(r.astype(float)**2))),float(np.sum(b.astype(float)**2)/max(1,np.sum(r.astype(float)**2)))
def snr(x,r,w=None):
    if w is not None:x=x*w;r=r*w
    a=float(np.sum(np.asarray(x,dtype=float)**2));b=float(np.sum(np.asarray(r,dtype=float)**2))
    return 10*np.log10(a/b) if a>0 and b>0 else None
def band_snr(x,r,w):
    # Windowed same-region band energy; no cross-region filtering or rescaling.
    a=np.abs(np.fft.rfft(x*w))**2;b=np.abs(np.fft.rfft(r*w))**2;f=np.fft.rfftfreq(len(x),1/16000)
    out=[]
    for s,e in ((0,500),(500,2000),(2000,4000),(4000,8001)):
        v=(f>=s)&(f<e);A=a[v].sum();B=b[v].sum();out.append(float(10*np.log10(A/B))if A>0 and B>0 else None)
    return out
def acoustic(x,y,r):
    x=x.astype(float);n=y.astype(float)-x;N=len(x);off=r['mark_offset'];a,b=off,off+r['raw_samples'];outer=np.zeros(N);outer[a:b]=1
    frame=np.sqrt(np.mean(x[:N//160*160].reshape(-1,160)**2,axis=1));v=frame>frame.max()*.01
    active=np.r_[np.repeat(v,160),np.zeros(N-N//160*160)].astype(float)
    body=None
    if r['span']is not None:
        s,e=[int(round(v+off))for v in r['span']];body=mask(N,s,e,0)
    return dict(utterance_snr=snr(x,n),raw_snr=snr(x,n,outer),active_snr=snr(x,n,active),body_snr=snr(x,n,body)if body is not None else None,body_band_snr=band_snr(x,n,body)if body is not None else None,active_frac=float(active.mean()),raw_frac=float(outer.mean()),peak_rms_db=float(20*np.log10(max(abs(x))/np.sqrt(np.mean(x*x)))),body_signal_fraction=float(np.sum((x*body)**2)/np.sum(x*x))if body is not None else None)
def main():
    d=J(B/'manifest.json');f=B/'check-audio.npz'
    if sha(f)!=d['sources']['check']:raise ValueError('source')
    z=np.load(f);pairs=collections.defaultdict(dict)
    for r in d['rows']:
        if r['split']=='CHECK':
            x=z[r['pcm_key']]
            if H(x)!=r['pcm_sha']:raise ValueError('PCM')
            pairs[r['pair']][r['role'],r['condition']]=r
    if len(pairs)!=96:raise ValueError('pairs')
    out={};rows=[];measure=[];unsupported=[];pair_d=[]
    for pair,g in sorted(pairs.items()):
        if set(g)!={(r,c)for r in (0,1)for c in ('clean','white5')}:raise ValueError('pair')
        r0,r1=[g[i,'clean']for i in (0,1)];xs=[z[g[i,'clean']['pcm_key']]for i in (0,1)];ys=[z[g[i,'white5']['pcm_key']]for i in (0,1)]
        residuals=[y.astype(np.int32)-x.astype(np.int32)for x,y in zip(xs,ys)]
        maxdiff=int(np.abs(residuals[0]-residuals[1]).max())
        if maxdiff>1:raise ValueError('pair residual rounding difference')
        paired=snr(np.concatenate(xs).astype(float),np.concatenate(residuals).astype(float));pair_d.append(dict(pair=pair,root=r0['root'],pair_snr=paired,residual_lsb_diff=maxdiff,gain=r0['gain']))
        for i,r in enumerate((r0,r1)):
            measure.append(dict(key=r['pcm_key'],pair=pair,root=r['root'],family=r['family'],role=i,carrier=r['carrier'],**acoustic(xs[i],ys[i],r)))
        # Deterministic even family index: 4 onset, medial, final each, one carrier, all roles and both roots.
        if r0['family']%2 or r0['carrier']!=0:continue
        if r0['span']is None or r1['span']is None:
            unsupported.append([pair,'span']);continue
        off=r0['mark_offset'];a=min(r['span'][0]+off for r in (r0,r1));b=max(r['span'][1]+off for r in (r0,r1));N=len(xs[0]);modes={}
        for guard in (0,1280):
            m=mask(N,a,b,guard)
            if m is None:unsupported.append([pair,f'guard{guard}']);continue
            modes[f'body{guard}']=m
            if guard==0:
                sham=shifted(m)
                if sham is not None:modes['sham']=sham
                else:unsupported.append([pair,'sham'])
        for mode,m in modes.items():
            for i,r in enumerate((r0,r1)):
                u,v,fea,feb=split(xs[i],ys[i],m)
                for label,x,frac in ((mode+'_only',u,fea),(mode+'_outside',v,feb)):
                    k=f'{pair}|{i}|{label}';out[k]=x
                    rows.append(dict(key=k,pair=pair,root=r['root'],family=r['family'],role=i,mode=label,source_clean=r['pcm_key'],source_noisy=g[i,'white5']['pcm_key'],pcm_sha=H(x),samples=N,perturbation_energy_fraction=frac,mask_sha=H(m),mask_support=int(np.count_nonzero(m)),mask_plateau=int(np.count_nonzero(m==1)),span=[float(a),float(b)],words=r['words']))
    np.savez_compressed(P/'intervention-audio.npz',**out)
    (P/'manifest.json').write_text(json.dumps(dict(scope='exposed CHECK, fixed even families carrier0; all original rows retained; no fit or product acceptance',source_manifest=sha(B/'manifest.json'),source_audio=sha(f),audio_sha=sha(P/'intervention-audio.npz'),original_measures=measure,pair_measure=pair_d,unsupported=unsupported,rows=rows),separators=(',',':'))+'\n')
    print('original',len(measure),'pairs',len(pair_d),'interventions',len(rows),'unsupported',unsupported,flush=True)
if __name__=='__main__':main()
