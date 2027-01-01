"""Equal whole-utterance perturbation energy, frequency redistribution.
Complementary spatial masks are separate from this noncausal diagnostic."""
from mix import *
def redistribute(x,y,protect_high,scale=.4):
    r=y.astype(np.int32)-x.astype(np.int32);N=len(r);f=np.fft.rfftfreq(N,1/16000);q=np.fft.rfft(r)
    low=np.fft.irfft(np.where(f<2000,q,0),n=N);high=np.fft.irfft(np.where(f>=2000,q,0),n=N)
    p,o=(high,low)if protect_high else(low,high);P0=float(p@p);O0=float(o@o)
    if O0<=0 or P0<=0:raise ValueError('band')
    other=np.sqrt((P0+O0-scale*scale*P0)/O0);s=scale*p+other*o
    zz=x.astype(np.int32)+np.rint(s).astype(np.int32)
    if np.any(np.abs(zz)>=32767):raise ValueError('rail')
    z=(zz-x.astype(np.int32)).astype(float);energy=float(z@z/(r.astype(float)@r.astype(float)))
    if abs(10*np.log10(energy))>.01:raise ValueError('whole energy')
    return zz.astype(np.int16),energy,float(other)
def main():
    d=J(B/'manifest.json');f=B/'check-audio.npz'
    if sha(f)!=d['sources']['check']:raise ValueError('source')
    Z=np.load(f);rows={r['pcm_key']:r for r in d['rows']if r['split']=='CHECK'}
    m=J(P/'manifest.json');base={r['source_clean']:r for r in m['rows']if r['mode']=='body0_only'};out={};rec=[]
    for k,r in base.items():
        x=Z[k];y=Z[r['source_noisy']];src=rows[k]
        if H(x)!=src['pcm_sha']or H(y)!=rows[r['source_noisy']]['pcm_sha']:raise ValueError('PCM')
        for high in (True,False):
            z,e,s=redistribute(x,y,high);mode='high_protect'if high else'low_protect';key=f'{src["pair"]}|{src["role"]}|{mode}';out[key]=z
            rec.append(dict(key=key,pair=src['pair'],root=src['root'],role=src['role'],family=src['family'],mode=mode,words=src['words'],source_clean=k,source_noisy=r['source_noisy'],pcm_sha=H(z),energy_ratio=e,other_gain=s,**acoustic(x,z,src)))
    np.savez_compressed(P/'band-audio.npz',**out);(P/'bands-manifest.json').write_text(json.dumps(dict(source_sha=sha(f),audio_sha=sha(P/'band-audio.npz'),rows=rec),separators=(',',':'))+'\n')
    print('actual band PCM',len(rec),flush=True)
if __name__=='__main__':main()
