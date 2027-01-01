"""Check archived real intervention arrays, not just constructor memory."""
from mix import *
def main():
    d=J(P/'manifest.json');b=J(P/'bands-manifest.json');src=J(B/'manifest.json');f=B/'check-audio.npz'
    if d['source_audio']!=sha(f)or b['source_sha']!=sha(f)or d['source_manifest']!=sha(B/'manifest.json'):raise ValueError('source')
    z=np.load(f);rows={r['pcm_key']:r for r in src['rows']if r['split']=='CHECK'}
    for k,r in rows.items():
        if H(z[k])!=r['pcm_sha']:raise ValueError('source PCM')
    f0=P/'intervention-audio.npz';f1=P/'band-audio.npz'
    if sha(f0)!=d['audio_sha']or sha(f1)!=b['audio_sha']:raise ValueError('derived archive')
    A=np.load(f0);C=np.load(f1);counts=collections.Counter();g=collections.defaultdict(dict)
    for r in d['rows']:
        y=A[r['key']]
        if H(y)!=r['pcm_sha']or np.any(abs(y.astype(np.int32))>=32767):raise ValueError('derived')
        mode,arm=r['mode'].rsplit('_',1);g[r['pair'],r['role'],mode][arm]=r
    if len(A.files)!=len(d['rows'])or len(C.files)!=len(b['rows']):raise ValueError('archive count')
    for (p,i,mode),g0 in g.items():
        a,o=g0['only'],g0['outside'];x=z[a['source_clean']];y=z[a['source_noisy']]
        xx=A[a['key']];yy=A[o['key']]
        if not np.array_equal(xx.astype(np.int32)+yy.astype(np.int32),x.astype(np.int32)+y.astype(np.int32)):raise ValueError('complement')
        m=mask(len(x),*a['span'],1280 if mode=='body1280'else 0)
        if mode=='sham':m=shifted(m)
        u,v,fa,fb=split(x,y,m)
        if H(m)!=a['mask_sha']or not np.array_equal(u,xx)or not np.array_equal(v,yy)or abs(fa-a['perturbation_energy_fraction'])>1e-12 or abs(fb-o['perturbation_energy_fraction'])>1e-12:raise ValueError('ownership')
        counts['actual_complement_pairs']+=1
    for r in b['rows']:
        u=C[r['key']];x=z[r['source_clean']];y=z[r['source_noisy']]
        if H(u)!=r['pcm_sha']or np.any(abs(u.astype(np.int32))>=32767):raise ValueError('band PCM')
        n=u.astype(float)-x.astype(float);v=y.astype(float)-x.astype(float);ratio=float((n@n)/(v@v))
        if abs(10*np.log10(ratio))>.01 or abs(ratio-r['energy_ratio'])>1e-12:raise ValueError('band energy')
        counts['actual_band_energy_checks']+=1
    print(dict(counts))
if __name__=='__main__':main()
