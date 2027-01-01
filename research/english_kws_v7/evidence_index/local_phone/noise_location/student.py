"""Fixed V1352 encoders, exact intervention PCM; complete path and local proxy."""
from mix import *
import sys,torch
from torch.nn.functional import log_softmax
sys.path.insert(0,str(P.parent/'v1353_alignment'))
from evidence import load_encoder,extract,Local,PHONES,diagnostic,ARMS
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    source=J(B/'manifest.json');check={r['pcm_key']:r for r in source['rows']if r['split']=='CHECK'}
    qs={r['family']:[[PHONES.index(v.rstrip('012'))for v in q]for q in r['qs']]for r in check.values()}
    m,mu,sd,base=load_encoder('baseline');models={'frozen':m};fitsha={'frozen':base}
    for a in ARMS[1:]:
        fit=J(B/(a+'-fit.json'));fp=B/(a+'-model.pt')
        if sha(fp)!=fit['sha']or fit['base_encoder_sha']!=base or fit['manifest_sha']!=sha(B/'manifest.json'):raise ValueError('fit')
        m=Local(64).eval();m.load_state_dict(torch.load(fp,weights_only=True));models[a]=m;fitsha[a]=fit['sha']
    out=[]
    for mn,fp in [('manifest.json','intervention-audio.npz'),('bands-manifest.json','band-audio.npz')]:
        d=J(P/mn);f=P/fp
        if sha(f)!=d['audio_sha']:raise ValueError('archive')
        z=np.load(f)
        for r in d['rows']:
            y=z[r['key']]
            if H(y)!=r['pcm_sha']:raise ValueError('PCM')
            s=check[r['source_clean']];x=(extract(y)-mu)/sd
            for a,m in models.items():
                with torch.no_grad():lp=log_softmax(m(torch.tensor(x)[None])[0],dim=-1).numpy()
                v=diagnostic(lp,s,qs);crit=v['positions'][s['critical']];crit=crit['0'] if crit is not None else None
                out.append(dict(key=r['key'],pair=r['pair'],family=r['family'],root=r['root'],role=r['role'],mode=r['mode'],arm=a,pcm_sha=r['pcm_sha'],path=v['paths'],critical=crit,qualified=s['qualified']))
    (P/'student-receipt.json').write_text(json.dumps(dict(actual=len(out),fits=fitsha,rows=out),separators=(',',':'))+'\n');print('actual',len(out),flush=True)
if __name__=='__main__':main()
