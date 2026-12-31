"""V1321 frozen completion audit: exposed TRAIN, no threshold fit or acceptance."""
import sys,json,hashlib,collections
from pathlib import Path
import numpy as np, torch
P=Path(__file__).resolve().parent;R=P.parent
sys.path.insert(0,str(R/'v1321_sequence'))
from student import Model, features, FRAME, HOP
from masking import attenuate
J=lambda p:json.load(open(p))
H=lambda a:hashlib.sha256(a.tobytes()).hexdigest()
sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def runs(labels):
    out=[]
    for i,v in enumerate(labels):
        v=int(v)
        if i==0 or v!=int(labels[i-1]):
            if v:out.append([v,i,i])
        elif v:out[-1][-1]=i
    return out
def events(pr,query,mark):
    rr=runs(pr.argmax(1))
    return [[int(FRAME+HOP*z-mark)for z in rr[i+len(query)-1][1:]]for i in range(len(rr)-len(query)+1)if [r[0]for r in rr[i:i+len(query)]]==query]
def summary(rows):
    flat=[e for r in rows for e in r['events']]
    unique=[r for r in rows if len(r['events'])==1 and not r['foil']]
    def stats(k):
        v=np.array([e[k]for e in flat])/16
        return dict(n=len(v),quantiles_ms=[] if not len(v)else np.quantile(v,[0,.1,.5,.9,1]).tolist(),before_0=int(sum(v<0)),before_10=int(sum(v<-10)),before_40=int(sum(v<-40)),before_80=int(sum(v<-80)))
    return dict(n=len(rows),any=sum(bool(r['events'])for r in rows),unique=len(unique),duplicate=sum(len(r['events'])>1 for r in rows),foil=sum(bool(r['foil'])for r in rows),unique_early=sum(r['events'][0][0]<0 for r in unique),unique_timely=sum(0<=r['events'][0][0]<=8000 for r in unique),first=stats(0),last=stats(1))
def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    train=R/'v1320_grounded';old=R/'v1321_sequence'
    b=J(train/'board.json');z=np.load(train/'audio.npz');assert sha(train/'audio.npz')==b['archive_sha']
    originals=[r for r in b['rows']if r['arm']=='original'];lookup={r['key']:r for r in originals}
    ck=J(old/'blank-prior-receipt.json');prior=ck['results']['blank_prior'];saved=np.load(old/'blank_prior-train-post.npz')
    weights=old/'blank_prior-model.pt';assert sha(weights)==prior['model_sha']
    c=torch.load(weights,weights_only=False);vocab=c['vocab'];idx={s:i for i,s in enumerate(vocab)}
    m=Model(len(vocab));m.load_state_dict(c['state']);m.eval()
    def run(x):
        f,t=features(x)
        with torch.inference_mode():return m(torch.from_numpy(((f-c['mu'])/c['sd'])[None])).log_softmax(-1)[0].numpy()
    oldrows={r['key']:r for r in prior['train']}
    rows=[]; maxerr=0.; tail_count=0; unchanged_prefix_maxerr=0.
    for r in originals:
        k=r['key'];x=z[k];assert H(x)==r['pcm_sha']
        clean=z[k.rsplit('|',1)[0]+'|clean'];a,end=r['body_interval']
        # Fixed 100ms interval: final nominal 80ms + 20ms guard; preceding sham ends 10ms before body.
        tail=(end-1280,end+320);sham=(a-1760,a-160)
        def cut(span):
            # Quantized clean-domain attenuation; preserve exact integer residual in noisy view.
            q=np.rint(attenuate(clean,span,taper=80)).astype(np.int32)
            y=x.astype(np.int32)+(q-clean.astype(np.int32))
            assert y.min()>=-32768 and y.max()<=32767
            assert np.array_equal(y-q,x.astype(np.int32)-clean.astype(np.int32))
            return y.astype(np.int16),int(np.sum((q-clean.astype(np.int32)).astype(np.int64)**2))
        body=[idx[p.rstrip('012')]for p in r['parts'][r['body_index']]]
        fam=J(train/'design.json')['families'][r['family']]
        foil=[idx[p.rstrip('012')]for p in fam['phones'][1-r['role']]]
        p=saved[k]; assert H(p)==oldrows[k]['posterior_sha']
        pr=run(x);maxerr=max(maxerr,float(np.max(np.abs(pr-p))))
        es=events(p,body,end);fs=events(p,foil,end)
        assert [e[0]+end for e in es]==oldrows[k]['body_event_releases']
        assert [e[0]+end for e in fs]==oldrows[k]['foil_event_releases']
        assert events(pr,body,end)==es and events(pr,foil,end)==fs
        base=dict(key=k,root=r['root'],condition=r['condition'],pair=r['pair'],role=r['role'],nominal_end=end,geometry=(tail[0]>=a and sham[0]>=3200 and tail[1]<=len(x)))
        rows.append(dict(base,arm='original',events=es,foil=fs,pcm_sha=H(x),energy=0))
        if not base['geometry']:continue
        tail_count+=1
        for name,span in [('tail',tail),('sham',sham)]:
            y,en=cut(span); pp=run(y)
            n_pre=max(0,1+(span[0]-FRAME)//HOP)
            unchanged_prefix_maxerr=max(unchanged_prefix_maxerr,float(np.max(np.abs(pp[:n_pre]-pr[:n_pre]))))
            assert np.array_equal(pp[:n_pre],pr[:n_pre])
            rows.append(dict(base,arm=name,events=events(pp,body,end),foil=events(pp,foil,end),pcm_sha=H(y),energy=en,span=span,posterior_sha=H(pp)))
    # Use geometry-matched originals for all comparisons; timing audit separately includes ALL originals.
    groups={}
    for root in ('all','kitten','piper'):
        for cond in ('clean','5dB'):
            zz=[r for r in rows if (root=='all'or r['root']==root)and r['condition']==cond]
            groups[root+'|'+cond]=dict(all_original=summary([r for r in zz if r['arm']=='original']),matched={arm:summary([r for r in zz if r['geometry']and r['arm']==arm])for arm in ('original','tail','sham')})
            keyed={(r['key'],r['arm']):r for r in zz if r['geometry']}
            keys={k for k,arm in keyed if arm=='original'}
            good=lambda k,arm:len(keyed[k,arm]['events'])==1 and not keyed[k,arm]['foil']
            good_orig=[k for k in keys if good(k,'original')]
            groups[root+'|'+cond]['paired']=dict(original_unique=len(good_orig),retained_tail=sum(good(k,'tail')for k in good_orig),retained_sham=sum(good(k,'sham')for k in good_orig),retained_tail_and_sham=sum(good(k,'tail')and good(k,'sham')for k in good_orig),tail_event_before_edit=sum(good(k,'tail') and keyed[k,'tail']['events'][0][0]+keyed[k,'tail']['nominal_end']<=keyed[k,'tail']['span'][0] for k in good_orig))
    result=dict(scope='EXPOSED TRAIN diagnostic; TTS nominal marker not listener ground truth. 100ms attenuation is a terminal-region intervention, not proven final-phone removal. Sham equal duration not energy. All originals included timing; comparisons geometry matched; no trained candidate, no true negative acceptance.',model_sha=sha(weights),archive_sha=sha(train/'audio.npz'),max_original_logprob_difference=maxerr,max_unchanged_prefix_logprob_difference=unchanged_prefix_maxerr,geometry_rows=tail_count,replay_inferences=len(rows),groups=groups,rows=rows)
    (P/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    (P/'completion-aggregate.json').write_text(json.dumps({k:v for k,v in result.items()if k!='rows'},indent=2)+'\n')
    print(json.dumps({k:groups[k]for k in ('all|clean','all|5dB')},indent=2),flush=True)
if __name__=='__main__':main()
