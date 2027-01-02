from pathlib import Path
import ast,json,collections,hashlib,time,numpy as np,torch
from torch.nn.functional import log_softmax
from train_margin import prepare,load_init,J,sha,H,extract
from geometry import evaluate,MODES
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1367_segment_moment'
def auc(a,b):
    v=np.array(a)[:,None]-np.array(b)[None,:];return float(np.mean((v>0)+.5*(v==0)))
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    f=B/'segment-receipt.json';D=J(f);C=D['clips'];rows=D['rows'];base=np.load(B/'segment-cache.npz')['trunk'];m,mu,sd,_=load_init();m.eval();F0,*_=prepare()
    Q=R/'v1366_normalized/check';M=J(Q/'check-manifest.json');assert sha(Q/'check-audio.npz')==M['audio_sha'];A=np.load(Q/'check-audio.npz')
    eligible={i for i,c in enumerate(C) if c['split']!='head_fit' and len(c['jitter']['0'])==len(c['q']) and min(c['jitter']['0'])>=0}
    # same query bank, same actual matched unrelated speech, same physical exterior span for each utterance
    lp={};t=time.monotonic()
    with torch.no_grad():
        for i in sorted(eligible):
            c=C[i]
            if c['split']=='exposed_check':
                y=A[c['key']];assert H(y)==c['pcm_sha'];x=(extract(y)-mu)/sd
            else:x=F0[ast.literal_eval(c['key'])]
            z=m.trunk(torch.tensor(x)[None],return_hidden=True)[0][0];lp[i]=log_softmax(z,-1).numpy()
    data=[];maxerr=0;partitions=0
    def support(i):return [(rows[k]['start'],rows[k]['end'])for k in C[i]['jitter']['0']]
    for i in sorted(eligible):
        c=C[i];qs=[c['q'],c['foil']]+c['absent'];ix=c['jitter']['0'];q=c['q'];s=support(i)
        v,g=evaluate(lp[i],s,qs);ref=base[ix][:,q] # gather diagonal
        maxerr=max(maxerr,abs(float(v['support'][0])-float(np.diag(ref).mean())))
        j=c['unrelated'];neg=None
        if j is not None:
            assert j in eligible
            neg,_=evaluate(lp[j],support(j),[q])
        partitions+=len(qs)+(j is not None)
        data.append(dict(i=i,g=g,scores={k:x.tolist()for k,x in v.items()},neg={k:float(x[0])for k,x in neg.items()}if neg else None))
    assert maxerr<1e-5
    groups=collections.defaultdict(list)
    for r in data:
        c=C[r['i']];groups[c['split'],c['source'],c['condition']].append(r)
    results={}
    for g,rr in groups.items():
        a={}
        for mode in MODES:
            v=[r['scores'][mode] for r in rr];u=[(r['scores'][mode][0],r['neg'][mode])for r in rr if r['neg'] is not None];pairs=collections.defaultdict(dict)
            for r,x in zip(rr,v):
                c=C[r['i']];pairs[c['pair']][c['role']]=x[0]-x[1]
            pp=[p for p in pairs.values() if len(p)==2];a[mode]=dict(n=len(v),sibling=sum(x[0]>x[1]for x in v),all_win=sum(x[0]>max(x[1:])for x in v),pairs=len(pp),both=sum(p[0]>0 and p[1]>0 for p in pp),unrelated_n=len(u),unrelated_win=sum(x>y for x,y in u),unrelated_auc=auc(*zip(*u))if u else None,median_margin=float(np.median([x[0]-max(x[1:]) for x in v])),median_pos=float(np.median([x[0]for x in v])),median_neg=float(np.median([y for x,y in u]))if u else None)
        results['|'.join(g)]=dict(arms=a,median_gap=float(np.median([r['g']['gaps']for r in rr])),median_frames=float(np.median([r['g']['frames']for r in rr])),mean_ind_boundary_error=float(np.mean([r['g']['ind_error']for r in rr])),mean_free_boundary_error=float(np.mean([r['g']['free_error']for r in rr])))
    d=dict(scope=D['scope']+'; known outer span and slot count, no continuous FAR',base=D['base'],source_receipt_sha=sha(f),forwards=len(lp),queries=partitions,oracle_max_error=maxerr,seconds=time.monotonic()-t,groups=results)
    (P/'private-geometry.json').write_text(json.dumps(data,separators=(',',':'))+'\n');(P/'public-aggregate.json').write_text(json.dumps(d,indent=2)+'\n')
    for g,r in results.items():
        print(g,r['median_gap'],r['median_frames'],[(k,a['all_win'],a['n'],a['both'],a['pairs'],round(a['unrelated_auc'],4),round(a['median_margin'],3))for k,a in r['arms'].items()],flush=True)
    print('forward',len(lp),'queries',partitions,'parity',maxerr,'secs',time.monotonic()-t,flush=True)
if __name__=='__main__':main()
