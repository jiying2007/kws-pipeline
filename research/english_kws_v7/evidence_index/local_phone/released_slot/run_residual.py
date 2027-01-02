from pathlib import Path
import ast,json,collections,time,numpy as np,torch
from torch.nn.functional import log_softmax
from train_margin import prepare,load_init,J,sha,H,extract
from outer import scan
from proposal import choose,near_mask
from candidate import Identity
from decompose import evaluate,MODES
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1367_segment_moment';OLD=R/'v1370_slot'
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    D=J(B/'segment-receipt.json');C=D['clips'];rows=D['rows'];m,mu,sd,_=load_init();m.eval();F0,*_=prepare()
    Q=R/'v1366_normalized/check';M=J(Q/'check-manifest.json');assert sha(Q/'check-audio.npz')==M['audio_sha'];A=np.load(Q/'check-audio.npz')
    eligible=[i for i,c in enumerate(C)if c['split']!='head_fit' and len(c['jitter']['0'])==len(c['q']) and min(c['jitter']['0'])>=0]
    lp={};t=time.monotonic();err=mass=parity=0.;cells=0
    old={(r['i'],r['phase'],r['mode']):r for r in J(OLD/'private-candidate.json')}
    f=OLD/'identity-model.pt';assert sha(f)=='3baf6a98f8a119b64227e9e4d52a2c970bff050bddd4399ae466f38117437ccd';w=torch.load(f,weights_only=True);model=Identity();model.load_state_dict(w['model']);model.eval()
    out=[];ag=collections.defaultdict(list);shifts=collections.defaultdict(list)
    with torch.no_grad():
        for i in eligible:
            c=C[i]
            if c['split']=='exposed_check':
                y=A[c['key']];assert H(y)==c['pcm_sha'];x=(extract(y)-mu)/sd
            else:x=F0[ast.literal_eval(c['key'])]
            lp[i]=log_softmax(m.trunk(torch.tensor(x)[None],return_hidden=True)[0][0],-1).numpy()
        for i,logp in lp.items():
            c=C[i];k=len(c['q']);qs=[c['q'],c['foil']]+c['absent'];Ls=[k*j for j in (4,6,8,10)];v,s,d=scan(logp,qs,Ls)
            ix=c['jitter']['0'];lo=rows[ix[0]]['start'];hi=rows[ix[-1]]['end'];near=near_mask(s,d,lo,hi);j=c['unrelated']
            if j is not None:V,S,E=scan(lp[j],[c['q']],Ls)
            for phase in (0,2):
                sel=choose(s,d,None,phase);a,shift,e,mm=evaluate(logp,s[sel],d[sel],qs,model,w['mu'],w['sd']);n=near[sel];err=max(err,e);mass=max(mass,mm);parity=max(parity,float(np.abs(a[0]-v[sel]).max()));cells+=len(sel)*39*k
                b0=int(np.flatnonzero(n)[a[0,n,0].argmax()])if n.any()else None
                neg=None;ns=None
                if j is not None:
                    zz=choose(S,E,None,phase);neg,ns,e,mm=evaluate(lp[j],S[zz],E[zz],[c['q']],model,w['mu'],w['sd']);err=max(err,e);mass=max(mass,mm);cells+=len(zz)*39*k
                group=(c['split'],c['source'],c['condition'],phase)
                shifts[group].append(dict(near=float(shift[n].mean())if n.any()else None,off=float(shift[~n].mean())if (~n).any()else None,baseline_near=float(shift[b0])if b0 is not None else None,raw_peak=float(shift[a[1,:,0].argmax()]),unrelated=float(ns.mean())if ns is not None else None))
                for mi,mode in enumerate(MODES):
                    z=a[mi];p=int(z[:,0].argmax());b=int(np.flatnonzero(n)[z[n,0].argmax()])if n.any()else None
                    rec=dict(i=i,phase=phase,mode=mode,coverage=bool(n.any()),near_peak=bool(n[p]),joint=bool(n[p]and z[p,0]>z[:,1:].max()),sibling_win=bool(b is not None and z[b,0]>z[b,1]),fixed_sibling=bool(b0 is not None and z[b0,0]>z[b0,1]),all_same=bool(b is not None and z[b,0]>z[b,1:].max()),best=float(z[p,0]),near=float(z[b,0])if b is not None else None,off=float(z[~n,0].max())if (~n).any()else None,wrong=float(z[:,1:].max()),negative=float(neg[mi].max())if neg is not None else None)
                    if mi<2:
                        prev=old[i,phase,('baseline','identity')[mi]]
                        assert all(rec[x]==prev[x]for x in ('near_peak','joint','sibling_win','all_same'))
                        assert abs(rec['best']-prev['best'])<1e-5
                    out.append(rec);ag[group+(mode,)].append(rec)
    result={}
    for key,rr in ag.items():
        u=[r for r in rr if r['negative'] is not None];p=np.array([r['best']for r in u]);n=np.array([r['negative']for r in u]);d=p[:,None]-n[None,:]
        result['|'.join(map(str,key))]=dict(n=len(rr),**{x:sum(r[x]for r in rr)for x in ('coverage','near_peak','joint','sibling_win','fixed_sibling','all_same')},unrelated_n=len(u),unrelated_win=int((p>n).sum()),unrelated_auc=float(np.mean((d>0)+.5*(d==0))))
    sh={'|'.join(map(str,k)):{x:float(np.median([r[x]for r in v if r[x] is not None])) for x in v[0] if any(r[x]is not None for r in v)}for k,v in shifts.items()}
    meta=dict(scope='exposed diagnostic, no training or threshold fitted; nominal span proxy only',base=D['base'],identity_sha=sha(f),forwards=len(lp),slot_phone_cells=cells,raw_gather_error=err,phone_mass_error=mass,baseline_error=parity,seconds=time.monotonic()-t,groups=result,common_median=sh)
    (P/'public-aggregate.json').write_text(json.dumps(meta,indent=2)+'\n');(P/'private-rows.json').write_text(json.dumps(out,separators=(',',':'))+'\n');(P/'private-shifts.json').write_text(json.dumps({str(k):v for k,v in shifts.items()},separators=(',',':'))+'\n')
    for k,v in result.items():
        if 'exposed_check' in k and 'white5' in k:print(k,v,flush=True)
    print({k:v for k,v in meta.items()if k not in ('groups','common_median')},flush=True)
if __name__=='__main__':main()
