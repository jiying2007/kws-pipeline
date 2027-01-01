"""CAL-only physical control: same PCM, query swap, body vs equal-length
carrier sham, and byte-identical prefix with altered future. No threshold fit."""
from pathlib import Path
import json,collections
import numpy as np,torch
from runtime import load,features,score,queries,J,sha,H
from train import ids,foil
P=Path(__file__).resolve().parent
def taper_remove(x,a,b):
    y=x.astype(float).copy();n=b-a;fade=min(160,n//2);w=np.zeros(n)
    if fade:w[:fade]=np.linspace(1,0,fade,endpoint=False);w[-fade:]=np.linspace(0,1,fade,endpoint=False)
    y[a:b]*=w;return np.rint(y).astype(np.int16)
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    d=J(P/'manifest.json');z=np.load(P/'check-audio.npz')
    if sha(P/'check-audio.npz')!=d['check_audio_sha']:raise ValueError('archive')
    ks,_=queries(d,'CAL');rows=[r for r in d['rows']if r['split']=='CAL'and r['condition']=='clean'and 2*r['family']+r['role']in ks]
    # fixed first geometrically feasible row per family/root/role, no score-dependent selection
    selected={};excluded=0
    for r in rows:
        s,e=r['body_span'];x=z[r['key']];a=max(0,int(s)-640);b=min(len(x),int(np.ceil(e))+640);L=b-a;sham_a=3200;sham_b=sham_a+L
        if sham_b+320>a:excluded+=1;continue
        selected.setdefault((r['root'],r['family'],r['role']),(r,a,b,sham_a,sham_b))
    rec=[];agg={};prefix=[]
    for arm in ('baseline','point','geometry'):
        state=load(arm);g=collections.defaultdict(list)
        for (root,_,_),rr in selected.items():
            r,a,b,c,d0=rr;y=z[r['key']]
            if H(y)!=r['pcm_sha']:raise ValueError('PCM')
            q=ids(r['parts'][r['body_index']]);f=foil(q,{ids(p)for p in r['parts']});e=r['body_span'][1];end=min(len(y)//160,int(np.ceil((e+2560)/160)))
            variants={'original':y,'body':taper_remove(y,a,b),'sham':taper_remove(y,c,d0)}
            scores={}
            for kind,x in variants.items():
                h=features(state,x);p=score(state,h,[end],[q,f])[0];scores[kind]=[float(v)for v in p]
            removed=[float(np.sum(y.astype(float)**2)-np.sum(variants[k].astype(float)**2))for k in ('body','sham')];r0=scores['original'];rb=scores['body'];rs=scores['sham']
            g[root].append(dict(ref=r0[0],foil=r0[1],body_ref=rb[0],body_foil=rb[1],sham_ref=rs[0],sham_foil=rs[1],body_removed=removed[0],sham_removed=removed[1]))
            rec.append(dict(arm=arm,key=r['key'],query=q,foil=f,spans=[[a,b],[c,d0]],scores=scores,removed_energy=removed))
            # byte-identical prefix before deliberately modified future, actual PCM re-extraction.
            cut=(min(end-2,max(12,int(r['body_span'][0]//160))))*160
            if cut>0 and cut<len(y):
                other=y.copy();other[cut:]=0
                if not np.array_equal(y[:cut],other[:cut]):raise ValueError('prefix identity')
                A=features(state,y);B=features(state,other);C=features(state,y[:cut]);n=cut//160
                ev=[score(state,x,[n],[q,f])[0]for x in (A,B,C)]
                prefix.append(dict(arm=arm,key=r['key'],cut=cut,hidden_max=float(max(np.max(abs(A[:n]-B[:n])),np.max(abs(A[:n]-C)))),logit_max=float(max(np.max(abs(ev[0]-ev[1])),np.max(abs(ev[0]-ev[2]))))))
        summary={}
        for root,rr in g.items():
            m=lambda k:float(np.median([r[k]for r in rr]));summary[root]=dict(rows=len(rr),original_ref=m('ref'),body_ref=m('body_ref'),sham_ref=m('sham_ref'),original_ref_wins=sum(r['ref']>r['foil']for r in rr),body_ref_wins=sum(r['body_ref']>r['body_foil']for r in rr),sham_ref_wins=sum(r['sham_ref']>r['sham_foil']for r in rr),median_body_drop=float(np.median([r['ref']-r['body_ref']for r in rr])),median_sham_drop=float(np.median([r['ref']-r['sham_ref']for r in rr])),median_body_removed=m('body_removed'),median_sham_removed=m('sham_removed'))
        agg[arm]=summary
    (P/'control-aggregate.json').write_text(json.dumps(dict(scope='CAL clean physical controls, fixed geometric selection, nominal spans, nominal body erasure and equal duration carrier sham; unequal removed energy, not FAR',selected=len(selected),excluded_geometry=excluded,groups=agg,prefix_count=len(prefix),max_prefix_hidden=max(r['hidden_max']for r in prefix),max_prefix_logit=max(r['logit_max']for r in prefix)),indent=2)+'\n');(P/'control-receipt.json').write_text(json.dumps(dict(controls=rec,prefix=prefix),separators=(',',':'))+'\n')
if __name__=='__main__':main()
