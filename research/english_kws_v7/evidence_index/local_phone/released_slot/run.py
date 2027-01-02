from pathlib import Path
import ast,json,collections,time,numpy as np,torch
from torch.nn.functional import log_softmax
from train_margin import prepare,load_init,J,sha,H,extract
from outer import scan
from proposal import choose,near_mask
from slot import readouts
P=Path(__file__).resolve().parent;R=P.parent;B=R/'v1367_segment_moment';OLD=R/'v1369_competition'
def main():
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    D=J(B/'segment-receipt.json');C=D['clips'];rows=D['rows'];old=J(OLD/'private-proposals.json');oldmap={(r['i'],r['phase']):r for r in old if r['mode']=='uniform'};eligible=sorted({i for i,_ in oldmap});m,mu,sd,_=load_init();m.eval();F0,*_=prepare()
    Q=R/'v1366_normalized/check';M=J(Q/'check-manifest.json');assert sha(Q/'check-audio.npz')==M['audio_sha'];A=np.load(Q/'check-audio.npz');lp={};t=time.monotonic()
    with torch.no_grad():
        for i in eligible:
            c=C[i]
            if c['split']=='exposed_check':
                y=A[c['key']];assert H(y)==c['pcm_sha'];x=(extract(y)-mu)/sd
            else:x=F0[ast.literal_eval(c['key'])]
            z=m.trunk(torch.tensor(x)[None],return_hidden=True)[0][0];lp[i]=log_softmax(z,-1).numpy()
    out=[];g=collections.defaultdict(list);parity=0;oldparity=0;cells=0
    for i in eligible:
        c=C[i];q=c['q'];k=len(q);f=c['foil'];qs=[q,f]+c['absent'];ix=c['jitter']['0'];lo=rows[ix[0]]['start'];hi=rows[ix[-1]]['end'];d0=np.flatnonzero(np.array(q)!=f)
        assert len(d0)==1;critical=rows[ix[d0[0]]];assert critical['critical']
        support=(critical['start'],critical['end']);v,s,d=scan(lp[i],qs,[k*j for j in (4,6,8,10)]);cells+=v.size;near=near_mask(s,d,lo,hi)
        for phase in (0,2):
            selected=choose(s,d,None,phase);nn=selected[near[selected]];old=oldmap[i,phase];assert len(selected)==old['windows'] and bool(len(nn))==old['coverage'];oldparity=max(oldparity,abs(float(v[selected,0].max())-old['score']))
            r=dict(i=i,phase=phase,near_available=bool(len(nn)),n_near=len(nn),near_rows=[],best=None)
            if len(nn):
                best=int(nn[np.argmax(v[nn,0])]);assert float(v[best,0])==old['near_score']
                for j in nn:
                    z=readouts(lp[i],int(s[j]),int(d[j]),q,f,support)
                    parity=max(parity,abs(z['bin']/k-(v[j,0]-v[j,1])))
                    z['all_comp_win']=bool(v[j,0]>v[j,1:].max());z['absent_win']=bool(v[j,0]>v[j,2:].max());z['span_index']=int(j)
                    r['near_rows'].append(z)
                    if j==best:r['best']=z
            out.append(r);g[c['split'],c['source'],c['condition'],phase].append(r)
    assert parity<2e-6 and oldparity==0
    result={}
    for key,rr in g.items():
        a=collections.Counter();p=collections.defaultdict(dict);strat=collections.defaultdict(collections.Counter);marg=collections.defaultdict(list)
        for r in rr:
            c=C[r['i']];a['n']+=1;a['near_available']+=r['near_available'];a['n_near']+=r['n_near'];z=r['best']
            if z is None:continue
            a['native_wholly_inside']+=z['native_wholly_inside'];a['no_overlap']+=z['overlap'] is None;a['support_outside']+=z['support_inside'] is None;a['center_unclipped']+=z['center_unclipped']
            a['true_beat_all']+=z['all_comp_win'];a['true_beat_absent']+=z['absent_win'];a['all_near_bin_win']+=all(v['bin']>0 for v in r['near_rows'])
            kind='onset'if z['critical']==0 else 'final'if z['critical']==z['k']-1 else 'medial'
            dur='short_1_2'if z['native_length']<=2 else 'medium_3_4'if z['native_length']<=4 else 'long_5plus'
            for name in ('bin','overlap','support_inside','native','center','mirror','left','right'):
                v=z[name]
                if v is None:continue
                a[name+'_n']+=1;a[name+'_win']+=v>0;a[name+'_rescued']+=z['bin']<=0 and v>0;a[name+'_lost']+=z['bin']>0 and v<=0;marg[name].append(v)
                p[c['pair'],name][c['role']]=v
                for k in (kind,dur):
                    strat[k][name+'_n']+=1;strat[k][name+'_win']+=v>0;strat[k][name+'_rescued']+=z['bin']<=0 and v>0
            if z['mirror'] is not None:
                a['mirror_common_n']+=1
                for name in ('bin','center','mirror'):a['mirror_common_'+name+'_win']+=z[name]>0;a['mirror_common_'+name+'_rescued']+=z['bin']<=0 and z[name]>0
            if z['left'] is not None and z['right'] is not None:
                a['offset_common_n']+=1
                for name in ('bin','center','left','right'):a['offset_common_'+name+'_win']+=z[name]>0
        for (pair,name),q in p.items():
            if len(q)==2:a[name+'_pairs']+=1;a[name+'_both']+=q[0]>0 and q[1]>0
        result['|'.join(map(str,key))]=dict(counts=dict(a),median_margin={k:float(np.median(v))for k,v in marg.items()},strata={k:dict(v)for k,v in strat.items()})
    (P/'private-slots.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
    (P/'public-aggregate.json').write_text(json.dumps(dict(scope='same actual uniform near releases, native timing oracle only, not event/FAR',base=D['base'],forwards=len(lp),cells=int(cells),parity=parity,release_parity=oldparity,seconds=time.monotonic()-t,groups=result),indent=2)+'\n')
    for k,r in result.items():
        if 'exposed_check' in k and 'white5' in k:print(k,r['counts'],flush=True)
    print('forward',len(lp),'cells',cells,'parity',parity,'seconds',time.monotonic()-t,flush=True)
if __name__=='__main__':main()
