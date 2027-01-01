"""Aggregate the frozen fresh board and retained stream scores. No parameter choice."""
from pathlib import Path
import sys,json,collections,numpy as np
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1347_reciprocal'))
from runtime import callbacks,match
J=lambda p:json.loads(p.read_text())
def main():
    B=J(P/'body-receipt.json');T=J(P/'observer-receipt.json');D=J(P/'check-manifest.json');E=J(P/'stream-aggregate.json');Z=np.load(P/'stream-trace.npz')
    lookup={r['pcm_key']:r for r in D['rows']};obs={r['key']:r for r in T['rows']};Q=sorted(set(i[0]for s in E['streams'].values()for i in s['intents']))
    if set(lookup)!=set(obs)or any(lookup[k]['pcm_sha']!=v['pcm_sha']for k,v in obs.items()):raise ValueError('observer coverage')
    te=collections.defaultdict(collections.Counter);pt=collections.defaultdict(dict)
    for k,r in obs.items():
        g=te[r['root']+'|'+r['condition']];g['rows']+=1;g['correct']+=int(r['expected_only']);g['foil']+=int(r['foil_present']);pt[r['root'],r['condition'],r['pair']][r['role']]=r['expected_only']
    for (rt,c,p),v in pt.items():g=te[rt+'|'+c];g['pairs']+=1;g['pair_both']+=int(len(v)==2 and all(v.values()))
    b=collections.defaultdict(collections.Counter);pb=collections.defaultdict(dict);dur=[]
    for r in B['rows']:
        if lookup[r['key']]['pcm_sha']!=r['pcm_sha']:raise ValueError('student PCM')
        tc=obs[r['key']]['expected_only'];r0=lookup[r['key']]
        if r['arm']=='warm_dense'and r['body_frames'] is not None:
            u=len(r0['qs'][r0['role']]);dur.append(r['body_frames']/u)
        for i,m in enumerate(('singleton','contiguous')):
            k=r['arm']+'|'+r['root']+'|'+r['condition']+'|'+m;g=b[k];g['rows']+=1;g['qualified']+=int(r['qualified']);g['teacher_correct']+=int(tc)
            z=r['scores'][i]if r['scores']is not None else None;c=r['critical'];g['critical_supported']+=int(c is not None);g['critical_top']+=int(c is not None and c[2]);g['critical_absolute']+=int(c is not None and c[0]>=.2 and c[0]>c[1]);g['path_supported']+=int(z is not None)
            g['relative']+=int(z is not None and z[0]>z[1]);v=z is not None and z[0]>max(z[1],z[2]);g['winner']+=int(v);o=v and z[0]>=np.log(.2);g['absolute']+=int(o);g['teacher_correct_absolute']+=int(tc and o);pb[k,r['pair']][r['role']]=(v,o)
    for (k,p),v in pb.items():g=b[k];g['pairs']+=1;g['pair_winner']+=int(len(v)==2 and all(z[0]for z in v.values()));g['pair_absolute']+=int(len(v)==2 and all(z[1]for z in v.values()))
    agg={};lat={}
    for a,groups in E['arms'].items():
        for m in ('singleton','contiguous'):
            for th in ('0.025','0.05','0.1','0.2'):
                g=collections.Counter();delays=[]
                for k,row in groups.items():
                    ints=E['streams'][k]['intents'];ends=Z[a+'|'+k+'|ends'];z=Z[a+'|'+k+'|'+m];events=callbacks(z,ends,Q,np.log(float(th)));c=match(events,ints)
                    if dict(c)!=row[m]['fixed'][th]:raise ValueError('replay')
                    g.update(c);matched=set()
                    for q,t in events:
                        p=[i for i,(u,s,e)in enumerate(ints)if q==u and e<=t<=e+8000]
                        if p and p[0]not in matched:matched.add(p[0]);delays.append((t-ints[p[0]][2])/16.)
                agg[a+'|'+m+'|'+th]=dict(g);lat[a+'|'+m+'|'+th]=np.percentile(delays,[50,95]).tolist()if delays else None
    (P/'aggregate.json').write_text(json.dumps(dict(scope='new frozen synthetic source/word board, no fit or threshold selection, native duration time proxy, not real natural FAR or SSC305',teacher=te,body=b,stream=agg,nominal_matched_delay_ms=lat,nominal_body_frames_per_phone_percentile=np.percentile(dur,[0,10,50,90,100]).tolist(),grid_coverage=int(sum(4<=v<=10 for v in dur)),grid_total=len(dur),teacher_forwards=T['actual'],body_forwards=B['actual'],stream_forwards=E['model_forwards'],query_mode_scores=E['query_mode_scores'],fits=B['fits']),indent=2)+'\n')
if __name__=='__main__':main()
