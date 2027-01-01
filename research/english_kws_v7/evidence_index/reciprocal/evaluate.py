"""Two physically independent content panels; CAL freezes thresholds before
LOCKED scoring. 4 target families plus 2 non-intent families in each split."""
import sys,json,collections
from pathlib import Path
import numpy as np,torch
from runtime import load,features,score,callbacks,match,queries,J,sha,H
P=Path(__file__).resolve().parent
def main():
    split=sys.argv[1]
    if split not in ('CAL','LOCKED'):raise ValueError('split')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    d=J(P/'manifest.json');fp=P/'audio.npz'
    if sha(fp)!=d['audio_sha']:raise ValueError('audio archive')
    z=np.load(fp);ks,Q=queries(d,split);states={a:load(a)for a in ('baseline_bce','baseline_recip','point_bce','point_recip','geometry_recip')};fitsha={a:sha(P/(a+'-fit.json'))for a in states}
    if split=='LOCKED':
        cal=J(P/'calibration.json')
        if cal['fit_sha']!=fitsha or cal['manifest_sha']!=sha(P/'manifest.json') or cal['runtime_sha']!=sha(P/'runtime.py') or cal['locked_queries']!=ks:raise ValueError('calibration binding')
    result={};receipts=[];sc={}
    for root in ('piper','kitten'):
        for cond in ('clean','white5'):
            rows=[r for r in d['rows']if r['split']==split and r['root']==root and r['condition']==cond]
            rng=np.random.default_rng(1346000+(0 if split=='CAL'else 1));rows=[rows[i]for i in rng.permutation(len(rows))];parts=[];intent=[];off=0;negsec=0.
            for r in rows:
                x=z[r['key']]
                if H(x)!=r['pcm_sha']:raise ValueError('PCM')
                q=2*r['family']+r['role'];s,e=r['span']
                if q in ks:intent.append((q,s+off,e+off))
                else:negsec+=(len(x)+1600)/16000
                parts.extend([x,np.zeros(1600,np.int16)]);off+=len(x)+1600
            pcm=np.concatenate(parts);group=root+'|'+cond;sc[group]=dict(pcm_sha=H(pcm),intent=intent,seconds=len(pcm)/16000,negative_seconds=negsec,rows=[r['key']for r in rows],arms={})
            for a,state in states.items():
                h=features(state,pcm);ends=np.arange(8,len(h)+1,4);p=score(state,h,ends,Q);sc[group]['arms'][a]=(p,ends);print(split,group,a,p.shape,flush=True)
    if split=='CAL':
        thresh={};diagnostic={};audit={}
        for a in states:
            # Equal fixed grid; zero wrong callbacks on this short synthetic CAL
            # is a feasibility screen, not natural FAR. Choose max recall then
            # highest (most conservative) threshold; never use LOCKED.
            grid=np.arange(-12.,12.0001,.25).tolist();grid.append(float(max(x['arms'][a][0].max()for x in sc.values())+1.))
            cand=[]
            for th in grid:
                c=collections.Counter()
                for x in sc.values():
                    p,e=x['arms'][a];c.update(match(callbacks(p,e,ks,th),x['intent']))
                cand.append(dict(threshold=th,**dict(c)))
            eligible=[v for v in cand if v['false']==0]
            best=max(eligible,key=lambda v:(v['matched'],v['threshold']));thresh[a]=best['threshold'];one=max([v for v in cand if v['false']<=1],key=lambda v:(v['matched'],-v['false'],v['threshold']));diagnostic[a]=one['threshold'];audit[a]=dict(chosen=best,diagnostic_one_false=one,grid=cand)
        cal=dict(fit_sha=fitsha,manifest_sha=sha(P/'manifest.json'),runtime_sha=sha(P/'runtime.py'),policy='max correct at zero CAL false, equal grid, higher threshold tie break; synthetic screen not V3 FAR',thresholds=thresh,diagnostic_thresholds=diagnostic,cal_queries=ks,locked_queries=[2*i+j for i in range(6,10)for j in (0,1)],audit=audit)
        (P/'calibration.json').write_text(json.dumps(cal,indent=2)+'\n')
    else:thresh=cal['thresholds'];diagnostic=cal['diagnostic_thresholds']
    for a in states:
        result[a]={}
        for group,x in sc.items():
            p,e=x['arms'][a];ev=callbacks(p,e,ks,thresh[a]);cnt=match(ev,x['intent']);d_ev=callbacks(p,e,ks,diagnostic[a]);d_cnt=match(d_ev,x['intent']);result[a][group]=dict(seconds=x['seconds'],negative_seconds=x['negative_seconds'],threshold=thresh[a],**dict(cnt),diagnostic_one_false=dict(threshold=diagnostic[a],**dict(d_cnt)));receipts.append(dict(arm=a,group=group,pcm_sha=x['pcm_sha'],intents=x['intent'],events=ev,diagnostic_events=d_ev,rows=x['rows']))
    prefix=split.lower();(P/(prefix+'-aggregate.json')).write_text(json.dumps(dict(arms=result,query_keys=ks,calibration_sha=sha(P/'calibration.json'),scope='synthetic short continuous mixed intent and non-intent; no natural FAR or target qualification'),indent=2)+'\n');(P/(prefix+'-receipt.json')).write_text(json.dumps(receipts,separators=(',',':'))+'\n')
if __name__=='__main__':main()
