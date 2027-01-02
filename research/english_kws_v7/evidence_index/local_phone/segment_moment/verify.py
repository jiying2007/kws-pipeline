"""Validate immutable cache, group split, common schedule, actual weights and predictions."""
from pathlib import Path
import json,hashlib,collections,numpy as np
P=Path(__file__).resolve().parent;R=P.parent
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
    d=J(P/'segment-receipt.json');rows=d['rows'];clips=d['clips'];assert sha(P/'segment-cache.npz')==d['cache_sha'];Z=np.load(P/'segment-cache.npz');assert all(len(Z[m])==len(rows) for m in ('zero','max','moment','trunk')) and len(rows)==34536 and len(clips)==2676
    sets={k:{tuple(c['q'])for c in clips if c['split']==k}for k in ('head_fit','inner_held','exposed_check')};assert all(not (a&b) for k,a in sets.items()for l,b in sets.items()if k!=l)
    pcm={k:{c['pcm_sha']for c in clips if c['split']==k}for k in sets};assert all(not(a&b)for k,a in pcm.items()for l,b in pcm.items()if k!=l)
    r=J(R/'v1366_normalized/check/check-manifest.json');assert pcm['exposed_check']=={k['pcm_sha']for k in r['rows']}
    for i,c in enumerate(clips):
        for j,V in c['jitter'].items():
            for slot,t in enumerate(V):
                if t<0:continue
                v=rows[t];assert v['clip']==i and v['slot']==slot and v['jitter']==int(j)and v['label']==c['q'][slot]and v['foil']==c['foil'][slot]and v['end']>v['start']
        if c.get('unrelated')is not None:
            k=clips[c['unrelated']];q=tuple(c['q']);full=k['full'];assert k['split']==c['split']and k['source']==c['source']and k['condition']==c['condition']and k['q']not in (c['q'],c['foil'])and len(k['q'])==len(q)and not any(tuple(full[i:i+len(q)])==q for i in range(len(full)-len(q)+1))
    S=np.array(J(P/'head-schedule.json'));assert S.shape==(192,128) and all(clips[rows[t]['clip']]['split']=='head_fit'for t in S.ravel())
    for s in S:
        assert len(set(s))==128 and sorted(collections.Counter((clips[rows[t]['clip']]['source'],clips[rows[t]['clip']]['condition'])for t in s).values())==[32]*4
    sig=set()
    for m in ('zero','max','moment'):
        f=J(P/(m+'-fit.json'));assert f['mode']==m and f['schedule_sha']==sha(P/'head-schedule.json')and f['cache_sha']==d['cache_sha']and f['sha']==sha(P/(m+'-head.pt'))and f['pred_sha']==sha(P/(m+'-pred.npy'))and f['examples']==S.size and f['updates']==len(S) and f['params']==23207;sig.add(f['init'])
        a=np.load(P/(m+'-pred.npy'));assert a.shape==(len(rows),39)and np.isfinite(a).all();assert np.abs(np.exp(a).sum(-1)-1).max()<1e-5
    assert len(sig)==1
    o=dict(cache_rows=len(rows),clips=len(clips),word_paths={k:len(v)for k,v in sets.items()},pcm_hashes={k:len(v)for k,v in pcm.items()},actual_schedule=[int(x)for x in S.shape],unique_sample_rows=len(set(S.ravel())),train_draws=int(S.size)*3,initial_state=list(sig)[0],same_split=True,scope='head-only fit disjoint, original trunk exposed to historical train, no CHECK fitting')
    (P/'verify-aggregate.json').write_text(json.dumps(o,indent=2)+'\n');print(o)
if __name__=='__main__':main()
