"""Historical actual draws, post-hoc observer and new candidate admission.
Observer is diagnostic for historical admission, not retroactive truth.
"""
from pathlib import Path
import json,hashlib,collections,numpy as np
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1362_sequence'
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def pair_table(manifest,obs,selection):
    rows=manifest['rows'];O={r['key']:r for r in obs['rows']};Z=collections.defaultdict(dict)
    assert len(rows)==obs['actual']==len(O)
    for r in rows:
        o=O[r['pcm_key']];assert o['pcm_sha']==r['pcm_sha'];Z[r['pair']][r['condition'],r['role']]=(r,o)
    pairs=[]
    for p,g in sorted(Z.items()):
        assert set(g)=={(c,i)for c in ('clean','white5')for i in (0,1)};r=g['clean',0][0];fam=selection['families'][r['family']];contrast=tuple(q[r['position']].rstrip('012')for q in r['qs']);native=all(g['clean',i][0]['qualified']for i in (0,1));clean=all(g['clean',i][1]['expected_only']for i in (0,1));noise=all(g['white5',i][1]['expected_only']for i in (0,1))
        pairs.append(dict(pair=p,root=r['root'],voice=r['voice'],source=r['source'],carrier=r['carrier'],family=r['family'],position=fam['position_class'],length=len(r['qs'][0]),contrast=contrast,native=native,observer_clean=clean,observer_noise=noise,clean_support=native and clean,both_support=native and clean and noise))
    return pairs
def grouped(pairs,draws=None):
    G=collections.defaultdict(collections.Counter);families=collections.defaultdict(list)
    for p in pairs:
        k=p['root'];families[p['family']].append(p)
        for a in (k,k+'|voice'+str(p['voice']),k+'|carrier'+str(p['carrier']),k+'|voice'+str(p['voice'])+'|carrier'+str(p['carrier']),k+'|'+p['position']+'|'+('short'if p['length']==3 else'long'),k+'|contrast='+'/'.join(p['contrast'])):
            c=G[a];c['rendered']+=1
            for f in ('native','observer_clean','observer_noise','clean_support','both_support'):c[f]+=int(p[f])
            if draws is not None:
                n=draws.get(p['pair'],0);c['historically_admitted']+=int(p['native']);c['draws']+=n;c['unique_drawn']+=int(n>0);c['draws_posthoc_clean_supported']+=n*int(p['clean_support'])
    F=[]
    for family,v in sorted(families.items()):
        assert len(v)==8 and len({(x['root'],x['voice'],x['carrier'])for x in v})==8
        F.append(dict(family=family,position=v[0]['position'],length=v[0]['length'],contrast=v[0]['contrast'],native_cells=sum(x['native']for x in v),clean_cells=sum(x['clean_support']for x in v),both_cells=sum(x['both_support']for x in v)))
    return G,F
def schedule(pairs,accepted,seed=1364,steps=192):
    # New pool per complete blocks, never extra per-step quota, historical old and partially qualified crossed are separate sources.
    x=J(R/'v1352_local_phone/manifest.json');g=collections.defaultdict(list);new_ids={p['pair']for p in pairs if p['family']in accepted}
    assert all(p['clean_support']for p in pairs if p['pair']in new_ids)
    for r in x['rows']:
        if r['split']=='TRAIN' and r['condition']=='clean' and r['role']==0:
            g[r['root']].append(('old',r['pair']))
    prev=J(V/'train/check-manifest.json');old=collections.defaultdict(dict)
    for r in prev['rows']:
        if r['condition']=='clean':old[r['pair']][r['role']]=r
    for p,v in old.items():
        if len(v)==2 and all(x['qualified']for x in v.values()):g[v[0]['root']].append(('previous_crossed',p))
    for p in pairs:
        if p['pair']in new_ids:g[p['root']].append(('new_complete',p['pair']))
    rng=np.random.default_rng(seed);state={};used=collections.Counter();S=[];pool={root:sorted(g[root])for root in g}
    for step in range(steps):
        batch=[]
        for root in ('piper','kitten')*3:
            if root not in state or used[root]%len(pool[root])==0:state[root]=[pool[root][i]for i in rng.permutation(len(pool[root]))]
            key=state[root][used[root]%len(pool[root])];used[root]+=1;c=('clean','white5')[int(rng.random()<.65)];batch.append((key,c,root))
        S.append(batch)
    counts=collections.Counter((k[0],k[1],root)for batch in S for k,c,root in batch)
    stats={}
    for root,v in pool.items():
        n=np.array([counts[k[0],k[1],root]for k in v]);assert n.min()>=1 and n.max()-n.min()<=1
        stats[root]=dict(pool=len(v),unique=int((n>0).sum()),min_draws=int(n.min()),max_draws=int(n.max()),draws=int(n.sum()),by_source={s:dict(unique=sum(k[0]==s for k in v),draws=sum(counts[k[0],k[1],root]for k in v if k[0]==s))for s in ('old','previous_crossed','new_complete')})
    # Verify no repeated pair before root pool exhausted.
    for root,v in pool.items():
        d=[tuple(k)for b in S for k,c,z in b if z==root];n=len(v)
        for a in range(0,len(d),n):assert len(set(d[a:a+n]))==len(d[a:a+n])
    return S,stats
def main():
 old=pair_table(J(V/'train/check-manifest.json'),J(P/'old-observer-receipt.json'),J(V/'train/check-selection.json'));new=pair_table(J(P/'train/check-manifest.json'),J(P/'new-observer-receipt.json'),J(P/'train/check-selection.json'))
 for p in new:p['batch']='train';p['local_pair']=p['pair'];p['local_family']=p['family']
 second=pair_table(J(P/'train2/check-manifest.json'),J(P/'replenish-observer-receipt.json'),J(P/'train2/check-selection.json'))
 for p in second:p['batch']='train2';p['local_pair']=p['pair'];p['local_family']=p['family'];p['pair']+=10000;p['family']+=12
 new+=second
 draws=collections.Counter();all_draws=0;history=[]
 for f in ('schedule.json','long-schedule.json'):
  s=J(V/f);c=collections.Counter(k[1]for b in s for k,co in b if k[0]=='crossed');draws.update(c);all_draws+=sum(len(b)for b in s);history.append(dict(sha=sha(V/f),steps=len(s),crossed_draws=sum(c.values())))
 assert set(draws)=={p['pair']for p in old if p['native']}
 G,F=grouped(old,draws);H,K=grouped(new)
 native=[x['family']for x in K if x['native_cells']==8];clean=[x['family']for x in K if x['clean_cells']==8];both=[x['family']for x in K if x['both_cells']==8]
 # Do not lower the admission rule if no all-eight block passes.
 S,stats=schedule(new,set(clean));out=P/'candidate-schedule.json';out.write_text(json.dumps(S,separators=(',',':'))+'\n')
 write=dict(scope='TRAIN only; historical observer posthoc not original gate; new full root nested voice/carrier block requires all 8 native+clean reciprocal observer, noisy support independently diagnostic',old=dict(rendered_pairs=len(old),distinct_native=sum(p['native']for p in old),all_draws=all_draws,crossed_draws=sum(draws.values()),new_pair_draw_range=[min(draws.values()),max(draws.values())],schedule_bindings=history,group=G,families=F),new=dict(rendered_pairs=len(new),native_complete=len(native),clean_complete=len(clean),both_complete=len(both),group=H,families=K,complete_native_families=native,complete_clean_families=clean,complete_both_families=both),batches={batch:dict(pairs=sum(p['batch']==batch for p in new),native=sum(p['native'] for p in new if p['batch']==batch),clean_support=sum(p['clean_support'] for p in new if p['batch']==batch),both_support=sum(p['both_support'] for p in new if p['batch']==batch),complete_clean=sum(all(x['clean_support'] for x in new if x['family']==fam) for fam in {p['family']for p in new if p['batch']==batch})) for batch in ('train','train2')},candidate=dict(schedule_sha=sha(out),steps=len(S),root_stats=stats,executed=False,strict_new_pairs=len(clean)*8,fit_status='NOT_RUN'))
 (P/'public-aggregate.json').write_text(json.dumps(write,indent=2)+'\n')
 (P/'private-pair-receipt.json').write_text(json.dumps(dict(old=old,new=new,draws=draws),indent=2)+'\n')
 print('old',len(old),sum(p['native']for p in old),sum(draws.values()),all_draws,[(k,G[k])for k in ('piper','kitten')]);print('new',len(new),native,clean,both,[(k,H[k])for k in ('piper','kitten')]);print('schedule',stats)
if __name__=='__main__':main()
