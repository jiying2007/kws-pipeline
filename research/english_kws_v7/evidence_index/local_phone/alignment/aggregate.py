"""Aggregate all rows; teacher-success-conditioned figures are diagnostic only."""
from pathlib import Path
import json,collections,re,hashlib
import numpy as np
P=Path(__file__).resolve().parent;B=P.parent/'v1352_local_phone'
J=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def word_span(r):
    if len(r['tokens'])!=len(r['timestamps']) or not r['tokens']:return None
    # Match only unique exact lexical span in concatenated tokens, preserving origin.
    chars=''.join(r['tokens']).replace('▁',' ');hits=list(re.finditer(r'(?<![a-z])'+re.escape(r['expected'])+r'(?![a-z])',chars.lower()))
    if len(hits)!=1:return None
    a,b=hits[0].span();indices=[];i=0
    for j,t in enumerate(r['tokens']):
        e=i+len(t)
        if i<b and e>a:indices.append(j)
        i=e
    if not indices:return None
    return [float(r['timestamps'][indices[0]]),float(r['timestamps'][indices[-1]])]
def ag_student(rs):
    g=collections.Counter();lag=collections.defaultdict(collections.Counter);peaks=[];margins=[];pp=collections.defaultdict(dict)
    for r in rs:
        g['rows']+=1;g['positions']+=len(r['positions']);c=r['positions'][r['critical']]
        for k,pos in enumerate(r['positions']):
            if pos is None:continue
            g['supported']+=1
            for l in ('-1280','-640','0','640','1280'):
                z=pos[l]
                if z is not None:lag[l]['supported']+=1;lag[l]['top']+=int(z[1]);lag[l]['abs']+=int(z[0]>=.2)
            pk=pos['peak'];g['oracle_peak_top']+=int(pk[3]);g['oracle_peak_abs']+=int(pk[0]>=.2)
            g['oracle_peak_inside']+=int(pk[2]);g['oracle_peak_top_outside']+=int(pk[3]and not pk[2])
        if c is not None:peaks.append(c['peak'][1]/16);g['critical_supported']+=1;g['critical_oracle_top']+=int(c['peak'][3]);g['critical_oracle_top_outside']+=int(c['peak'][3]and not c['peak'][2])
        q=r['paths'];pp[r['pair'],r['condition']][r['role']]=q
        if q is not None:
            g['path_supported']+=1;g['path_ref_over_foil']+=int(q[0]>q[1]);g['path_ref_over_all_same_len']+=int(q[0]>max(q[1],q[2]));g['path_abs']+=int(q[0]>=np.log(.2));g['path_open_proxy']+=int(q[0]>max(q[1],q[2]) and q[0]>=np.log(.2));margins.append(q[0]-max(q[1],q[2]))
            if q[3] is not None:g['path_prior_supported']+=1;g['path_ref_over_prior']+=int(q[0]>q[3])
    for v in pp.values():
        if len(v)!=2:continue
        g['pairs']+=1
        if all(q is not None and q[0]>max(q[1],q[2]) and q[0]>=np.log(.2)for q in v.values()):g['pair_open_proxy']+=1
    return dict(counts=g,lags=lag,critical_peak_offset_ms_percentiles=np.percentile(peaks,[10,50,90]).tolist()if peaks else None,ref_all_margin_median=float(np.median(margins))if margins else None)
def main():
    s=J(P/'posterior-receipt.json');o=J(P/'observer-receipt.json');M=J(B/'manifest.json');lookup={r['pcm_key']:r for r in M['rows']if r['split']=='CHECK'};obs={r['key']:r for r in o['rows']if r['mode']=='intact'}
    if len(obs)!=len(lookup)or set(obs)!=set(lookup):raise ValueError('observer coverage')
    if any(r['pcm_sha']!=lookup[k]['pcm_sha']for k,r in obs.items()):raise ValueError('observer PCM')
    out={};obs_g=collections.defaultdict(collections.Counter);obs_pair=collections.defaultdict(dict);offsets=collections.defaultdict(list)
    for r in o['rows']:
        k=r['condition']+'|'+r['root']+'|'+r['mode'];g=obs_g[k];g['rows']+=1;g['expected_only']+=int(r['expected_only']);g['foil']+=int(r['foil_present']);obs_pair[k,r['pair']][r['role']]=r['expected_only']
        z=lookup[r['key']]
        if r['mode']=='intact' and r['expected_only'] and z['span'] is not None:
            w=word_span(r)
            if w is not None:
                a,b=[(x+z['mark_offset'])/16000 for x in z['span']];offsets[k].append([1000*(w[0]-a),1000*(w[-1]-b)]);g['token_span_supported']+=1;g['first_token_within_nominal_80ms']+=int(a-.08<=w[0]<=b+.08)
    for (k,p),v in obs_pair.items():
        if len(v)==2:obs_g[k]['pairs']+=1;obs_g[k]['both_expected_only']+=int(all(v.values()))
    for a in s['fits']:
        for cond in ('clean','white5'):
            rs=[r for r in s['rows']if r['arm']==a and r['condition']==cond];out[a+'|'+cond]=ag_student(rs)
            out[a+'|'+cond+'|observer_correct']=ag_student([r for r in rs if obs[r['key']]['expected_only']])
    result=dict(scope='V1352 exposed CHECK diagnostic only; native phone intervals, free spelling, token time proxies, same-length open proxy not streaming gate; no fitting or product acceptance',student_forwards=s['model_forwards'],observer_forwards=o['actual'],student_sha=s['fits'],observer_assets=o['assets'],observer=obs_g,token_start_and_last_token_offsets_ms={k:np.percentile(v,[10,50,90],axis=0).tolist()for k,v in offsets.items()},student=out,posterior_sha=sha(P/'posterior-receipt.json'),observer_sha=sha(P/'observer-receipt.json'))
    (P/'aggregate.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
