"""Report full selected denominators and paired rescues, never adapt on CHECK."""
from mix import *
import itertools
def pct(xs):
    a=[x for x in xs if x is not None]
    return np.percentile(a,[10,50,90]).tolist()if a else None
def main():
    d=J(P/'manifest.json');b=J(P/'bands-manifest.json');t=J(P/'observer-receipt.json');s=J(P/'student-receipt.json')
    prior=P.parent/'v1353_alignment';T=J(prior/'observer-receipt.json');S=J(prior/'posterior-receipt.json')
    src=J(B/'manifest.json')
    orig={r['pcm_key']:r for r in src['rows']if r['split']=='CHECK'}
    prior_t={r['key']:r for r in T['rows']if r['mode']=='intact'}
    prior_s={(r['key'],r['arm']):r for r in S['rows']}
    rows={r['key']:r for r in d['rows']+b['rows']}
    if len(rows)!=len(t['rows'])or t['assets']!=T['assets']or s['fits']!=S['fits']:raise ValueError('coverage/fits')
    selected={(r['pair'],r['role']):r for r in d['rows']if r['mode']=='body0_only'}
    all_modes=('clean','white5','body0_only','body0_outside','body1280_only','body1280_outside','sham_only','sham_outside','high_protect','low_protect')
    teachers={};students={};energies=collections.defaultdict(list);acoustics={}
    for r in t['rows']:
        a=rows[r['key']]
        if r['pcm_sha']!=a['pcm_sha']:raise ValueError('PCM observer')
        teachers[r['pair'],r['role'],r['mode']]=r
        if 'perturbation_energy_fraction'in a:energies[a['root']+'|'+a['mode']].append(a['perturbation_energy_fraction'])
    for r in s['rows']:
        if r['pcm_sha']!=rows[r['key']]['pcm_sha']:raise ValueError('PCM student')
        students[r['pair'],r['role'],r['mode'],r['arm']]=r
    for (p,i),r in selected.items():
        for mode,k in [('clean',r['source_clean']),('white5',r['source_noisy'])]:
            q=prior_t[k]
            if q['pcm_sha']!=orig[k]['pcm_sha']:raise ValueError('old PCM')
            teachers[p,i,mode]=q
            for a in s['fits']:
                u=prior_s[k,a]
                if u['pcm_sha']!=orig[k]['pcm_sha']:raise ValueError('old student PCM')
                c=u['positions'][u['critical']];students[p,i,mode,a]=dict(path=u['paths'],critical=c['0']if c is not None else None)
    out={};ag={};contrasts={}
    for root in ('piper','kitten'):
        pp=sorted(p for p,i in selected if i==0 and selected[p,i]['root']==root)
        if len(pp)!=12:raise ValueError('denominator')
        for mode in all_modes:
            rec=[(p,i,teachers[p,i,mode])for p in pp for i in (0,1)];cnt=collections.Counter()
            for p,i,r in rec:
                c=teachers[p,i,'clean']['expected_only'];n=teachers[p,i,'white5']['expected_only'];hit=r['expected_only']
                cnt['rows']+=1;cnt['expected']+=int(hit);cnt['foil']+=int(r['foil_present']);cnt['clean_correct_noisy_fail']+=int(c and not n);cnt['rescue_clean_correct_noisy_fail']+=int(c and not n and hit);cnt['new_failure_vs_noisy']+=int(n and not hit);cnt['new_correct_vs_noisy']+=int(not n and hit)
            cnt['pairs']=len(pp);cnt['both']=sum(all(teachers[p,i,mode]['expected_only']for i in (0,1))for p in pp);out[root+'|'+mode]=cnt
            for a in s['fits']:
                g=collections.Counter()
                for p in pp:
                    both=True
                    for i in (0,1):
                        r=students[p,i,mode,a];q=r['path'];crit=r['critical'];g['rows']+=1
                        g['critical_supported']+=int(crit is not None);g['critical_top']+=int(crit is not None and crit[1]);g['critical_absolute']+=int(crit is not None and crit[0]>=.2 and crit[0]>crit[2]);g['paths_supported']+=int(q is not None);tc=teachers[p,i,mode]['expected_only'];g['teacher_correct_rows']+=int(tc);g['teacher_correct_critical_top']+=int(tc and crit is not None and crit[1])
                        h=q is not None and q[0]>max(q[1],q[2]);g['path_winner']+=int(h);v=h and q[0]>=np.log(.2);g['open_proxy']+=int(v);g['teacher_correct_open_proxy']+=int(tc and v);both=both and v
                    g['pairs']+=1;g['pair_open']+=int(both)
                ag[root+'|'+mode+'|'+a]=g
        for a0,b0 in [('body0_only','sham_only'),('body0_outside','sham_outside'),('high_protect','low_protect'),('body1280_outside','body0_outside'),('body1280_only','body0_only')]:
            ds=[sum(int(teachers[p,i,a0]['expected_only'])-int(teachers[p,i,b0]['expected_only'])for i in (0,1))for p in pp]
            delta=sum(ds);null=[sum(e*v for e,v in zip(sign,ds))for sign in itertools.product((-1,1),repeat=len(ds))]
            contrasts[root+'|'+a0+'-'+b0]=dict(delta=delta,pair_positive=sum(v>0 for v in ds),pair_negative=sum(v<0 for v in ds),pair_tie=sum(v==0 for v in ds),descriptive_two_sided_sign_randomization=sum(abs(z)>=abs(delta)for z in null)/len(null))
        r=[x for x in d['original_measures']if x['root']==root]
        acoustics[root]=dict(n=len(r),values={k:pct([x[k]for x in r])for k in ('utterance_snr','raw_snr','active_snr','body_snr','active_frac','raw_frac','peak_rms_db','body_signal_fraction')},bands=[pct([x['body_band_snr'][i]for x in r if x['body_band_snr']is not None])for i in range(4)])
        for mode in ('high_protect','low_protect'):
            rr=[x for x in b['rows']if x['root']==root and x['mode']==mode];acoustics[root+'|'+mode]=dict(n=len(rr),utterance_snr=pct([x['utterance_snr']for x in rr]),energy_ratio=pct([x['energy_ratio']for x in rr]),bands=[pct([x['body_band_snr'][i]for x in rr if x['body_band_snr']is not None])for i in range(4)])
    res=dict(scope='exposed CHECK diagnostic, 12 predetermined families one carrier; all 24 originals per root retained, strict free word spelling; no training, no acceptance',source_measurements=len(d['original_measures']),pairs=len(d['pair_measure']),new_teacher=t['actual'],new_student=s['actual'],reuse_teacher=96,reuse_student=384,unsupported=d['unsupported'],fits=s['fits'],assets=t['assets'],row_energy={k:pct(v)for k,v in energies.items()},acoustics=acoustics,pair_snr=pct([r['pair_snr']for r in d['pair_measure']]),max_residual_lsb_difference=max(r['residual_lsb_diff']for r in d['pair_measure']),teacher=out,student=ag,paired_descriptive_contrasts=contrasts,teacher_sha=sha(P/'observer-receipt.json'),student_sha=sha(P/'student-receipt.json'))
    (P/'aggregate.json').write_text(json.dumps(res,indent=2)+'\n');print(json.dumps(res,indent=2))
if __name__=='__main__':main()
