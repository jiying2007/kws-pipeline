from pathlib import Path
import json,numpy as np,collections,math
P=Path(__file__).resolve().parent
def main():
 d=json.load(open(P/'audit-receipt.json'));g=collections.defaultdict(list);toys={}
 from ownership import diagnostics
 for n in (12,18,24,30):
  x=np.log(np.tile([.01,.95,.01,.03],(n,1)));a=diagnostics(x,[0,1,2]);b=diagnostics(x,[2,1,0]);toys[str(n)]={'forward':a,'reverse':b}
 for r in d['rows']:
  g[r['arm'],r['query_length'],r['tag'],'all'].append(r);g[r['arm'],r['query_length'],r['tag'],r['root']+'|'+r['condition']].append(r)
 out={}
 for k,rs in g.items():
  hs=[r for r in rs if r['score']>=math.log(.2)];comp=[r for r in hs if r['score']+min(0.,r['deletion_margin'])>=math.log(.2)]
  out['|'.join(map(str,k))]=dict(rows=len(rs),raw_high=len(hs),competition_high=len(comp),dominant_over_80=sum(r['max_fraction']>.8 for r in hs),median_high={v:float(np.median([r[v]for r in hs]))if hs else None for v in ('score','max_fraction','min_fraction','weakest_logp','deletion_margin','constant_margin','duration_bin')},winning_bins={str(i):sum(r['duration_bin']==i for r in hs)for i in (4,6,8,10)})
 z=dict(scope='frozen TRAIN only. Score and posterior occupancy reflect model path, not actual phone duration; raw .2 fixed illustrative cut, no promotion',forwards=d['forwards'],query_mode_scores=d['query_mode_scores'],rows=len(d['rows']),score_parity=d['max_score_parity'],toys=toys,fits=d['fits'],groups=out)
 (P/'audit-aggregate.json').write_text(json.dumps(z,indent=2)+'\n')
if __name__=='__main__':main()
