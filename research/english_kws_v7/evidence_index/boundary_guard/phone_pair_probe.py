"""Exposed post-freeze physical body-union TIMIT diagnostic; no runtime locator."""
import sys,json,collections
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
P=Path(__file__).resolve().parent;R=P.parent;sys.path.insert(0,str(R/'v1277_joint'));from timit_contract import variants
from phone_observer import ctc,H
from gate import J,sha
def main():
 des=J(P/'design.json');voc=J(R/'v1277_joint/timit/vocab.json');results={};total=0
 for s in ('CAL','CHECK'):
  D=J(P/(s+'-phone-receipt.json'));B=J(P/(s+'-board.json'));pth=P/(s+'-phone-post.npz');assert D['archive_sha']==sha(pth);z=np.load(pth);meta={r['key']:r for r in D['rows']};g=collections.defaultdict(list);parts={r['body']:r['parts'][r['body_index']]for r in des['rows']if r['split']==s};ext={q:w for f in des['families']if f['split']==s for q,w in f['extensions'].items()}
  for r in B['rows']:
   if r['kind']!='unrelated':g[r['group'],r['condition']].append(r)
  rows=[]
  for k,rr in sorted(g.items()):
   assert len(rr)==2;rr=sorted(rr,key=lambda r:r['kind']);assert rr[0]['kind']=='pos'and rr[1]['kind']=='suffix';q=rr[0]['query'];w=rr[1]['body'];assert ext[q]==w
   low=max(0,min(r['body_interval'][0]for r in rr)-1280);high=min(min(r['physical_release']for r in rr),max(r['body_interval'][1]for r in rr)+1280);paths=[variants(parts[a],voc)[0]for a in (q,w)];vals=[]
   for r in rr:
    a=z[r['key']];assert H(a)==meta[r['key']]['posterior_sha'];centers=200+320*np.arange(len(a));p=a[(centers>=low)&(centers<high)];scores=[float(logsumexp([ctc(p,t)for t in v]))for v in paths];total+=sum(map(len,paths));vals.append(scores[0]-scores[1]if all(np.isfinite(v)for v in scores)else None)
   rows.append(dict(pair=k[0],condition=k[1],root=rr[0]['root'],family=rr[0]['family'],query=q,window=[low,high],base_margin=vals[0],suffix_margin=vals[1]))
  gg=collections.defaultdict(list)
  for r in rows:
   for k in ('all',r['condition'],r['root'],'family'+str(r['family'])):gg[k].append(r)
  out={}
  for k,rr in gg.items():
   v=[r for r in rr if r['base_margin']is not None and r['suffix_margin']is not None];out[k]=dict(pairs=len(rr),valid=len(v),base_correct=sum(r['base_margin']>0 for r in v),suffix_correct=sum(r['suffix_margin']<0 for r in v),complete=sum(r['base_margin']>0 and r['suffix_margin']<0 for r in v),positive_pair_delta=sum(r['base_margin']>r['suffix_margin']for r in v),median_delta=float(np.median([r['base_margin']-r['suffix_margin']for r in v]))if v else None,median_bias=float(np.median([(r['base_margin']+r['suffix_margin'])/2 for r in v]))if v else None)
  (P/(s+'-phone-pair-receipt.json')).write_text(json.dumps(dict(rows=rows),indent=2)+'\n');results[s]=out;print(s,out['all'],out['clean'],out['white5'])
 (P/'phone-pair-aggregate.json').write_text(json.dumps(dict(scope='Post-exposure nominal pair-union physical window, both query roles and suffix, shared fixed TIMIT native logits, no training or runtime label admission. Positive pair delta is relative evidence, not absolute proof.',actual_ctc_paths=total,splits=results),indent=2)+'\n')
if __name__=='__main__':main()
