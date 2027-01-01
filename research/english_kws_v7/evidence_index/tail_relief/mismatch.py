"""Preserve original V1333, compare realized /sd/ versus nominal /st/ on pinned cached logits."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
P=Path(__file__).resolve().parent;R=P.parent;V=R/'v1333_boundary_guard';sys.path.insert(0,str(R/'v1277_joint'));from timit_contract import variants
sys.path.insert(0,str(V));from phone_observer import ctc,H
from gate import J,sha
def main():
 voc=J(R/'v1277_joint/timit/vocab.json');paths={w:variants(ph.split(),voc)[0]for w,ph in [('base','F EY1 S'),('nominal_st','F EY1 S T'),('frontend_sd','F EY1 S D')]}
 d=J(V/'CHECK-phone-receipt.json');f=V/'CHECK-phone-post.npz';assert sha(f)==d['archive_sha'];z=np.load(f);meta={r['key']:r for r in d['rows']};B=J(V/'CHECK-board.json');old=J(V/'CHECK-phone-pair-receipt.json');p={(r['pair'],r['condition']):r['window']for r in old['rows']};rows=[];n=0
 for r in B['rows']:
  if r['query']!='face' or r['kind']not in('pos','suffix'):continue
  h=z[r['key']];assert H(h)==meta[r['key']]['posterior_sha'];a,b=p[r['group'],r['condition']];cent=200+320*np.arange(len(h));q=h[(cent>=a)&(cent<b)];val={w:float(logsumexp([ctc(q,t)for t in path]))for w,path in paths.items()};n+=sum(map(len,paths.values()));rows.append(dict(root=r['root'],condition=r['condition'],role=r['kind'],nominal_margin=val['base']-val['nominal_st'],frontend_margin=val['base']-val['frontend_sd'],path_mass=val))
 assert len(rows)==8
 result=dict(scope='Exposed cached path diagnostic only, frontend label is not independently established pronunciation. No retroactive label change.',actual_ctc_paths=n,rows=rows)
 (P/'mismatch-aggregate.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
if __name__=='__main__':main()
