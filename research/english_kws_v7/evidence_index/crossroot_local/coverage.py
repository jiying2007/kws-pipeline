"""Audit nominal timing coverage: OTHER inside word is not established silence."""
import json,collections
from pathlib import Path
import numpy as np
from piper_marks import targets
P=Path(__file__).resolve().parent
def main():
 d=json.loads((P/'manifest.json').read_text());out=collections.defaultdict(collections.Counter)
 for r in d['rows']:
  if r['condition']!='clean':continue
  y=targets(r['marks'],r['unknown'],r['frames'],0);clock=(np.arange(r['frames'])+1)*160-640;s,e=r['body_span'];b=(clock>=s)&(clock<e);c=out[r['split']+'|'+r['root']];c['body_frames']+=int(b.sum());c['body_phone']+=int((b&(y[:,:39].sum(1)>0)).sum());c['body_other']+=int((b&(y[:,39]>0)).sum());c['body_masked']+=int((b&(y.sum(1)==0)).sum());c['all_frames']+=len(y);c['all_phone']+=int((y[:,:39].sum(1)>0).sum());c['all_other']+=int((y[:,39]>0).sum());c['all_masked']+=int((y.sum(1)==0).sum())
 (P/'coverage.json').write_text(json.dumps(out,indent=2)+'\n');print(dict(out))
if __name__=='__main__':main()
