"""Static head weight diagnostic; never use norm as activation importance."""
import torch,json
from pathlib import Path
P=Path(__file__).resolve().parent
s=torch.load(P.parent/'v1272/large.pth',map_location='cpu',weights_only=True,mmap=True)
w=s['ctc_output.1.weight'].float()
v={x.rsplit(' ',1)[0]:int(x.rsplit(' ',1)[1])for x in (P.parent/'restore/KWS-V1271-Large-Direct-Gradient/tokens.txt').read_text().splitlines()}
rows={}
for key,arr in [('all',w),*[(a+'|'+b,w[v[a]]-w[v[b]])for a,b in [('v','b'),('s','z'),('ɹ','m')] if a in v and b in v]]:
    x=[float(arr[...,lo:hi].square().sum())for lo,hi in [(0,512),(512,768),(768,1024)]]
    rows[key]=dict(frob_squared=x,fraction=[t/sum(x)for t in x])
(P/'head-weight-diagnostic.json').write_text(json.dumps(dict(scope='static CTC head weight squared norms; not activation contribution or acoustic importance',bands=[[5,0,512],[4,512,768],[3,768,1024]],rows=rows),indent=2)+'\n')
