"""Post-exposure independent teacher qualification; do not filter CHECK."""
import json,collections,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
def J(p):return json.loads(p.read_text())
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
    t=J(P/'tdt-receipt.json');m=J(P/'timit-receipt.json');r=J(P/'board.json');b={x['key']:x for x in r['rows']};aa={x['key']:x for x in t['rows']};bb={x['key']:x for x in m['rows']};assert set(aa)==set(bb)==set(b)
    g=collections.defaultdict(list)
    def ok(x):v=x['scores']['full']['margin'];return v is not None and (v>0 if x['role']==0 else v<0)
    for k,x in aa.items():
        y=bb[k];assert x['pcm_sha']==y['pcm_sha']==b[k]['pcm_sha'];g[x['group'],x['onset'],x['condition']].append((x,y))
    out=collections.defaultdict(list)
    for k,v in g.items():
        assert len(v)==2
        x=v[0][0];typ='vowel'if x['onset']==0 else 'repeat'if x['family']<4 else 'syllabic'
        out[x['condition'],typ].append((all(ok(a)for a,b in v),all(ok(b)for a,b in v),all(ok(a)and ok(b)for a,b in v),all(a['free_correct']for a,b in v)))
    result={'|'.join(k):dict(pairs=len(v),tdt=sum(x[0]for x in v),timit=sum(x[1]for x in v),both=sum(x[2]for x in v),tdt_free=sum(x[3]for x in v))for k,v in sorted(out.items())}
    (P/'teacher-aggregate.json').write_text(json.dumps(dict(result=result,tdt_encoders=t['actual_encoders'],timit_encoders=m['actual_encoders'],tdt_paths=t['exact_paths'],timit_paths=m['exact_paths'],joiner_calls=t['joiner_calls'],tdt_sha=sha(P/'tdt-receipt.json'),timit_sha=sha(P/'timit-receipt.json'),scope='Full shared nominal body+follower, TDT known carrier and TIMIT offline full waveform; not runtime, labels not physical truth, all CHECK included.'),indent=2)+'\n');print(result)
if __name__=='__main__':main()
