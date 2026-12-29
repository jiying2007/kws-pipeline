"""Verify local restored archived research inputs, without extracting or executing them."""
import hashlib,json,zipfile,sys
from pathlib import Path
from verify import verify_archive
def audit(root,inventory):
    root=Path(root);m=json.loads(Path(inventory).read_text());out=[]
    lookup={Path(x['path']).name:x for x in m['archives']}
    for p in sorted(root.glob('*.zip')):
        if p.name not in lookup:raise ValueError('archive absent from pinned inventory')
        a=lookup[p.name];r=verify_archive(m,a['key'],p,crc=True)
        with zipfile.ZipFile(p) as z:
            members=set(z.namelist());n=0
            if 'manifest.json' in members:
                j=json.loads(z.read('manifest.json'))
                if isinstance(j,list):
                    if not all(isinstance(v,dict) and 'member' in v for v in j):raise ValueError('unknown list manifest schema')
                    a={v['member']:v for v in j}
                    if len(a)!=len(j):raise ValueError('duplicate manifest member')
                    j=a
                if not isinstance(j,dict):raise ValueError('unknown member manifest schema')
                if all(isinstance(v,str) for v in j.values()):j={k:{'sha256':v,'bytes':z.getinfo(k).file_size} for k,v in j.items()}
                if not all(isinstance(v,dict) and 'sha256' in v and 'bytes' in v for v in j.values()):raise ValueError('unknown member manifest entry')
                if set(j)!=(members-{'manifest.json'}):raise ValueError('manifest membership mismatch')
                for name,record in j.items():
                    b=z.read(name)
                    if len(b)!=record['bytes'] or hashlib.sha256(b).hexdigest()!=record['sha256']:raise ValueError('member mismatch')
                    n+=1
            r['member_sha_checked']=n
        out.append(r)
    return out
if __name__=='__main__':
    print(json.dumps(audit(sys.argv[1],sys.argv[2]),indent=2))
